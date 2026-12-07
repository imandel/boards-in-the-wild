"""Receipt-bound registration for the original FPIC-Component ZIP.

The adapter reads one explicit ZIP, caches its central directory, extracts only the
published annotation/metadata/license material, and never discovers a directory.
Image members stay in the ZIP; callers extract exact selected members on demand.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import struct
import tempfile
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

FPIC_SCHEMA_VERSION = "ecad-corpus.fpic/v2"
FPIC_IMPLEMENTATION_VERSION = "3"
FPIC_CLASSES = (
    "R", "C", "U", "Q", "J", "L", "RA", "D", "RN", "TP", "IC", "P", "CR", "M",
    "BTN", "FB", "CRA", "SW", "T", "F", "V", "LED", "S", "QA", "JP",
)
IMAGE_PREFIX = "pcb_image/"
ANNOTATION_PREFIX = "smd_annotation/"
METADATA_PREFIX = "metadata/"
OCR_ARCHIVE = "ocr_annotation.zip"
VTP_ARCHIVE = "vtp_annotation.zip"
# Roughly a gigabyte of calibration captures. Inventoried for completeness, never extracted:
# registration records what exists, it does not materialize what nothing consumes.
INVENTORY_ONLY_ARCHIVES = ("color_checker.zip",)
# ``Board`` is silkscreen printed on the laminate; ``Device`` is text printed on a component
# body, which is the package-marking case and a different recognition problem.
TEXT_CLASSES = ("Board", "Device", "Board Text", "Unassigned")
# ``Board Text`` is not a fourth category. All 70 published rows carrying it sit on one
# image that has no ``Board`` rows at all, and its content -- test points, probe points, a
# reference designator, a board part number -- is ordinary laminate silkscreen. It is one
# annotator's name for ``Board`` and is merged, while the association gap on that image is
# recorded separately rather than hidden by the merge.
TEXT_CLASS_ALIASES = {"Board Text": "Board"}
AMBIGUOUS_TEXT_CLASSES = frozenset({"Unassigned"})
BOARD_RE = re.compile(r"^pcb_(\d+)([fb])_cc_(\d+)(?:\..+)?$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class FpicRegistration:
    directory: Path
    receipt: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(_json_bytes(value))
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        for row in rows:
            stream.write(_json_bytes(row))
    temporary.replace(path)


def board_id_for_image(name: str) -> tuple[str, str]:
    """Return board ID and side, grouping the documented front/back filename pair."""
    match = BOARD_RE.match(PurePosixPath(name).name)
    if not match:
        return PurePosixPath(name).stem, "unknown"
    return f"{match.group(1)}_cc_{match.group(3)}", match.group(2).lower()


def polygon_bbox(points: list[tuple[float, float]]) -> list[float]:
    if len(points) < 3:
        raise ValueError("polygon needs at least three vertices")
    xs, ys = zip(*points, strict=True)
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def parse_vertices(value: str) -> list[tuple[float, float]]:
    """Parse the documented CSV literal: ``[[(x, y), ...]]`` or ``[(x, y), ...]``."""
    parsed = ast.literal_eval(value)
    if isinstance(parsed, (list, tuple)) and len(parsed) == 1 and isinstance(parsed[0], (list, tuple)):
        parsed = parsed[0]
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("vertices are not a sequence")
    points: list[tuple[float, float]] = []
    for point in parsed:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("invalid vertex")
        x, y = float(point[0]), float(point[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("non-finite vertex")
        points.append((x, y))
    if len(points) < 3:
        raise ValueError("polygon needs at least three vertices")
    return points


def parse_annotation_csv(raw: bytes, member_name: str) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(reader, 1):
        image = (row.get("Image File") or "").strip()
        label = (row.get("Designator") or "").strip()
        vertices = row.get("Vertices") or ""
        if not image or not label:
            # Published CSVs retain occasional unlabeled/empty polygon rows.
            # They cannot be component-label records, so do not invent a class.
            continue
        try:
            points = parse_vertices(vertices)
        except (SyntaxError, TypeError, ValueError):
            continue
        rows.append({"image_name": image, "class_label": label, "polygon": [[x, y] for x, y in points], "bbox_xywh": polygon_bbox(points), "csv_member": member_name, "csv_row_number": index})
    return rows


def parse_component_locator(value: str) -> list[list[float]]:
    """Parse the ``Component Locator`` field: a list of points, not component identifiers.
    FPIC associates a text instance with a component by pointing at it -- each entry is an
    ``(x, y)`` in image pixels that falls inside the associated component. An empty list
    means the text names nothing (board-level markings), and more than one entry means one
    label refers to several components, which is the direction CAD cannot observe at all.
    """
    if not (value or "").strip():
        return []
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("component locator is not a sequence")
    points: list[list[float]] = []
    for point in parsed:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("invalid component locator point")
        x, y = float(point[0]), float(point[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("non-finite component locator point")
        points.append([x, y])
    return points


def _optional_float(value: str | None) -> float | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def parse_ocr_csv(raw: bytes, member_name: str) -> list[dict[str, Any]]:
    """Parse one published OCR annotation CSV into located text instances.
    Unlike the component CSVs, an empty ``Text`` is meaningful here: the annotators marked
    an instance they could see but could not read, and discarding those would silently
    inflate any recall measured later. Rows are kept with their ``validated`` flag and
    notes so an unreadable instance stays distinguishable from an absent one.
    """
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(reader, 1):
        image = (row.get("Image File") or "").strip()
        if not image:
            continue
        try:
            points = parse_vertices(row.get("Vertices") or "")
            locators = parse_component_locator(row.get("Component Locator") or "")
        except (SyntaxError, TypeError, ValueError):
            continue
        validated = (row.get("Validated") or "").strip().casefold()
        rows.append(
            {
                "image_name": image,
                "instance_id": (row.get("Instance ID") or "").strip(),
                "text_class": (row.get("Class") or "").strip(),
                "text": row.get("Text") or "",
                "logo": (row.get("Logo") or "").strip(),
                "orientation_deg": _optional_float(row.get("Orientation")),
                "validated": validated == "true",
                "notes": (row.get("Notes") or "").strip(),
                "polygon": [[x, y] for x, y in points],
                "bbox_xywh": polygon_bbox(points),
                "component_locators": locators,
                "component_locator_count": len(locators),
                "csv_member": member_name,
                "csv_row_number": index,
            }
        )
    return rows


def apply_association_usability(rows: list[dict[str, Any]]) -> None:
    """Mark, in place, whether each text instance may be used as association evidence.
    Three published conditions make an association absent rather than negative, and a
    consumer that treats them as negatives will understate association coverage and train a
    resolver against labels that were never recorded:
    ``image_annotated_without_associations``
        Every text row on the image lacks a locator. The annotator recorded text and skipped
        the association step entirely, so absence carries no information about the board.
    ``class_unassigned``
        The annotator could not decide whether the text belongs to the board or a part --
        stickers and shielding cans, mostly.
    ``board_level_text``
        A legitimate no-association case on an image where associations do exist: board
        names, revisions, regulatory marks. Not usable for assignment, but real evidence
        that the text names nothing.
    """
    associated_images = {
        row["image_name"] for row in rows if row["component_locator_count"] >= 1
    }
    for row in rows:
        count = row["component_locator_count"]
        if row["text_class"] in AMBIGUOUS_TEXT_CLASSES:
            usable, reason = False, "class_unassigned"
        elif count == 1:
            usable, reason = True, "associated"
        elif count > 1:
            usable, reason = True, "associated_multiple_components"
        elif row["image_name"] not in associated_images:
            usable, reason = False, "image_annotated_without_associations"
        else:
            usable, reason = False, "board_level_text"
        row["usable_for_association"] = usable
        row["association_reason"] = reason
        row["text_readable"] = bool(row["text"].strip())


def _safe_member(info: zipfile.ZipInfo) -> PurePosixPath:
    path = PurePosixPath(info.filename)
    if not info.filename or path.is_absolute() or ".." in path.parts or path.parts[0] in {"", "."}:
        raise ValueError(f"unsafe ZIP member: {info.filename!r}")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ValueError(f"ZIP symlink member refused: {info.filename!r}")
    return path


def _member_inventory(archive: zipfile.ZipFile) -> list[dict[str, Any]]:
    rows = []
    for info in archive.infolist():
        path = _safe_member(info)
        rows.append({"name": path.as_posix(), "file_size": info.file_size, "compress_size": info.compress_size, "crc": info.CRC, "is_dir": info.is_dir()})
    return sorted(rows, key=lambda row: row["name"])


def _png_dimensions(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> tuple[int, int]:
    with archive.open(info) as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"{info.filename}: expected PNG IHDR")
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def _member_sha256(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    digest = hashlib.sha256()
    with archive.open(info) as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class _StreamReader:
    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.buffer = b""

    def read(self, size: int) -> bytes:
        result = self.buffer[:size]
        self.buffer = self.buffer[size:]
        if len(result) < size:
            result += self.stream.read(size - len(result))
        return result

    def unread(self, value: bytes) -> None:
        self.buffer = value + self.buffer


def _nested_members(stream: Any) -> Iterable[tuple[str, bytes]]:
    """Stream ordinary ZIP local entries without materializing a nested image ZIP."""
    reader = _StreamReader(stream)
    while True:
        signature = reader.read(4)
        if not signature or signature in {b"PK\x01\x02", b"PK\x05\x06"}:
            return
        if signature != b"PK\x03\x04":
            raise ValueError("unsupported nested ZIP record")
        header = reader.read(26)
        if len(header) != 26:
            raise ValueError("truncated nested ZIP header")
        _, flags, method, _, _, _, compressed_size, _, name_size, extra_size = struct.unpack("<HHHHHIIIHH", header)
        name = reader.read(name_size).decode("utf-8")
        reader.read(extra_size)
        if flags & 0x08:
            if method != zipfile.ZIP_DEFLATED:
                raise ValueError(f"nested ZIP data descriptor needs deflate stream: {name}")
            decoder = zlib.decompressobj(-zlib.MAX_WBITS)
            parts: list[bytes] = []
            while not decoder.eof:
                chunk = reader.read(64 * 1024)
                if not chunk:
                    raise ValueError(f"truncated nested ZIP member: {name}")
                parts.append(decoder.decompress(chunk))
            reader.unread(decoder.unused_data)
            descriptor = reader.read(4)
            if descriptor == b"PK\x07\x08":
                descriptor += reader.read(12)
            else:
                descriptor += reader.read(8)
            if len(descriptor) not in {12, 16}:
                raise ValueError(f"truncated nested ZIP data descriptor: {name}")
            payload = b"".join(parts)
        else:
            compressed = reader.read(compressed_size)
            if len(compressed) != compressed_size:
                raise ValueError(f"truncated nested ZIP member: {name}")
            if method == zipfile.ZIP_STORED:
                payload = compressed
            elif method == zipfile.ZIP_DEFLATED:
                payload = zlib.decompress(compressed, -zlib.MAX_WBITS)
            else:
                raise ValueError(f"unsupported nested ZIP compression method {method}: {name}")
        yield _safe_member(zipfile.ZipInfo(name)).as_posix(), payload


def _nested_image_rows(archive: zipfile.ZipFile, outer_info: zipfile.ZipInfo) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    with archive.open(outer_info) as stream:
        for name, payload in _nested_members(stream):
            inventory.append({"name": f"{outer_info.filename}::{name}", "file_size": len(payload), "sha256": sha256_bytes(payload)})
            if not name.startswith(IMAGE_PREFIX) or not name.casefold().endswith(".png"):
                continue
            header = payload[:24]
            if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
                raise ValueError(f"{name}: expected PNG IHDR")
            board_id, side = board_id_for_image(name)
            samples.append({"image_id": sha256_bytes(f"fpic-component:image:{outer_info.filename}::{name}".encode()), "board_id": board_id, "side": side, "width": int.from_bytes(header[16:20], "big"), "height": int.from_bytes(header[20:24], "big"), "member_path": f"{outer_info.filename}::{name}", "member_sha256": sha256_bytes(payload)})
    return samples, inventory


def _is_extractable(name: str) -> bool:
    lower = name.casefold()
    return name.startswith((ANNOTATION_PREFIX, METADATA_PREFIX)) or (
        "/" not in name and ("license" in lower or "readme" in lower)
    )


def _extract_registered_metadata(archive: zipfile.ZipFile, extracted_root: Path) -> list[dict[str, Any]]:
    """Extract exactly annotations, metadata, and top-level license/readme members safely."""
    extracted: list[dict[str, Any]] = []
    extracted_root.mkdir(parents=True, exist_ok=True)
    for info in archive.infolist():
        relative = _safe_member(info)
        if info.is_dir() or not _is_extractable(relative.as_posix()):
            continue
        target = extracted_root.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha256_file(target) != _member_sha256(archive, info):
                raise RuntimeError(f"existing extracted member differs: {target}")
        else:
            temporary = target.with_suffix(target.suffix + ".tmp")
            with archive.open(info) as source, temporary.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            os.replace(temporary, target)
        extracted.append({"member_path": relative.as_posix(), "sha256": sha256_file(target), "size_bytes": target.stat().st_size})
    return sorted(extracted, key=lambda row: row["member_path"])


def extract_registered_metadata(zip_path: Path, extracted_root: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(zip_path) as archive:
        return _extract_registered_metadata(archive, extracted_root)


def extract_selected_images(zip_path: Path, selected_members: Iterable[str], target_root: Path) -> dict[str, Path]:
    """Materialize exact selected image members only; no parent discovery occurs."""
    requested = sorted(set(selected_members))
    result: dict[str, Path] = {}
    with zipfile.ZipFile(zip_path) as archive:
        infos = {info.filename: info for info in archive.infolist()}
        nested = [member for member in requested if "::" in member]
        if nested:
            if len(nested) != len(requested) or any(not member.startswith("pcb_image.zip::" + IMAGE_PREFIX) for member in nested):
                raise ValueError("mixed or non-image nested member request")
            requested_inner = {member.split("::", 1)[1]: member for member in nested}
            outer_info = infos.get("pcb_image.zip")
            if outer_info is None:
                raise FileNotFoundError("pcb_image.zip")
            with archive.open(outer_info) as stream:
                for inner_name, payload in _nested_members(stream):
                    member = requested_inner.get(inner_name)
                    if member is None:
                        continue
                    target = target_root.joinpath(*_safe_member(zipfile.ZipInfo(inner_name)).parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        target.write_bytes(payload)
                    if sha256_file(target) != sha256_bytes(payload):
                        raise RuntimeError(f"selected image hash mismatch: {member}")
                    result[member] = target
            if len(result) != len(requested):
                missing = sorted(set(requested) - set(result))
                raise FileNotFoundError(missing[0])
            return result
        for member in requested:
            if not member.startswith(IMAGE_PREFIX):
                raise ValueError(f"not an FPIC image member: {member}")
            info = infos.get(member)
            if info is None or info.is_dir():
                raise FileNotFoundError(member)
            relative = _safe_member(info)
            target = target_root.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = _member_sha256(archive, info)
            if not target.exists():
                temporary = target.with_suffix(target.suffix + ".tmp")
                with archive.open(info) as source, temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                os.replace(temporary, target)
            if sha256_file(target) != expected:
                raise RuntimeError(f"selected image hash mismatch: {member}")
            result[member] = target
    return result


def register_fpic(*, zip_path: Path, output: Path, extracted_root: Path) -> FpicRegistration:
    """Create deterministic component/sample tables and a receipt for one explicit ZIP."""
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    zip_sha256 = sha256_file(zip_path)
    if output.exists():
        receipt_path = output / "success.json"
        if not receipt_path.is_file():
            raise FileExistsError(f"registration output exists without receipt: {output}")
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("inputs", {}).get("zip_sha256") != zip_sha256:
            raise FileExistsError("registration output binds a different ZIP")
        return FpicRegistration(output, receipt)

    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=parent))
    try:
        with zipfile.ZipFile(zip_path) as archive:
            infos = {info.filename: info for info in archive.infolist() if not info.is_dir()}
            inventory = _member_inventory(archive)
            nested = "pcb_image.zip" in infos
            side_archives: dict[str, zipfile.ZipFile] = {}
            if nested:
                samples, image_inventory = _nested_image_rows(archive, infos["pcb_image.zip"])
                inventory.extend(image_inventory)
                annotation_archive = zipfile.ZipFile(io.BytesIO(archive.read(infos["smd_annotation.zip"])))
                metadata_archive = zipfile.ZipFile(io.BytesIO(archive.read(infos["metadata.zip"])))
                # Published archives that earlier registrations listed but never opened.
                side_archives = {
                    name: zipfile.ZipFile(io.BytesIO(archive.read(infos[name])))
                    for name in (OCR_ARCHIVE, VTP_ARCHIVE)
                    if name in infos
                }
                annotations = list(annotation_archive.infolist())
                inventory.extend(
                    {"name": f"smd_annotation.zip::{_safe_member(info).as_posix()}", "file_size": info.file_size, "compress_size": info.compress_size, "crc": info.CRC, "is_dir": info.is_dir()}
                    for info in annotations
                )
                inventory.extend(
                    {"name": f"metadata.zip::{_safe_member(info).as_posix()}", "file_size": info.file_size, "compress_size": info.compress_size, "crc": info.CRC, "is_dir": info.is_dir()}
                    for info in metadata_archive.infolist()
                )
                for name, side_archive in side_archives.items():
                    inventory.extend(
                        {"name": f"{name}::{_safe_member(info).as_posix()}", "file_size": info.file_size, "compress_size": info.compress_size, "crc": info.CRC, "is_dir": info.is_dir()}
                        for info in side_archive.infolist()
                    )
            else:
                image_infos = {name: info for name, info in infos.items() if name.startswith(IMAGE_PREFIX) and name.casefold().endswith(".png")}
                annotations = [info for name, info in infos.items() if name.startswith(ANNOTATION_PREFIX) and name.casefold().endswith(".csv")]
                samples = []
                for member, info in sorted(image_infos.items()):
                    board_id, side = board_id_for_image(member)
                    width, height = _png_dimensions(archive, info)
                    samples.append({"image_id": sha256_bytes(f"fpic-component:image:{member}".encode()), "board_id": board_id, "side": side, "width": width, "height": height, "member_path": member, "member_sha256": _member_sha256(archive, info)})
            sample_by_name = {PurePosixPath(row["member_path"]).name: row for row in samples}
            components = []
            class_inventory: Counter[str] = Counter()
            for info in sorted(annotations, key=lambda item: item.filename):
                raw = annotation_archive.read(info) if nested else archive.read(info)
                member_name = f"smd_annotation.zip::{info.filename}" if nested else info.filename
                for parsed in parse_annotation_csv(raw, member_name):
                    sample = sample_by_name.get(parsed["image_name"])
                    if sample is None:
                        raise ValueError(f"{member_name}: image missing from ZIP: {parsed['image_name']}")
                    component_id = sha256_bytes(f"fpic-component:component:{member_name}:{parsed['csv_row_number']}".encode())
                    components.append({"component_id": component_id, "image_id": sample["image_id"], "board_id": sample["board_id"], "class_label": parsed["class_label"], "bbox_xywh": parsed["bbox_xywh"], "polygon": parsed["polygon"], "image_width": sample["width"], "image_height": sample["height"], "image_member_path": sample["member_path"], "annotation_member_path": parsed["csv_member"], "annotation_row_number": parsed["csv_row_number"]})
                    class_inventory[parsed["class_label"]] += 1
            extracted = []
            text_instances: list[dict[str, Any]] = []
            text_inventory: Counter[str] = Counter()
            locator_inventory: Counter[int] = Counter()
            for archive_name, side_archive in sorted(side_archives.items()):
                if archive_name != OCR_ARCHIVE:
                    continue
                for info in sorted(side_archive.infolist(), key=lambda item: item.filename):
                    relative = _safe_member(info)
                    if info.is_dir() or not relative.name.casefold().endswith(".csv"):
                        continue
                    if relative.parts[0] == "__MACOSX":
                        continue
                    member_name = f"{archive_name}::{relative.as_posix()}"
                    for parsed in parse_ocr_csv(side_archive.read(info), member_name):
                        sample = sample_by_name.get(parsed["image_name"])
                        if sample is None:
                            raise ValueError(f"{member_name}: image missing from ZIP: {parsed['image_name']}")
                        text_id = sha256_bytes(f"fpic:text:{member_name}:{parsed['csv_row_number']}".encode())
                        text_instances.append({"text_id": text_id, "image_id": sample["image_id"], "board_id": sample["board_id"], "image_width": sample["width"], "image_height": sample["height"], "image_member_path": sample["member_path"], **parsed})
                        text_inventory[TEXT_CLASS_ALIASES.get(parsed["text_class"], parsed["text_class"])] += 1
                        locator_inventory[parsed["component_locator_count"]] += 1
            extract_archives = (
                ((annotation_archive, "smd_annotation.zip"), (metadata_archive, "metadata.zip"))
                + tuple((side_archive, name) for name, side_archive in sorted(side_archives.items()))
                if nested
                else ((archive, ""),)
            )
            for source_archive, prefix in extract_archives:
                for info in source_archive.infolist():
                    relative = _safe_member(info)
                    if info.is_dir() or (not nested and not _is_extractable(relative.as_posix())):
                        continue
                    target = extracted_root.joinpath(*relative.parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    payload = source_archive.read(info)
                    if not target.exists():
                        target.write_bytes(payload)
                    if sha256_file(target) != sha256_bytes(payload):
                        raise RuntimeError(f"existing extracted member differs: {target}")
                    extracted.append({"member_path": f"{prefix}::{relative.as_posix()}" if prefix else relative.as_posix(), "sha256": sha256_bytes(payload), "size_bytes": len(payload)})
            if nested:
                annotation_archive.close()
                metadata_archive.close()
                for side_archive in side_archives.values():
                    side_archive.close()
            inventory.sort(key=lambda row: row["name"])
            _write_json(staging / "member-list.json", inventory)
            members_sha256 = sha256_file(staging / "member-list.json")
        components.sort(key=lambda row: row["component_id"])
        samples.sort(key=lambda row: row["image_id"])
        text_instances.sort(key=lambda row: row["text_id"])
        apply_association_usability(text_instances)
        association_reasons: Counter[str] = Counter(row["association_reason"] for row in text_instances)
        _write_jsonl(staging / "components.jsonl", components)
        _write_jsonl(staging / "samples.jsonl", samples)
        _write_jsonl(staging / "text-instances.jsonl", text_instances)
        _write_json(staging / "text-inventory.json", {"published_class_order": list(TEXT_CLASSES), "class_aliases_applied": TEXT_CLASS_ALIASES, "counts": dict(sorted(text_inventory.items())), "text_instance_count": len(text_instances), "component_locator_counts": {str(k): v for k, v in sorted(locator_inventory.items())}, "unreadable_instances": sum(1 for row in text_instances if not row["text_readable"]), "unvalidated_instances": sum(1 for row in text_instances if not row["validated"]), "association_reasons": dict(sorted(association_reasons.items())), "usable_for_association": sum(1 for row in text_instances if row["usable_for_association"]), "images_annotated_without_associations": sorted({row["image_name"] for row in text_instances if row["association_reason"] == "image_annotated_without_associations"})})
        _write_json(staging / "class-inventory.json", {"published_class_order": list(FPIC_CLASSES), "counts": dict(sorted(class_inventory.items())), "component_count": len(components)})
        _write_json(staging / "extracted-members.json", extracted)
        artifacts = {name: {"sha256": sha256_file(staging / name), "size_bytes": (staging / name).stat().st_size} for name in ("member-list.json", "components.jsonl", "samples.jsonl", "text-instances.jsonl", "text-inventory.json", "class-inventory.json", "extracted-members.json")}
        receipt = {
            "schema_version": FPIC_SCHEMA_VERSION,
            "implementation_version": FPIC_IMPLEMENTATION_VERSION,
            "source": {
                "name": "FPIC",
                "citation": "FPIC: A Novel Semantic Dataset for Optical PCB Assurance (arXiv:2202.08414)",
                "license": "CC BY-NC-ND 4.0",
                "license_note": "NonCommercial and NoDerivatives. Adjudicate before any FPIC-derived data trains a shipped model.",
                "download_url": "https://physicaldb.ece.ufl.edu/wp-content/uploads/2025/04/PCB_DATA_UPLOAD/",
            },
            "provenance_correction": {
                "prior_receipt_claimed": {"name": "FPIC-Component", "citation": "Makwana et al. (2023), PCBSegClassNet", "documented_counts": {"images": 6260, "components": 29639, "classes": 25}},
                "why_corrected": "Those counts describe the cropped single-component FPIC-Component release, not the board-image archive registered here. Both cite the same landing page, so the earlier receipt attached the wrong dataset's documented counts to these bytes. Verify against the published release notes before citing either.",
            },
            "inputs": {"zip_filename": zip_path.name, "zip_sha256": zip_sha256, "member_list_sha256": members_sha256},
            "counts": {
                "samples": len(samples),
                "components": len(components),
                "boards": len({row["board_id"] for row in samples}),
                "classes_seen": len(class_inventory),
                "text_instances": len(text_instances),
                "text_classes_seen": len(text_inventory),
                "text_with_component_association": sum(1 for row in text_instances if row["component_locator_count"] >= 1),
                "text_naming_multiple_components": sum(1 for row in text_instances if row["component_locator_count"] > 1),
                "text_usable_for_association": sum(1 for row in text_instances if row["usable_for_association"]),
            },
            "artifacts": artifacts,
            "inventory_only_archives": [name for name in INVENTORY_ONLY_ARCHIVES if name in infos],
            "historical_note": "This receipt closes the dataset-hash gap for the March dinov3.pt FPIC training lineage; it does not reconstruct that training split, manifest, or checkpoint provenance.",
        }
        _write_json(staging / "success.json", receipt)
        os.replace(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return FpicRegistration(output, receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extracted-root", type=Path, required=True)
    args = parser.parse_args()
    registration = register_fpic(zip_path=args.zip, output=args.output, extracted_root=args.extracted_root)
    print(registration.directory / "success.json")


if __name__ == "__main__":
    main()
