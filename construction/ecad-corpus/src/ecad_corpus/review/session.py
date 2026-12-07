"""Review sessions: resolve spec + rows + local media into a servable unit.

Two entry points build the same session shape:

- ``build_table_session``: canonical mode; Parquet/CSV rows plus a ``review-spec/v1``
  file, with ``media://ROOT/relative/path`` URIs resolved through explicit media roots.
- ``build_quick_session``: a tiny JSON manifest with labels and file paths, expanded
  internally into a generated spec and rows.

Sessions never copy media. The server exposes each resolved path by subject and media
key only, so nothing outside the session's resolved files is ever servable.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .spec import ReviewSpec, ReviewSpecError

QUICK_MANIFEST_VERSION = "review-quick/v1"
UNDO_LABEL = "__undo__"

_MEDIA_KINDS = {
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

_SUPPORTED_MODES = frozenset(
    {
        "single_image",
        "side_by_side",
        "overlay",
        "ranked_gallery",
        "point_correspondence",
        "structured_form",
        "geometry_form",
    }
)


class ReviewSessionError(ValueError):
    """Raised when a session cannot be built from its inputs."""


@dataclass(frozen=True)
class SessionMedia:
    key: str
    path: Path
    kind: str
    role: str
    content_type: str
    actual_sha256: str
    expected_sha256: str | None = None

    @property
    def content_sha256(self) -> str:
        """Descriptive alias for the verified actual digest."""

        return self.actual_sha256


@dataclass(frozen=True)
class SessionItem:
    index: int
    subject_id: str
    media: tuple[SessionMedia, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    geometry: dict[str, Any] = field(default_factory=dict)
    rank: Any = None


@dataclass(frozen=True)
class ReviewSession:
    spec: ReviewSpec
    items: tuple[SessionItem, ...]
    source_description: str

    def item_by_subject(self, subject_id: str) -> SessionItem | None:
        for item in self.items:
            if item.subject_id == subject_id:
                return item
        return None

    def content_fingerprint(self) -> str:
        """Bind decisions to normalized instructions and ordered review content."""

        payload = {
            "schema_version": "review-session-content/v1",
            "spec": self.spec.normalized_mapping(),
            "items": [
                {
                    "subject_id": item.subject_id,
                    "metadata": item.metadata,
                    "geometry": item.geometry,
                    "rank": item.rank,
                    "media": [
                        {"key": media.key, "sha256": media.actual_sha256}
                        for media in item.media
                    ],
                }
                for item in self.items
            ],
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def content_type_for(path: Path) -> str:
    return _MEDIA_KINDS.get(path.suffix.lower(), "application/octet-stream")


def _subject_id_for_path(path: str) -> str:
    digest = hashlib.sha256(path.encode("utf-8", errors="surrogateescape")).hexdigest()
    return f"quick_{digest[:24]}"


def _resolve_existing(path_value: str, base: Path) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise ReviewSessionError(f"media file does not exist: {path}")
    return path


def _content_sha256(path: Path, cache: dict[Path, str]) -> str:
    resolved = path.resolve()
    cached = cache.get(resolved)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    try:
        with resolved.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ReviewSessionError(f"could not hash media file {resolved}: {exc}") from exc
    value = digest.hexdigest()
    cache[resolved] = value
    return value


def build_quick_session(manifest_path: str | Path) -> ReviewSession:
    """Expand a small labels+paths manifest into a full session."""

    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewSessionError(f"could not read quick manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise ReviewSessionError("quick manifest must be a JSON object")
    version = manifest.get("schema_version", QUICK_MANIFEST_VERSION)
    if version != QUICK_MANIFEST_VERSION:
        raise ReviewSessionError(f"unsupported quick manifest version: {version!r}")
    labels = manifest.get("labels")
    if not isinstance(labels, list) or not labels:
        raise ReviewSessionError("quick manifest requires a non-empty labels list")
    raw_items = manifest.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ReviewSessionError("quick manifest requires a non-empty items list")

    base = manifest_path.parent
    task_id = str(manifest.get("task_id") or "quick_review")
    items: list[SessionItem] = []
    media_keys: list[str] = []
    seen_subjects: set[str] = set()
    digest_cache: dict[Path, str] = {}
    for index, raw in enumerate(raw_items):
        if isinstance(raw, str):
            path = _resolve_existing(raw, base)
            subject_id = _subject_id_for_path(str(path))
            media_map: dict[str, Path] = {"image": path}
            metadata: dict[str, Any] = {"source_path": str(path)}
        elif isinstance(raw, Mapping):
            raw_media = raw.get("media")
            if not isinstance(raw_media, Mapping) or not raw_media:
                raise ReviewSessionError(f"items[{index}].media must be a non-empty object")
            media_map = {
                str(key): _resolve_existing(str(value), base) for key, value in raw_media.items()
            }
            subject_id = str(
                raw.get("id")
                or _subject_id_for_path("|".join(sorted(map(str, media_map.values()))))
            )
            metadata = dict(raw.get("metadata") or {})
            metadata.setdefault("source_path", str(next(iter(sorted(media_map.values(), key=str)))))
        else:
            raise ReviewSessionError(f"items[{index}] must be a path string or an object")
        if subject_id in seen_subjects:
            raise ReviewSessionError(f"duplicate subject id in quick manifest: {subject_id!r}")
        seen_subjects.add(subject_id)
        media = tuple(
            SessionMedia(
                key=key,
                path=path,
                kind="image",
                role="primary" if position == 0 else "comparison",
                content_type=content_type_for(path),
                actual_sha256=_content_sha256(path, digest_cache),
            )
            for position, (key, path) in enumerate(sorted(media_map.items()))
        )
        for entry in media:
            if entry.key not in media_keys:
                media_keys.append(entry.key)
        items.append(
            SessionItem(index=index, subject_id=subject_id, media=media, metadata=metadata)
        )

    mode = str(manifest.get("layout_mode") or "")
    if not mode:
        mode = "side_by_side" if any(len(item.media) > 1 for item in items) else "single_image"
    spec_mapping: dict[str, Any] = {
        "schema_version": "review-spec/v1",
        "spec_id": str(manifest.get("spec_id") or f"quick-{task_id}"),
        "task": {
            "id": task_id,
            "title": str(manifest.get("title") or task_id),
            "subject_type": str(manifest.get("subject_type") or "quick_item"),
        },
        "subject": {"id_field": "subject_id"},
        "media": [
            {
                "key": key,
                "uri_field": f"media_{key}",
                "kind": "image",
                "role": "primary" if position == 0 else "comparison",
                "optional": True,
            }
            for position, key in enumerate(media_keys)
        ],
        "layout": {"mode": mode},
        "labels": list(labels),
        "decision": {"comment": {"enabled": True, "required": False}},
        "keyboard": dict(manifest.get("keyboard") or {}),
    }
    spec = ReviewSpec.from_mapping(spec_mapping)
    if spec.mode not in _SUPPORTED_MODES:
        raise ReviewSessionError(f"layout mode {spec.mode!r} is not served yet")
    return ReviewSession(
        spec=spec,
        items=tuple(items),
        source_description=f"quick:{manifest_path}",
    )


def _read_table_rows(table_path: Path) -> list[dict[str, Any]]:
    suffix = table_path.suffix.lower()
    if suffix == ".csv":
        with table_path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - pyarrow is a project dependency
            raise ReviewSessionError("Parquet review tables require pyarrow") from exc
        return pq.read_table(table_path).to_pylist()
    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        for line_number, line in enumerate(table_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ReviewSessionError(
                    f"invalid JSONL row at {table_path}:{line_number}: {exc}"
                ) from exc
        return rows
    raise ReviewSessionError(f"unsupported review table format: {table_path.name}")


def _resolve_media_uri(uri: str, media_roots: Mapping[str, Path]) -> Path:
    parsed = urlsplit(uri)
    if parsed.scheme != "media":
        raise ReviewSessionError(
            f"table sessions currently resolve media:// URIs only, got {uri!r}"
        )
    root_id = parsed.netloc
    root = media_roots.get(root_id)
    if root is None:
        raise ReviewSessionError(f"media URI references unknown root {root_id!r}: {uri!r}")
    relative = unquote(parsed.path).lstrip("/")
    if not relative:
        raise ReviewSessionError(f"media URI has no path: {uri!r}")
    candidate = (root / relative).resolve()
    root_resolved = root.resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ReviewSessionError(f"media URI escapes its root: {uri!r}")
    if not candidate.is_file():
        raise ReviewSessionError(f"media file does not exist: {candidate}")
    return candidate


def _decode_structured_cell(value: Any, field_name: str, row_index: int) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ReviewSessionError(
            f"row {row_index} field {field_name!r} must contain JSON structured data"
        ) from exc


def build_table_session(
    *,
    table_path: str | Path,
    spec_path: str | Path,
    media_roots: Mapping[str, Path],
) -> ReviewSession:
    """Build a session from canonical table + spec inputs."""

    table_path = Path(table_path)
    spec = ReviewSpec.load(spec_path)
    if spec.mode not in _SUPPORTED_MODES:
        raise ReviewSessionError(
            f"layout mode {spec.mode!r} is not served yet (deferred to a later stage)"
        )
    rows = _read_table_rows(table_path)
    if not rows:
        raise ReviewSessionError(f"review table has no rows: {table_path}")

    def sort_key(row: Mapping[str, Any]) -> tuple:
        values = []
        for field_name, direction in spec.sort_fields:
            value = row.get(field_name)
            values.append((value is None, value if direction == "asc" else _Reversed(value)))
        values.append(str(row.get(spec.subject_id_field)))
        return tuple(values)

    if spec.sort_fields:
        rows = sorted(rows, key=sort_key)

    items: list[SessionItem] = []
    seen_subjects: set[str] = set()
    digest_cache: dict[Path, str] = {}
    for index, row in enumerate(rows):
        if spec.annotation is not None:
            row = dict(row)
            structured_fields = (
                spec.annotation.image_size_field,
                *spec.annotation.reference_polygon_fields,
            )
            for field_name in structured_fields:
                if field_name in row:
                    row[field_name] = _decode_structured_cell(row[field_name], field_name, index)
        try:
            spec.validate_row(row)
        except ReviewSpecError as exc:
            raise ReviewSessionError(f"row {index} violates the review spec: {exc}") from exc
        subject_id = str(row[spec.subject_id_field])
        if subject_id in seen_subjects:
            raise ReviewSessionError(f"duplicate subject id in table: {subject_id!r}")
        seen_subjects.add(subject_id)
        media_entries = []
        for media_field in spec.media:
            uri = row.get(media_field.uri_field)
            if uri is None and media_field.optional:
                continue
            path = _resolve_media_uri(str(uri), media_roots)
            content_sha256 = _content_sha256(path, digest_cache)
            declared_sha256 = None
            if media_field.sha256_field is not None:
                declared_sha256 = str(row[media_field.sha256_field])
                if declared_sha256 != content_sha256:
                    raise ReviewSessionError(
                        f"row {index} media {media_field.key!r} differs from declared SHA-256 "
                        f"field {media_field.sha256_field!r}"
                    )
            media_entries.append(
                SessionMedia(
                    key=media_field.key,
                    path=path,
                    kind=media_field.kind,
                    role=media_field.role,
                    content_type=content_type_for(path),
                    actual_sha256=content_sha256,
                    expected_sha256=declared_sha256,
                )
            )
        if not media_entries:
            raise ReviewSessionError(f"row {index} has no resolvable media")
        metadata = {name: row.get(name) for name in spec.metadata_fields}
        metadata.setdefault("source_row_index", index)
        geometry = {
            field_name: row.get(field_name)
            for field_name in dict.fromkeys(
                (
                    *spec.geometry_fields.values(),
                    *(
                        (
                            spec.annotation.image_size_field,
                            *spec.annotation.reference_polygon_fields,
                        )
                        if spec.annotation is not None
                        else ()
                    ),
                )
            )
        }
        items.append(
            SessionItem(
                index=index,
                subject_id=subject_id,
                media=tuple(media_entries),
                metadata=metadata,
                geometry=geometry,
                rank=row.get(spec.rank_field) if spec.rank_field else None,
            )
        )
    return ReviewSession(
        spec=spec,
        items=tuple(items),
        source_description=f"table:{table_path}",
    )


class _Reversed:
    """Order-inverting wrapper for descending sort fields."""

    __slots__ = ("value",)

    def __init__(self, value: Any):
        self.value = value

    def __lt__(self, other: _Reversed) -> bool:  # pragma: no cover - trivial
        try:
            return other.value < self.value
        except TypeError:
            return str(other.value) < str(self.value)

    def __eq__(self, other: object) -> bool:  # pragma: no cover - trivial
        return isinstance(other, _Reversed) and other.value == self.value


__all__ = [
    "QUICK_MANIFEST_VERSION",
    "UNDO_LABEL",
    "ReviewSession",
    "ReviewSessionError",
    "SessionItem",
    "SessionMedia",
    "build_quick_session",
    "build_table_session",
    "content_type_for",
]
