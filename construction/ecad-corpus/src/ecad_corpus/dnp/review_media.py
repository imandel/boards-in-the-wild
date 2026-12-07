"""Generate immutable DNP population-review composites from manifested projections."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ecad_corpus.storage.atomic import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

IMPLEMENTATION = "dnp-visual-review-media/v3"
PANEL = 700
HEADER = 70


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contained(path: Path, roots: tuple[Path, ...]) -> bool:
    absolute = Path(os.path.abspath(path))
    for root in roots:
        try:
            absolute.relative_to(Path(os.path.abspath(root)))
            return True
        except ValueError:
            pass
    return False


def _crop_box(bbox: list[float], width: int, height: int, factor: float) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    span = max(x1 - x0, y1 - y0, 20.0)
    half = max(span * factor / 2, 40.0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (
        max(0, int(cx - half)),
        max(0, int(cy - half)),
        min(width, int(cx + half + 1)),
        min(height, int(cy + half + 1)),
    )


def _panel(image: Image.Image, crop: tuple[int, int, int, int]) -> tuple[Image.Image, float, int, int]:
    region = image.crop(crop)
    scale = min(PANEL / max(region.width, 1), PANEL / max(region.height, 1))
    resized = region.resize(
        (max(1, round(region.width * scale)), max(1, round(region.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (PANEL, PANEL), "#161616")
    offset_x = (PANEL - resized.width) // 2
    offset_y = (PANEL - resized.height) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas, scale, offset_x, offset_y


def _draw_polygon(
    panel: Image.Image,
    polygon: list[list[float]],
    crop: tuple[int, int, int, int],
    scale: float,
    offset_x: int,
    offset_y: int,
) -> None:
    points = [
        ((x - crop[0]) * scale + offset_x, (y - crop[1]) * scale + offset_y)
        for x, y in polygon
    ]
    draw = ImageDraw.Draw(panel)
    draw.line(points + points[:1], fill="#00ffff", width=5, joint="curve")
    for x, y in points:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ff2bd6")


def _render(row: dict[str, Any], image: Image.Image) -> Image.Image:
    width, height = image.size
    bbox = row["projected_bbox_xyxy"]
    context_crop = _crop_box(bbox, width, height, 8.0)
    detail_crop = _crop_box(bbox, width, height, 3.0)
    context, scale, ox, oy = _panel(image, context_crop)
    _draw_polygon(context, row["projected_polygon_xy"], context_crop, scale, ox, oy)
    detail, scale, ox, oy = _panel(image, detail_crop)
    _draw_polygon(detail, row["projected_polygon_xy"], detail_crop, scale, ox, oy)
    output = Image.new("RGB", (PANEL * 2, PANEL + HEADER), "white")
    output.paste(context, (0, HEADER))
    output.paste(detail, (PANEL, HEADER))
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default(size=22)
    title = (
        f"{row['reference']}  {row['value']}  {row['footprint']}  side={row['side']}  "
        f"short={row['projected_short_edge_px']:.1f}px  in-frame={row['projected_in_frame_fraction']:.0%}"
    )
    draw.text((15, 10), title, fill="black", font=font)
    draw.text((15, 40), "left: context   right: detail   cyan/magenta: projected pad bbox", fill="#333", font=font)
    return output


def build_review_media(
    *,
    projections_path: Path,
    source_roots: tuple[Path, ...],
    output_directory: Path,
) -> dict[str, Any]:
    """Validate exact photos and publish review composites for reviewable projections."""

    input_sha = _sha256(projections_path)
    fingerprint = hashlib.sha256(f"{IMPLEMENTATION}\0{input_sha}".encode()).hexdigest()
    success_path = output_directory / "success.json"
    if success_path.is_file():
        prior = json.loads(success_path.read_text())
        if prior.get("config_fingerprint") == fingerprint:
            return prior
        raise FileExistsError(f"completed output has different inputs: {output_directory}")
    if output_directory.exists():
        raise FileExistsError(f"refusing incomplete or foreign output: {output_directory}")
    rows = [row for row in pq.read_table(projections_path).to_pylist() if row["reviewable"]]
    staging = create_staging_directory(output_directory)
    media = staging / "media"
    media.mkdir()
    review_rows: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    cache: dict[str, Image.Image] = {}
    try:
        for row in rows:
            path = Path(row["source_photo_path"])
            try:
                if not _contained(path, source_roots):
                    raise ValueError("photo_outside_allow_roots")
                info = path.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("photo_not_regular")
                if info.st_size != row["photo_size_bytes"]:
                    raise ValueError("photo_size_mismatch")
                key = str(path)
                if key not in cache:
                    payload = path.read_bytes()
                    if hashlib.sha256(payload).hexdigest() != row["photo_content_sha256"]:
                        raise ValueError("photo_sha256_mismatch")
                    with Image.open(path) as opened:
                        cache[key] = ImageOps.exif_transpose(opened).convert("RGB")
                image = cache[key]
                if image.size != (int(row["image_width"]), int(row["image_height"])):
                    raise ValueError("photo_dimensions_mismatch")
                composite = _render(row, image)
                filename = f"{row['observation_id']}.jpg"
                composite.save(media / filename, format="JPEG", quality=92, optimize=True)
                review_rows.append(
                    {
                        "subject_id": row["observation_id"],
                        "media_uri": f"media://dnp/{filename}",
                        "dnp_component_id": row["dnp_component_id"],
                        "reference": row["reference"],
                        "value": row["value"],
                        "footprint": row["footprint"],
                        "side": row["side"],
                        "registration_strength": row["registration_strength"],
                        "projected_short_edge_px": row["projected_short_edge_px"],
                        "projected_in_frame_fraction": row["projected_in_frame_fraction"],
                        "review_status": "unresolved",
                    }
                )
                attempts.append({"observation_id": row["observation_id"], "status": "success", "reason_code": "rendered", "error_type": None, "error_message": None})
            except Exception as error:
                attempts.append({"observation_id": row["observation_id"], "status": "failure", "reason_code": str(error) if isinstance(error, ValueError) else "render_error", "error_type": type(error).__name__, "error_message": str(error)[:1000]})
        pq.write_table(pa.Table.from_pylist(review_rows), staging / "review_rows.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pylist(attempts), staging / "attempts.parquet", compression="zstd")
        summary = {
            "implementation": IMPLEMENTATION,
            "config_fingerprint": fingerprint,
            "projections_sha256": input_sha,
            "planned": len(rows),
            "rendered": len(review_rows),
            "attempt_status_counts": dict(sorted(Counter(row["status"] for row in attempts).items())),
            "reason_counts": dict(sorted(Counter(row["reason_code"] for row in attempts).items())),
            "review_rows_sha256": _sha256(staging / "review_rows.parquet"),
            "attempts_sha256": _sha256(staging / "attempts.parquet"),
            "created_at": datetime.now(UTC).isoformat(),
        }
        payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        (staging / "summary.json").write_text(payload)
        (staging / "success.json").write_text(payload)
        promote_directory(staging, output_directory)
        return summary
    except BaseException:
        discard_staging_directory(staging)
        raise
