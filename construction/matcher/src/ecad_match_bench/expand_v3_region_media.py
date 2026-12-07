"""Registered board-instance crops for the v3 per-region population / photo-medium check.

Geometry is the Stage 7 pilot v2 code (``stage7_pilot._derive_geometry``: render nonzero
support box projected by q75, clipped to the photo), but the photo is decoded in the ONE v3
frame (``expand_v3_exif.load_photo_v3_frame`` = the matcher's EXIF-applied decode), so the
homography and the pixels always agree.

Per photo region (one representative registration: highest support in the region) this
writes, under ``media/<2-hex>/``:

* ``<region>__context.jpg`` — whole photo, long side <= 768, region outlined in magenta;
* ``<region>__crop.jpg`` — axis-aligned region crop with a 4% margin, long side <= 768;

and records difference hashes for the documented near-duplicate rule: 256-bit of the whole
photo (17x16 grey, v3 frame) and 64-bit of the rectified crop (photo warped into the render
frame). No legacy root is read (staged
copies only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_exif import PHOTO_FRAME, exif_orientation, load_photo_v3_frame
from ecad_match_bench.expand_v3_inputs import sha256_file
from ecad_match_bench.stage7_pilot import _derive_geometry

VERSION = "match-expand-v3-region-media/v1"
LONG_SIDE = 768
MARGIN = 0.04


def _fit(image: np.ndarray, long_side: int = LONG_SIDE) -> np.ndarray:
    scale = min(1.0, long_side / max(image.shape[:2]))
    if scale >= 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def dhash(image: np.ndarray, size: int = 8) -> str:
    """Difference hash: (size+1) x size grey thumbnail, one bit per horizontal gradient."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{size * size // 4}x}"


def dhash64(image: np.ndarray) -> str:
    return dhash(image, 8)


def _write(path: Path, image: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError(f"encode failed: {path}")
    data = encoded.tobytes()
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return hashlib.sha256(data).hexdigest()


def _photo_job(args: tuple[str, list[dict[str, Any]], str]) -> list[dict[str, Any]]:
    photo_path, rows, media_root = args
    out = []
    try:
        photo = load_photo_v3_frame(photo_path)
        orientation = exif_orientation(photo_path)
        photo_dhash = dhash(photo, 16)
    except Exception as exc:
        return [{"photo_region_id": row["photo_region_id"], "pair_id": row["pair_id"], "media_status": "failed", "media_error": f"photo: {exc}"[:300]} for row in rows]
    renders: dict[str, np.ndarray] = {}
    for row in rows:
        region = row["photo_region_id"]
        try:
            render = renders.get(row["render_path"])
            if render is None:
                render = cv2.imread(row["render_path"], cv2.IMREAD_COLOR)
                if render is None:
                    raise ValueError("render decode failed")
                renders[row["render_path"]] = render
            geometry = _derive_geometry(row, photo, render)
            x1, y1, x2, y2 = geometry["crop_bbox"]
            height, width = photo.shape[:2]
            pad_x = int(round((x2 - x1) * MARGIN))
            pad_y = int(round((y2 - y1) * MARGIN))
            crop = photo[max(0, y1 - pad_y) : min(height, y2 + pad_y), max(0, x1 - pad_x) : min(width, x2 + pad_x)]
            context = photo.copy()
            polygon = np.rint(geometry["clipped"]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(context, [polygon], True, (255, 0, 255), max(2, round(max(height, width) / 250)))
            sx1, sy1, sx2, sy2 = geometry["support_bbox"]
            rectified = cv2.warpPerspective(
                photo, np.linalg.inv(geometry["homography"]), (render.shape[1], render.shape[0]), flags=cv2.INTER_AREA
            )[sy1:sy2, sx1:sx2]
            sub = hashlib.sha256(region.encode()).hexdigest()[:2]
            base = Path(media_root) / sub
            context_sha = _write(base / f"{region}__context.jpg", _fit(context))
            crop_sha = _write(base / f"{region}__crop.jpg", _fit(crop))
            out.append(
                {
                    "photo_region_id": region,
                    "pair_id": row["pair_id"],
                    "media_status": "succeeded",
                    "media_error": "",
                    "context_path": str(base / f"{region}__context.jpg"),
                    "context_sha256": context_sha,
                    "crop_path": str(base / f"{region}__crop.jpg"),
                    "crop_sha256": crop_sha,
                    "rectified_dhash64": dhash64(rectified) if rectified.size else "",
                    "photo_dhash256": photo_dhash,
                    "visible_fraction": float(geometry["visible_fraction"]),
                    "photo_width": int(width),
                    "photo_height": int(height),
                    "exif_orientation": orientation,
                    "photo_frame": PHOTO_FRAME,
                }
            )
        except Exception as exc:
            out.append({"photo_region_id": region, "pair_id": row["pair_id"], "media_status": "failed", "media_error": f"{exc.__class__.__name__}: {exc}"[:300]})
    return out


def build(*, registrations_path: Path, output_dir: Path, workers: int = 16, limit_regions: set[str] | None = None, media_root: Path | None = None) -> dict[str, Any]:
    if output_dir.exists() and (output_dir / "success.json").is_file():
        return json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    rows = pq.read_table(registrations_path).to_pylist()
    representative: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["region_stage"] != "region_assigned" or row["region_support_rank"] != 1:
            continue
        if limit_regions is not None and row["photo_region_id"] not in limit_regions:
            continue
        representative[row["photo_region_id"]] = row
    by_photo: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in representative.values():
        by_photo[row["photo_path"]].append(row)
    media_root = media_root or output_dir.with_name(output_dir.name + ".media")
    results: list[dict[str, Any]] = []
    jobs = [(photo, members, str(media_root)) for photo, members in sorted(by_photo.items())]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in pool.map(_photo_job, jobs, chunksize=16):
            results.extend(chunk)
    results.sort(key=lambda row: row["photo_region_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(results), stage / "region_media.parquet", compression="zstd")
    summary = {
        "schema_version": VERSION,
        "regions": len(results),
        "succeeded": sum(row["media_status"] == "succeeded" for row in results),
        "failed": sum(row["media_status"] != "succeeded" for row in results),
        "photo_frame": PHOTO_FRAME,
        "media_root": str(media_root),
        "registrations_sha256": sha256_file(registrations_path),
    }
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    success = {"schema_version": f"{VERSION}-success", "outputs": {name: sha256_file(stage / name) for name in ("region_media.parquet", "summary.json")}}
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registrations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--regions", type=Path, help="optional parquet with photo_region_id to restrict to")
    parser.add_argument("--media-root", type=Path, help="where the JPEGs go (default: <output-dir>.media)")
    args = parser.parse_args()
    limit = None
    if args.regions:
        limit = set(pq.read_table(args.regions, columns=["photo_region_id"])["photo_region_id"].to_pylist())
    print(json.dumps(build(registrations_path=args.registrations, output_dir=args.output_dir, workers=args.workers, limit_regions=limit, media_root=args.media_root), indent=2))


if __name__ == "__main__":
    main()
