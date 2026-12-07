"""Header-only pixel dimensions and EXIF orientation of the staged candidate photos.

Reads the Pierson staging copies named in match-expand-v3-staging-v1/staging_manifest
(exact paths, no listing) with PIL lazy open. Display-frame dimensions swap width and
height for EXIF orientations 5-8, matching cv2.imread(IMREAD_COLOR) with EXIF applied
(`matcher_cv2_imread_color_exif_applied/v1`); the EXIF census gives the decoded check for
every photo whose orientation is not 1.

Usage: python photo_dims.py <output_root> [--workers N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
STAGING = "/data/ecad-corpus-runs/match-expand-v3-staging-v1/staging_manifest.parquet"
SCHEMA = "release-hf-v1-photo-dims/v1"


def _one(row: tuple[str, str]) -> dict:
    key, path = row
    try:
        with Image.open(path) as image:
            width, height = image.size
            fmt = image.format
            try:
                orientation = image.getexif().get(0x0112)
            except Exception:  # noqa: BLE001 - malformed EXIF is recorded, not fatal
                orientation = None
        return {
            "photo_file_location_id": key,
            "raw_width": width,
            "raw_height": height,
            "pil_format": fmt,
            "pil_exif_orientation": int(orientation) if orientation is not None else None,
            "error": None,
        }
    except Exception as error:  # noqa: BLE001
        return {
            "photo_file_location_id": key,
            "raw_width": None,
            "raw_height": None,
            "pil_format": None,
            "pil_exif_orientation": None,
            "error": f"{type(error).__name__}: {error}"[:200],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print("no-op")
        return
    rows = duckdb.sql(
        f"select key, dest_path from '{STAGING}' where kind='photo' and status='staged' order by key"
    ).fetchall()
    with ThreadPoolExecutor(args.workers) as pool:
        results = []
        for index, result in enumerate(pool.map(_one, rows), 1):
            results.append(result)
            if index % 5000 == 0:
                print(f"{index}/{len(rows)}", flush=True)
    staging = args.output.with_name(args.output.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(results), staging / "photo_dims.parquet", compression="zstd")
    errors = sum(r["error"] is not None for r in results)
    digest = hashlib.sha256((staging / "photo_dims.parquet").read_bytes()).hexdigest()
    (staging / "success.json").write_text(
        json.dumps(
            {"schema_version": SCHEMA, "rows": len(results), "errors": errors,
             "photo_dims_sha256": digest, "staging_manifest": STAGING},
            indent=1,
        )
        + "\n"
    )
    staging.rename(args.output)
    print(f"done rows={len(results)} errors={errors}", flush=True)


if __name__ == "__main__":
    main()
