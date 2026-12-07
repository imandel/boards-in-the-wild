"""EXIF-orientation census and the single v3 photo coordinate frame.

The production matchers decode photos with ``cv2.imread(path, cv2.IMREAD_COLOR)``
(``loma_feature_cache``, ``roma_shortlist_match``, ``joint_side_selection``), which APPLIES
the EXIF orientation tag. Stage 6/7 review media, landmarks, the multi-board cohort, the
Stage 7 pilot and Stage 8 used ``cv2.IMREAD_UNCHANGED`` ("raw decode, no EXIF transpose").
For photos whose EXIF orientation is not 1 the two frames differ, so a homography from the
matcher is drawn in the wrong frame by those consumers.

v3 uses ONE frame end to end: ``PHOTO_FRAME`` below — the matcher's own decode. Every v3
consumer must obtain pixels through :func:`load_photo_v3_frame`.

The census reads only headers (PIL, lazy) for every staged candidate photo, then — only for
photos carrying an orientation other than 1 — decodes both ways to record whether the
matcher frame actually differs from the raw frame (shape and pixels).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_inputs import sha256_file

VERSION = "match-expand-v3-exif-census/v1"
PHOTO_FRAME = "cv2_imread_color_exif_applied/v1"
RAW_FRAME = "matcher_cv2_raw_decode_no_exif_transpose/v1"
EXIF_ORIENTATION_TAG = 0x0112


def load_photo_v3_frame(path: str | Path) -> np.ndarray:
    """Decode a photo in the v3 frame: identical to the production matcher decode."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"photo decode failed: {path}")
    return image


def exif_orientation(path: str | Path) -> int | None:
    from PIL import Image

    try:
        with Image.open(path) as image:
            value = image.getexif().get(EXIF_ORIENTATION_TAG)
            return int(value) if value is not None else None
    except Exception:
        return None


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


_DIHEDRAL = {
    "identity": lambda image: image,
    "flip_horizontal": lambda image: image[:, ::-1],
    "rotate_180": lambda image: image[::-1, ::-1],
    "flip_vertical": lambda image: image[::-1, :],
    "transpose": lambda image: np.swapaxes(image, 0, 1),
    "rotate_90_cw": lambda image: np.rot90(image, k=-1),
    "transverse": lambda image: np.rot90(image, k=2).swapaxes(0, 1),
    "rotate_90_ccw": lambda image: np.rot90(image, k=1),
}


def frames_differ(path: str | Path) -> dict[str, Any]:
    """Which dihedral transform maps the raw decode onto the matcher decode."""
    applied = cv2.imread(str(path), cv2.IMREAD_COLOR)
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if applied is None or raw is None:
        return {"decoded": False, "frames_differ": None, "raw_to_matcher_transform": None, "applied_shape": None, "raw_shape": None}
    raw_gray = cv2.cvtColor(_as_bgr(raw if raw.dtype == np.uint8 else (raw / 257).astype(np.uint8)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    applied_gray = cv2.cvtColor(applied, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best, best_error = None, float("inf")
    for name, transform in _DIHEDRAL.items():
        candidate = np.ascontiguousarray(transform(raw_gray))
        if candidate.shape != applied_gray.shape:
            continue
        error = float(np.mean(np.abs(candidate - applied_gray)))
        if error < best_error:
            best, best_error = name, error
    return {
        "decoded": True,
        "frames_differ": best != "identity",
        "raw_to_matcher_transform": best,
        "transform_mean_abs_error": best_error,
        "applied_shape": list(applied.shape[:2]),
        "raw_shape": list(raw.shape[:2]),
    }


def census(*, staging_dir: Path, v2_accepted_path: Path, output_dir: Path, workers: int = 16) -> dict[str, Any]:
    if output_dir.exists():
        return json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    manifest = pq.read_table(staging_dir / "staging_manifest.parquet").to_pylist()
    photos = [row for row in manifest if row["kind"] == "photo" and row["status"] == "staged"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        orientations = list(pool.map(lambda row: exif_orientation(row["dest_path"]), photos))
    rows = []
    for row, orientation in zip(photos, orientations, strict=True):
        rows.append(
            {
                "photo_file_location_id": row["key"],
                "staged_path": row["dest_path"],
                "suffix": Path(row["dest_path"]).suffix.lower(),
                "exif_orientation": orientation,
            }
        )
    affected = [row for row in rows if row["exif_orientation"] not in (None, 1)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(lambda row: frames_differ(row["staged_path"]), affected))
    for row, check in zip(affected, checks, strict=True):
        row.update(check)
    for row in rows:
        row.setdefault("decoded", None)
        row.setdefault("frames_differ", False if row["exif_orientation"] in (None, 1) else None)
        row.setdefault("applied_shape", None)
        row.setdefault("raw_shape", None)
        row.setdefault("raw_to_matcher_transform", "identity" if row["exif_orientation"] in (None, 1) else None)
        row.setdefault("transform_mean_abs_error", None)
    by_location = {row["photo_file_location_id"]: row for row in rows}
    v2 = pq.read_table(
        v2_accepted_path,
        columns=["relation_id", "pair_id", "normalized_subject_id", "photo_file_location_id", "acceptance_cohort", "source_format", "side"],
    ).to_pylist()
    v2_rows = []
    for mapping in v2:
        photo = by_location.get(str(mapping["photo_file_location_id"]))
        v2_rows.append(
            {
                **mapping,
                "exif_orientation": photo["exif_orientation"] if photo else None,
                "frames_differ": photo["frames_differ"] if photo else None,
                "raw_to_matcher_transform": photo["raw_to_matcher_transform"] if photo else None,
                "applied_shape": photo["applied_shape"] if photo else None,
                "raw_shape": photo["raw_shape"] if photo else None,
            }
        )
    v2_photos = {row["photo_file_location_id"] for row in v2}
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), stage / "photo_orientation.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(v2_rows), stage / "v2_mapping_orientation.parquet", compression="zstd")

    def counts(subset: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(str(row["exif_orientation"]) for row in subset).items()))

    v2_photo_rows = [by_location[location] for location in v2_photos if location in by_location]
    summary = {
        "schema_version": VERSION,
        "photo_frame_v3": PHOTO_FRAME,
        "legacy_review_frame": RAW_FRAME,
        "candidate_photos": len(rows),
        "candidate_orientation_counts": counts(rows),
        "candidate_orientation_counts_by_suffix": {
            suffix: counts([row for row in rows if row["suffix"] == suffix])
            for suffix in sorted({row["suffix"] for row in affected})
        },
        "candidate_photos_frames_differ": sum(bool(row["frames_differ"]) for row in rows),
        "candidate_photos_orientation_not_1_but_frames_equal": sum(
            row["exif_orientation"] not in (None, 1) and row["frames_differ"] is False for row in rows
        ),
        "v2_photos": len(v2_photos),
        "v2_photo_orientation_counts": counts(v2_photo_rows),
        "v2_photos_frames_differ": sum(bool(row["frames_differ"]) for row in v2_photo_rows),
        "v2_mappings_frames_differ": [
            {k: row[k] for k in ("relation_id", "photo_file_location_id", "exif_orientation", "raw_to_matcher_transform", "acceptance_cohort", "source_format", "side")}
            for row in v2_rows
            if row["frames_differ"]
        ],
        "inputs": {
            "staging_manifest": sha256_file(staging_dir / "staging_manifest.parquet"),
            "v2_accepted": sha256_file(v2_accepted_path),
        },
        "method": "PIL lazy header read for all photos; cv2 IMREAD_COLOR vs IMREAD_UNCHANGED decode only where orientation != 1",
    }
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    success = {
        "schema_version": f"{VERSION}-success",
        "outputs": {
            name: sha256_file(stage / name)
            for name in ("photo_orientation.parquet", "v2_mapping_orientation.parquet", "summary.json")
        },
    }
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--v2-accepted", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(census(staging_dir=args.staging_dir, v2_accepted_path=args.v2_accepted, output_dir=args.output_dir, workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
