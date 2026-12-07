"""Freeze a deterministic weak high-score anchor sample for regression experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file, stable_split

VERSION = "legacy-high-score-anchor-snapshot/v2"


def _band(score: float) -> str:
    if score < 35:
        return "25_35"
    if score < 75:
        return "35_75"
    return "75_plus"


def build(
    *, accepted_path: Path, cached_path: Path, output_dir: Path, per_band: int = 40
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch output: {output_dir}")
    cached: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    cached_rows = pq.read_table(
        cached_path,
        columns=[
            "match_candidate_id",
            "normalized_board_id",
            "render_id",
            "photo_file_id",
            "side",
            "render_variant",
            "photo_feature_path",
            "render_feature_path",
            "photo_keypoint_count",
            "render_keypoint_count",
        ],
    ).to_pylist()
    for row in sorted(cached_rows, key=lambda value: value["match_candidate_id"]):
        key = (
            row["normalized_board_id"],
            row["render_id"],
            row["photo_file_id"],
            row["side"],
            row["render_variant"],
        )
        cached.setdefault(key, row)
    candidates: list[dict[str, Any]] = []
    for row in pq.read_table(accepted_path).to_pylist():
        key = (
            row["normalized_board_id"],
            row["render_id"],
            row["photo_file_id"],
            row["side"],
            row["render_variant"],
        )
        feature = cached.get(key)
        if feature is None or float(row["score"]) < 25:
            continue
        candidates.append(
            {
                **row,
                "cached_match_candidate_id": feature["match_candidate_id"],
                "photo_feature_path": feature["photo_feature_path"],
                "render_feature_path": feature["render_feature_path"],
                "photo_keypoint_count": feature["photo_keypoint_count"],
                "render_keypoint_count": feature["render_keypoint_count"],
                "score_band_anchor": _band(float(row["score"])),
            }
        )
    candidates.sort(
        key=lambda row: (
            row["score_band_anchor"],
            hashlib.sha256(
                f"{row['design_id']}:{row['side']}:{row['match_candidate_id']}".encode()
            ).hexdigest(),
        )
    )
    selected: list[dict[str, Any]] = []
    for band in ("25_35", "35_75", "75_plus"):
        seen: set[str] = set()
        for row in candidates:
            if row["score_band_anchor"] != band or row["design_id"] in seen:
                continue
            selected.append(row)
            seen.add(row["design_id"])
            if len(seen) == per_band:
                break
    rows = [
        {
            "attempt_id": f"high_score_anchor_{row['match_candidate_id']}",
            "pair_id": f"high_score_anchor_pair_{row['match_candidate_id']}",
            "legacy_match_candidate_id": row["match_candidate_id"],
            "design_id": row["design_id"],
            "cad_content_sha256": "",
            "photo_file_location_id": row["photo_file_id"],
            "side": row["side"],
            "source_format": row["canonical_format"],
            "implementation": row["best_mode"],
            "render_variant": row["render_variant"],
            "legacy_score": float(row["score"]),
            "legacy_inliers": int(row["inliers"]),
            "legacy_spread": float(row["spread"]),
            "legacy_h_raw_json": row["H_raw_json"],
            "review_label": "legacy_accepted_weak_anchor",
            "derived_task": "accepted_registration",
            "decision_id": "",
            "decision_revision": 0,
            "decision_created_at": "",
            "decision_comment": "legacy accepted selection; not new human ground truth",
            "split": stable_split(str(row["design_id"])),
            "same_pair_attempts": 1,
            "reviewed_media_path": "",
            "cached_features_available": True,
            "photo_feature_path": row["photo_feature_path"],
            "render_feature_path": row["render_feature_path"],
            "render_path": row["render_path"],
            "protected_source_image_path": row["image_path"],
            "protected_source_image": True,
            "photo_keypoint_count": int(row["photo_keypoint_count"]),
            "render_keypoint_count": int(row["render_keypoint_count"]),
            "anchor_score_band": row["score_band_anchor"],
        }
        for row in selected
    ]
    rows.sort(key=lambda row: row["attempt_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    table_path = stage / "reviewed_attempts.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table_path, compression="zstd")
    summary = {
        "schema_version": VERSION,
        "rows": len(rows),
        "counts_by_band": {
            band: sum(row["anchor_score_band"] == band for row in rows)
            for band in ("25_35", "35_75", "75_plus")
        },
        "accepted_sha256": sha256_file(accepted_path),
        "cached_sha256": sha256_file(cached_path),
        "interpretation": "weak XFeat-selected regression anchors; not independent gold",
        "safety": {
            "legacy_roots_read": False,
            "raw_paths_metadata_only": True,
            "experiment_not_promoted": True,
        },
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "legacy-high-score-anchor-success/v2",
        "rows": len(rows),
        "table_sha256": sha256_file(table_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--cached", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-band", type=int, default=40)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                accepted_path=args.accepted,
                cached_path=args.cached,
                output_dir=args.output_dir,
                per_band=args.per_band,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
