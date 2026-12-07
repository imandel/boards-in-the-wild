"""match-expand-v3 L2 acceptance: registrations -> photo regions -> conflicts -> mappings.

Policy ``paper-accepted-mappings/v3-l2`` (scope decision 2026-09-28):

1. **Registration** = every executed pair whose production cascade (run at the single
   0.02 consensus threshold) has LoMa-R/RoMa v2 corner delta <= 0.02 and the RoMa q75
   geometry gate, regardless of plan route or window.
2. **Opposite-side suppression** exactly as production ``joint_side_selection``
   (projected render hulls of one board's F and B on one photo overlapping >= 0.30
   intersection-over-min: the lower identity support is suppressed).
3. **Photo region** = the render-metadata content box projected by q75
   (``stage7_freeze_planner._projected_content_polygon``) clustered per exact photo at
   intersection-over-min >= 0.8 (``_cluster_location_rows``). The mapping unit is
   (board side, photo region).
4. **Region conflicts** (different boards or revisions in one region): abstain unless the
   strongest hypothesis dominates the runner-up by the pre-registered support margin
   (``support`` = min(LoMa inliers, RoMa q75 inliers)); calibrated on development labels.
5. **Per-region population / photo-medium check** on the registered crop (separate step).

Every registration and every rejected row stays queryable with a reason code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_inputs import sha256_file
from ecad_match_bench.stage7_freeze_planner import (
    _cluster_location_rows,
    _polygon_json,
    _projected_content_polygon,
)

VERSION = "match-expand-v3-l2-regions/v1"
FINAL_THRESHOLD = 0.02
REGION_OVERLAP = 0.8
RANK_COLUMNS = [
    "pair_id",
    "board_group_id",
    "board_side_group_id",
    "normalized_subject_id",
    "normalized_object_id",
    "side",
    "photo_file_location_id",
    "content_media_sha256_768",
    "predicted_route",
    "predicted_label",
    "candidate_rank",
    "matcher_batch_index",
    "consensus_accepted",
    "consensus_threshold",
    "geometry_gate",
    "cross_side_suppressed",
    "cross_side_suppressed_by_pair_id",
    "cross_side_mask_intersection_over_min",
    "loma_roma_corner_delta",
    "joint_source_coverage",
    "loma_inlier_count",
    "q75_inlier_count",
    "q75_symmetric_error_median",
    "q75_projected_area_ratio",
    "q75_projected_in_frame_fraction",
    "projective_distortion",
    "cascade_score",
    "q75_homography_json",
    "render_path",
    "render_sha256",
    "render_meta_path",
    "render_meta_sha256",
    "photo_path",
    "catalog_size_bytes",
    "catalog_mtime_ns",
    "source_snapshot_id",
    "logical_root_id",
    "relative_path",
    "source_format",
]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _stable_id(prefix: str, *parts: str) -> str:
    return prefix + "_" + hashlib.sha256((VERSION + "\0" + "\0".join(parts)).encode()).hexdigest()[:24]


def support(row: dict[str, Any]) -> int:
    return min(int(row["loma_inlier_count"] or 0), int(row["q75_inlier_count"] or 0))


def _location_regions(item: tuple[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    location, rows = item
    enriched = []
    failures = []
    for row in rows:
        try:
            polygon = _projected_content_polygon(row)
        except Exception as exc:  # structured geometry failure, row stays queryable
            failures.append({"pair_id": row["pair_id"], "error": f"{exc.__class__.__name__}: {exc}"[:300]})
            continue
        enriched.append({**row, "_polygon": polygon})
    out = []
    if enriched:
        clusters, _ = _cluster_location_rows(enriched, REGION_OVERLAP)
        for cluster in clusters:
            ids = sorted(str(row["pair_id"]) for row in cluster)
            region_id = _stable_id("photo_region", location, *ids)
            ranked = sorted(cluster, key=lambda row: (-support(row), float(row["loma_roma_corner_delta"]), str(row["pair_id"])))
            objects = {str(row["normalized_object_id"]) for row in cluster}
            for rank, row in enumerate(ranked, 1):
                out.append(
                    {
                        "pair_id": str(row["pair_id"]),
                        "photo_region_id": region_id,
                        "region_relation_count": len(cluster),
                        "region_object_count": len(objects),
                        "region_support_rank": rank,
                        "support": support(row),
                        "runner_up_support": support(ranked[1]) if len(ranked) > 1 and rank == 1 else (support(ranked[0]) if rank > 1 else None),
                        "board_polygon_json": _polygon_json(row["_polygon"]),
                    }
                )
    return out, failures


def regions(*, rankings_path: Path, census_dir: Path, output_dir: Path, workers: int = 16) -> dict[str, Any]:
    if output_dir.exists():
        return json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    table = pq.read_table(rankings_path, columns=RANK_COLUMNS)
    rows = table.to_pylist()
    thresholds = {row["consensus_threshold"] for row in rows}
    if thresholds != {FINAL_THRESHOLD}:
        raise ValueError(f"rankings were not produced at the single 0.02 threshold: {thresholds}")
    census = {
        str(row["pair_id"]): row
        for row in pq.read_table(
            census_dir / "pair_census.parquet",
            columns=["pair_id", "format_group", "source_group", "protected_tier", "protected_reasons", "attempted", "side_class"],
        ).to_pylist()
    }
    registrations = []
    for row in rows:
        delta = row["loma_roma_corner_delta"]
        if not (row["geometry_gate"] and delta is not None and float(delta) <= FINAL_THRESHOLD):
            continue
        meta = census[str(row["pair_id"])]
        registrations.append(
            {
                **{key: row[key] for key in RANK_COLUMNS},
                "format_group": meta["format_group"],
                "source_group": meta["source_group"],
                "protected_role": ",".join(meta["protected_reasons"]) or "none",
                "frozen_attempt": bool(meta["attempted"]),
                "frozen_side_class": meta["side_class"],
            }
        )
    by_location: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in registrations:
        if not row["cross_side_suppressed"]:
            by_location[str(row["photo_file_location_id"])].append(row)
    region_rows: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for out, failed in pool.map(_location_regions, sorted(by_location.items()), chunksize=64):
            for item in out:
                region_rows[item["pair_id"]] = item
            failures.extend(failed)
    failed_ids = {row["pair_id"]: row["error"] for row in failures}
    result = []
    for row in registrations:
        pair_id = str(row["pair_id"])
        region = region_rows.get(pair_id, {})
        if row["cross_side_suppressed"]:
            stage = "rejected_opposite_side_suppressed"
        elif pair_id in failed_ids:
            stage = "rejected_region_geometry_failure"
        else:
            stage = "region_assigned"
        result.append(
            {
                **{key: value for key, value in row.items() if key not in {"q75_homography_json"}},
                "q75_homography_json": row["q75_homography_json"],
                "photo_region_id": region.get("photo_region_id"),
                "region_relation_count": region.get("region_relation_count"),
                "region_object_count": region.get("region_object_count"),
                "region_support_rank": region.get("region_support_rank"),
                "support": support(row),
                "runner_up_support": region.get("runner_up_support"),
                "board_polygon_json": region.get("board_polygon_json"),
                "geometry_error": failed_ids.get(pair_id, ""),
                "region_stage": stage,
            }
        )
    result.sort(key=lambda row: str(row["pair_id"]))
    stage_dir = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage_dir.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(result), stage_dir / "registrations.parquet", compression="zstd")
    summary = {
        "schema_version": VERSION,
        "rankings_rows": len(rows),
        "registrations": len(result),
        "registrations_by_route": dict(Counter(row["predicted_route"] for row in result)),
        "region_stage": dict(Counter(row["region_stage"] for row in result)),
        "regions": len({row["photo_region_id"] for row in result if row["photo_region_id"]}),
        "multi_relation_regions": len(
            {row["photo_region_id"] for row in result if (row["region_relation_count"] or 0) > 1}
        ),
        "multi_object_regions": len(
            {row["photo_region_id"] for row in result if (row["region_object_count"] or 0) > 1}
        ),
        "photo_locations": len({row["photo_file_location_id"] for row in result}),
        "sides": len({row["normalized_subject_id"] for row in result}),
        "inputs": {"rankings": sha256_file(rankings_path), "census": sha256_file(census_dir / "pair_census.parquet")},
        "config": {"final_threshold": FINAL_THRESHOLD, "region_overlap_iom": REGION_OVERLAP},
    }
    _write_json(stage_dir / "summary.json", summary)
    success = {
        "schema_version": f"{VERSION}-success",
        "outputs": {name: sha256_file(stage_dir / name) for name in ("registrations.parquet", "summary.json")},
    }
    _write_json(stage_dir / "success.json", success)
    os.replace(stage_dir, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("regions")
    one.add_argument("--rankings", type=Path, required=True)
    one.add_argument("--census-dir", type=Path, required=True)
    one.add_argument("--output-dir", type=Path, required=True)
    one.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command == "regions":
        result = regions(
            rankings_path=args.rankings, census_dir=args.census_dir, output_dir=args.output_dir, workers=args.workers
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
