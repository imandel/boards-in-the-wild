"""Analyze quality-aware LoMa shortlist plus RoMa verification rankings."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def _projective_distortion(row: dict[str, Any]) -> float | None:
    if not row["q75_homography_json"]:
        return None
    render = cv2.imread(row["render_path"], cv2.IMREAD_GRAYSCALE)
    if render is None:
        return None
    height, width = render.shape
    homography = np.asarray(json.loads(row["q75_homography_json"]), dtype=np.float64)
    corners = np.float32([[[0, 0], [width, 0], [width, height], [0, height]]])
    projected = cv2.perspectiveTransform(corners, homography)[0]
    if not np.isfinite(projected).all():
        return None
    edges = np.roll(projected, -1, axis=0) - projected
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 1e-6):
        return None
    right_angle_error = max(
        abs(
            float(
                np.dot(edges[index], edges[(index + 1) % 4])
                / (lengths[index] * lengths[(index + 1) % 4])
            )
        )
        for index in range(4)
    )
    opposite_edge_asymmetry = abs(math.log((lengths[0] + 1) / (lengths[2] + 1))) + abs(
        math.log((lengths[1] + 1) / (lengths[3] + 1))
    )
    return right_angle_error + opposite_edge_asymmetry


def _score(
    row: dict[str, Any], *, consensus_threshold: float
) -> tuple[float, dict[str, Any]]:
    agreement = row["loma_roma_corner_delta"]
    consensus = agreement is not None and agreement <= consensus_threshold
    area = float(row["q75_projected_area_ratio"] or 0)
    in_frame = float(row["q75_projected_in_frame_fraction"] or 0)
    geometry_gate = row["q75_status"] == "succeeded" and in_frame >= 0.5 and 0.002 <= area <= 2
    source_coverage = min(
        float(row["q75_source_grid_coverage"] or 0),
        float(row["loma_source_grid_coverage"] or 0),
    )
    score = (
        (10_000_000 if consensus else 0)
        + (1_000_000 if geometry_gate else 0)
        + source_coverage * 10_000
        + math.log1p(int(row["q75_inlier_count"] or 0)) * 100
        + math.log1p(int(row["loma_inlier_count"] or 0)) * 50
        - min(float(row["q75_symmetric_error_median"] or 1000), 1000)
        + float(row["media_quality_score"]) * 20
    )
    return score, {
        "consensus_within_2pct": consensus,
        "consensus_accepted": consensus,
        "consensus_threshold": consensus_threshold,
        "geometry_gate": geometry_gate,
        "joint_source_coverage": source_coverage,
    }


def run(
    *,
    attempt_paths: list[Path],
    target_recall_path: Path,
    original_pairs_path: Path,
    output_dir: Path,
    consensus_threshold: float = 0.02,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    pairs = {
        row["pair_id"]: row for row in pq.read_table(original_pairs_path).to_pylist()
    }
    rows: list[dict[str, Any]] = []
    for path in attempt_paths:
        rows.extend(
            {**pairs[row["pair_id"]], **row}
            for row in pq.read_table(path).to_pylist()
        )
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        score, evidence = _score(row, consensus_threshold=consensus_threshold)
        row.update(
            {
                "cascade_score": score,
                "projective_distortion": _projective_distortion(row),
                **evidence,
            }
        )
        groups[row["board_side_group_id"]].append(row)
    rankings: list[dict[str, Any]] = []
    rank_by_pair: dict[str, int] = {}
    selections: list[dict[str, Any]] = []
    for group_id, candidates in sorted(groups.items()):
        ordered = sorted(candidates, key=lambda row: (-row["cascade_score"], row["pair_id"]))
        for rank, row in enumerate(ordered, 1):
            rank_by_pair[row["pair_id"]] = rank
            rankings.append({**row, "cascade_rank": rank, "shortlist_size": len(ordered)})
        winner = ordered[0]
        selection_status = (
            "accepted"
            if winner["consensus_within_2pct"] and winner["geometry_gate"]
            else "uncertain"
            if winner["geometry_gate"]
            else "no_plausible_match"
        )
        selections.append(
            {
                **winner,
                "cascade_rank": 1,
                "shortlist_size": len(ordered),
                "selection_status": selection_status,
            }
        )
    weak_targets = pq.read_table(target_recall_path).to_pylist()
    target_rows: list[dict[str, Any]] = []
    for target in weak_targets:
        rank = rank_by_pair.get(target["pair_id"])
        target_rows.append({**target, "cascade_rank": rank})
    ks = (1, 3, 5, 10, 20)

    def recalls(subset: list[dict[str, Any]]) -> dict[str, float]:
        return {
            f"recall_at_{k}": sum(
                row["cascade_rank"] is not None and row["cascade_rank"] <= k for row in subset
            )
            / len(subset)
            if subset
            else None
            for k in ks
        }

    original_pair_count = pq.read_metadata(original_pairs_path).num_rows
    summary: dict[str, Any] = {
        "schema_version": "loma-roma-quality-cascade-analysis/v1",
        "original_candidate_pairs": original_pair_count,
        "roma_evaluated_pairs": len(rows),
        "candidate_reduction_fraction": 1 - len(rows) / original_pair_count,
        "board_side_groups": len(groups),
        "roma_evaluations_per_side_mean": len(rows) / len(groups),
        "weak_legacy_targets": len(target_rows),
        "weak_target_shortlist_recall": (
            sum(row["shortlisted"] for row in target_rows) / len(target_rows)
            if target_rows
            else None
        ),
        "weak_target_recall": recalls(target_rows),
        "consensus_within_2pct_fraction": sum(row["consensus_within_2pct"] for row in rows)
        / len(rows),
        "selected_consensus_within_2pct_fraction": sum(
            row["consensus_within_2pct"] for row in selections
        )
        / len(selections),
        "selected_geometry_gate_fraction": sum(row["geometry_gate"] for row in selections)
        / len(selections),
        "selection_status_counts": {
            status: sum(row["selection_status"] == status for row in selections)
            for status in ("accepted", "uncertain", "no_plausible_match")
        },
        "score_contract": {
            "consensus": (
                "LoMa/RoMa normalized mean corner delta "
                f"<={100 * consensus_threshold:g}%"
            ),
            "consensus_threshold": consensus_threshold,
            "geometry": "q75 in-frame >=0.5 and projected area in [0.002,2]",
            "identity": "joint source coverage, q75/LoMa inliers, q75 symmetric error",
            "quality_tiebreak": "20 * media_quality_score",
            "directness": "measured and reported separately; no learned identity claim",
            "target_grid_coverage_used": False,
        },
        "labels_requested": False,
        "legacy_targets_are_weak_evidence": True,
        "experiment_not_promoted": True,
    }
    by_tier: dict[str, Any] = {}
    for tier in sorted({row["legacy_score_tier"] for row in target_rows}):
        subset = [row for row in target_rows if row["legacy_score_tier"] == tier]
        by_tier[tier] = {"n": len(subset), **recalls(subset)}
    summary["by_legacy_score_tier"] = by_tier
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    rankings_path = stage / "rankings.parquet"
    selections_path = stage / "selections.parquet"
    targets_path = stage / "weak_target_ranks.parquet"
    pq.write_table(pa.Table.from_pylist(rankings), rankings_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(selections), selections_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(target_rows), targets_path, compression="zstd")
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "loma-roma-quality-cascade-analysis-success/v1",
        "rankings_sha256": sha256_file(rankings_path),
        "selections_sha256": sha256_file(selections_path),
        "weak_target_ranks_sha256": sha256_file(targets_path),
        "summary_sha256": sha256_file(summary_path),
        "attempts_sha256": [sha256_file(path) for path in attempt_paths],
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=Path, action="append", required=True)
    parser.add_argument("--target-recall", type=Path, required=True)
    parser.add_argument("--original-pairs", type=Path, required=True)
    parser.add_argument("--consensus-threshold", type=float, default=0.02)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                attempt_paths=args.attempts,
                target_recall_path=args.target_recall,
                original_pairs_path=args.original_pairs,
                output_dir=args.output_dir,
                consensus_threshold=args.consensus_threshold,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
