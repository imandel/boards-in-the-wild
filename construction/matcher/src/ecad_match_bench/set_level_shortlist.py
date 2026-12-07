"""Build a generous LoMa shortlist without conflating target coverage with identity."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def _identity_score(row: dict[str, Any]) -> float:
    if row["status"] != "succeeded":
        return -1e20
    in_frame = float(row["projected_in_frame_fraction"] or 0)
    area = float(row["projected_area_ratio"] or 0)
    gate = 1.0 if in_frame >= 0.5 and 0.002 <= area <= 2.0 else 0.0
    source_coverage = float(row["source_grid_coverage"] or 0)
    inliers = int(row["inlier_count"] or 0)
    ratio = float(row["inlier_ratio"] or 0)
    error = float(row["symmetric_error_median"] or 1000)
    return (
        gate * 1_000_000
        + source_coverage * 10_000
        + math.log1p(inliers) * 100
        + ratio * 50
        - min(error, 1000)
    )


def _media_quality_score(row: dict[str, Any]) -> float:
    if row.get("media_quality_score_v2") is not None:
        return float(row["media_quality_score_v2"])
    path = row["photo_path"].lower()
    name = Path(path).name
    score = math.log1p(int(row["catalog_size_bytes"]))
    if "/_product_images/" in path:
        score += 6
    if any(token in name for token in ("feature", "product", "hero")):
        score += 4
    if any(token in name for token in ("front", "back", "top", "bottom")):
        score += 2
    if any(token in path for token in ("schematic", "diagram", "hookup_guide")):
        score -= 5
    return score


def run(*, pairs_path: Path, attempts_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for attempt in pq.read_table(attempts_path).to_pylist():
        row = {**pairs[attempt["pair_id"]], **attempt}
        row["loma_identity_score"] = _identity_score(row)
        row["media_quality_score"] = _media_quality_score(row)
        groups[row["board_side_group_id"]].append(row)

    selected: list[dict[str, Any]] = []
    target_ranks: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    for group_id, rows in sorted(groups.items()):
        identity = sorted(rows, key=lambda row: (-row["loma_identity_score"], row["pair_id"]))
        inliers = sorted(
            rows,
            key=lambda row: (
                -int(row["inlier_count"] or 0),
                -float(row["source_grid_coverage"] or 0),
                row["pair_id"],
            ),
        )
        quality = sorted(rows, key=lambda row: (-row["media_quality_score"], row["pair_id"]))
        projected_detail = sorted(
            rows,
            key=lambda row: (
                -(
                    math.log1p(int(row["catalog_size_bytes"]))
                    + math.log1p(max(float(row["projected_area_ratio"] or 0), 0) * 1e6)
                ),
                row["pair_id"],
            ),
        )
        reasons: defaultdict[str, set[str]] = defaultdict(set)
        if len(rows) <= 22:
            for row in rows:
                reasons[row["pair_id"]].add("complete_small_group")
        else:
            for label, ranked, count in (
                ("identity_top12", identity, 12),
                ("inlier_top4", inliers, 4),
                ("media_quality_top6", quality, 6),
                ("projected_detail_top3", projected_detail, 3),
            ):
                for row in ranked[:count]:
                    reasons[row["pair_id"]].add(label)
        identity_rank = {row["pair_id"]: rank for rank, row in enumerate(identity, 1)}
        shortlist_ids = set(reasons)
        for row in rows:
            if row["legacy_accepted_target"]:
                target_ranks.append(
                    {
                        "pair_id": row["pair_id"],
                        "board_side_group_id": group_id,
                        "candidate_count": len(rows),
                        "identity_rank": identity_rank[row["pair_id"]],
                        "shortlisted": row["pair_id"] in shortlist_ids,
                        "legacy_score": row["legacy_score"],
                        "legacy_score_tier": row["legacy_score_tier"],
                    }
                )
        for row in rows:
            if row["pair_id"] not in shortlist_ids:
                continue
            selection_reason = ",".join(sorted(reasons[row["pair_id"]]))
            reason_counts.update(reasons[row["pair_id"]])
            selected.append(
                {
                    **pairs[row["pair_id"]],
                    "loma_status": row["status"],
                    "loma_reason_code": row["reason_code"],
                    "loma_identity_score": row["loma_identity_score"],
                    "loma_identity_rank": identity_rank[row["pair_id"]],
                    "loma_inlier_count": row["inlier_count"],
                    "loma_inlier_ratio": row["inlier_ratio"],
                    "loma_source_grid_coverage": row["source_grid_coverage"],
                    "loma_target_grid_coverage": row["target_grid_coverage"],
                    "loma_symmetric_error_median": row["symmetric_error_median"],
                    "loma_homography_json": row["homography_json"],
                    "media_quality_score": row["media_quality_score"],
                    "shortlist_reason": selection_reason,
                }
            )
    selected.sort(key=lambda row: row["pair_id"])
    target_ranks.sort(key=lambda row: row["pair_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    shortlist_path = stage / "shortlist.parquet"
    targets_path = stage / "target_recall.parquet"
    pq.write_table(pa.Table.from_pylist(selected), shortlist_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(target_ranks), targets_path, compression="zstd")
    summary = {
        "schema_version": "loma-set-level-shortlist/v1",
        "candidate_pairs": len(pairs),
        "shortlisted_pairs": len(selected),
        "candidate_reduction_fraction": 1 - len(selected) / len(pairs),
        "board_side_groups": len(groups),
        "weak_legacy_targets": len(target_ranks),
        "weak_target_shortlist_recall": (
            sum(row["shortlisted"] for row in target_ranks) / len(target_ranks)
            if target_ranks
            else None
        ),
        "selection_reason_counts": dict(sorted(reason_counts.items())),
        "ranking_note": "target-grid coverage intentionally excluded from identity score",
        "pairs_sha256": sha256_file(pairs_path),
        "attempts_sha256": sha256_file(attempts_path),
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "loma-set-level-shortlist-success/v1",
        "shortlist_sha256": sha256_file(shortlist_path),
        "target_recall_sha256": sha256_file(targets_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(pairs_path=args.pairs, attempts_path=args.attempts, output_dir=args.output_dir),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
