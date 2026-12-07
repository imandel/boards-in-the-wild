"""Cross-run validation for merged full-corpus SAM 3.1 observations."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

VERSION = "ecad-sam3.1-full-validation/v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values: list[float]) -> dict[str, float]:
    array = pa.array(values, type=pa.float64())
    return {
        str(point): float(pc.quantile(array, q=point)[0].as_py())
        for point in (0, 0.5, 0.9, 0.99, 1)
    }


def recall(groups: dict[str, list[dict[str, Any]]], score, k: int) -> float:
    hits = 0
    for rows in groups.values():
        ranked = sorted(rows, key=lambda row: (-score(row), row["example_id"]))
        hits += any(row["is_accepted_reference"] for row in ranked[:k])
    return hits / len(groups)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--representative-manifest", type=Path, required=True)
    parser.add_argument("--representative-observations", type=Path, required=True)
    parser.add_argument("--representative-groups", type=Path, required=True)
    parser.add_argument("--mixed-observations", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")

    full_rows = pq.read_table(args.merged).to_pylist()
    full = {row["file_location_id"]: row for row in full_rows}
    if len(full) != len(full_rows):
        raise RuntimeError("full observations contain duplicate file-location IDs")
    representative_manifest = {
        row["example_id"]: row["file_location_id"]
        for row in pq.read_table(args.representative_manifest).to_pylist()
    }
    representative_rows = [
        row
        for row in pq.read_table(args.representative_observations).to_pylist()
        if row["prompt"] == "electronics board"
    ]
    overlap = [row for row in representative_rows if row["file_location_id"] in full]
    score_differences = []
    instance_count_differences = 0
    proposal_presence_flips = 0
    top_box_differences = []
    top_box_outliers = []
    top_mask_area_differences = []
    for row in overlap:
        current = full[row["file_location_id"]]
        score_differences.append(abs(float(row["max_score"]) - float(current["max_score"])))
        instance_count_differences += row["instance_count"] != current["instance_count"]
        proposal_presence_flips += (row["instance_count"] == 0) != (current["instance_count"] == 0)
        if row["instance_count"] and current["instance_count"]:
            box_difference = max(
                abs(left - right)
                for left, right in zip(
                    row["boxes_xyxy_normalized"][0],
                    current["boxes_xyxy_normalized"][0],
                    strict=True,
                )
            )
            top_box_differences.append(box_difference)
            top_mask_area_differences.append(
                abs(row["mask_area_fractions"][0] - current["mask_area_fractions"][0])
            )
            if box_difference > 0.01:
                top_box_outliers.append(
                    {
                        "file_location_id": row["file_location_id"],
                        "max_coordinate_difference": box_difference,
                        "representative_top_scores": row["scores"][:2],
                        "full_top_scores": current["scores"][:2],
                    }
                )

    representative_score = {
        row["example_id"]: float(row["max_score"]) for row in representative_rows
    }
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pq.read_table(args.representative_groups).to_pylist():
        groups[row["group_id"]].append(row)
    complete_groups = {
        group_id: rows
        for group_id, rows in groups.items()
        if all(representative_manifest[row["example_id"]] in full for row in rows)
    }
    rank_metrics = {}
    for k in (1, 3, 5, 8, 16):
        old = recall(
            complete_groups,
            lambda row: representative_score[row["example_id"]],
            k,
        )
        new = recall(
            complete_groups,
            lambda row: float(full[representative_manifest[row["example_id"]]]["max_score"]),
            k,
        )
        rank_metrics[str(k)] = {
            "representative_recall": old,
            "full_run_recall": new,
            "difference": new - old,
        }

    mixed_metrics = None
    if args.mixed_observations:
        mixed = pq.read_table(args.mixed_observations).to_pylist()
        mixed_overlap = [row for row in mixed if row["file_location_id"] in full]
        differences = [
            abs(float(row["max_score"]) - float(full[row["file_location_id"]]["max_score"]))
            for row in mixed_overlap
        ]
        mixed_metrics = {
            "rows": len(mixed),
            "overlap_rows": len(mixed_overlap),
            "proposal_presence_flips": sum(
                (row["instance_count"] == 0)
                != (full[row["file_location_id"]]["instance_count"] == 0)
                for row in mixed_overlap
            ),
            "max_score_absolute_difference": quantiles(differences),
        }

    passed = (
        len(full_rows) == 79_144
        and len(overlap) >= 6_300
        and proposal_presence_flips == 0
        and max(score_differences) <= 0.02
        and all(abs(metric["difference"]) <= 0.005 for metric in rank_metrics.values())
        and len(top_box_outliers) <= 5
    )
    summary = {
        "implementation_version": VERSION,
        "status": "passed" if passed else "failed",
        "full_rows": len(full_rows),
        "representative": {
            "rows": len(representative_rows),
            "overlap_rows": len(overlap),
            "missing_rows": len(representative_rows) - len(overlap),
            "max_score_absolute_difference": quantiles(score_differences),
            "instance_count_differences": instance_count_differences,
            "proposal_presence_flips": proposal_presence_flips,
            "top_box_coordinate_absolute_difference": quantiles(top_box_differences),
            "top_box_outliers_over_0_01": top_box_outliers,
            "top_mask_area_absolute_difference": quantiles(top_mask_area_differences),
            "complete_candidate_groups": len(complete_groups),
            "complete_candidate_pairs": sum(len(rows) for rows in complete_groups.values()),
            "rank_metrics": rank_metrics,
        },
        "mixed_review_seed": mixed_metrics,
        "interpretation": (
            "Ampere GPU executions are not bit-identical near the 0.01 inference threshold, "
            "but proposal presence, max scores, spatial proposals, and benchmark ranking are stable."
        ),
    }
    args.out.mkdir(parents=True)
    (args.out / "validation.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-sam3.1-full-validation-artifacts/v1",
        "inputs": {
            "merged_sha256": sha256(args.merged),
            "representative_manifest_sha256": sha256(args.representative_manifest),
            "representative_observations_sha256": sha256(args.representative_observations),
            "representative_groups_sha256": sha256(args.representative_groups),
            "mixed_observations_sha256": sha256(args.mixed_observations)
            if args.mixed_observations
            else None,
        },
        "outputs": {"validation.json": {"sha256": sha256(args.out / "validation.json")}},
    }
    artifact_path = args.out / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    temporary = args.out / "success.json.partial"
    temporary.write_text(
        json.dumps(
            {
                "status": summary["status"],
                "implementation_version": VERSION,
                "artifact_manifest_sha256": sha256(artifact_path),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, args.out / "success.json")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
