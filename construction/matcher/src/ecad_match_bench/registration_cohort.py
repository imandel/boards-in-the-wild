"""Plan deterministic positive-only cohorts for real-photo registration experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def _order(row: dict[str, Any]) -> str:
    return hashlib.sha256(f"registration-cohort/v1:{row['benchmark_row_id']}".encode()).hexdigest()


def build(
    *,
    benchmark_path: Path,
    renders_path: Path,
    output_dir: Path,
    split: str = "calibration",
    anchors_per_tier: int = 32,
    challenge_per_task: int = 64,
    render_variants_per_subject: int = 2,
    challenge_tasks: tuple[str, ...] = ("accepted_registration", "transform_recovery"),
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    benchmark = [row for row in pq.read_table(benchmark_path).to_pylist() if row["split"] == split]
    strata: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in benchmark:
        if row["row_kind"] == "legacy_accepted_anchor":
            strata[row["evidence_tier"]].append(row)
        elif row["derived_task"] in challenge_tasks:
            strata[row["derived_task"]].append(row)
    selected: list[dict[str, Any]] = []
    for stratum, rows in sorted(strata.items()):
        rows.sort(key=_order)
        limit = (
            anchors_per_tier
            if stratum
            in {
                "accepted_below_25",
                "accepted_25_75",
                "accepted_75_150",
                "accepted_150_plus",
            }
            else challenge_per_task
        )
        selected.extend(rows[:limit])
    selected.sort(key=lambda row: row["benchmark_row_id"])

    wanted = {(row["normalized_board_id"], row["side"]) for row in selected}
    render_map: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    columns = [
        "normalized_board_id",
        "side",
        "render_variant",
        "render_path",
        "render_sha256",
        "render_recipe",
        "render_recipe_version",
        "success",
    ]
    for row in pq.read_table(renders_path, columns=columns).to_pylist():
        key = (row["normalized_board_id"], row["side"])
        if key in wanted and row["success"] and row["render_path"]:
            render_map[key].append(row)

    planned: list[dict[str, Any]] = []
    missing: list[str] = []
    preference = {"v3_base": 0, "v3_clip_bold": 1, "base": 2, "clip_bold": 3}
    for row in selected:
        candidates = sorted(
            render_map[(row["normalized_board_id"], row["side"])],
            key=lambda value: (
                preference.get(value["render_variant"], 99),
                value["render_variant"],
            ),
        )
        unique: list[dict[str, Any]] = []
        seen_sha: set[str] = set()
        for candidate in candidates:
            identity = candidate["render_sha256"] or candidate["render_path"]
            if identity in seen_sha:
                continue
            seen_sha.add(identity)
            unique.append(candidate)
            if len(unique) == render_variants_per_subject:
                break
        if not unique and row["render_path"]:
            unique = [
                {
                    "render_variant": row["render_variant"],
                    "render_path": row["render_path"],
                    "render_sha256": "",
                    "render_recipe": "legacy_attempt_fallback",
                    "render_recipe_version": "",
                }
            ]
        if not unique:
            missing.append(row["benchmark_row_id"])
            continue
        for candidate in unique:
            planned.append(
                {
                    **row,
                    "experiment_render_variant": candidate["render_variant"],
                    "experiment_render_path": candidate["render_path"],
                    "experiment_render_sha256": candidate["render_sha256"] or "",
                    "experiment_render_recipe": candidate["render_recipe"],
                    "experiment_render_recipe_version": candidate["render_recipe_version"],
                }
            )
    planned.sort(
        key=lambda row: (
            row["benchmark_row_id"],
            row["experiment_render_variant"],
        )
    )
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    cohort_path = stage / "cohort.parquet"
    pq.write_table(pa.Table.from_pylist(planned), cohort_path, compression="zstd")
    summary = {
        "schema_version": "registration-positive-cohort/v1",
        "split": split,
        "benchmark_subjects": len(selected),
        "planned_render_pairs": len(planned),
        "missing_render_subjects": len(missing),
        "subjects_by_tier": dict(sorted(Counter(row["evidence_tier"] for row in selected).items())),
        "pairs_by_render_variant": dict(
            sorted(Counter(row["experiment_render_variant"] for row in planned).items())
        ),
        "benchmark_sha256": sha256_file(benchmark_path),
        "renders_sha256": sha256_file(renders_path),
        "selection": {
            "anchors_per_tier": anchors_per_tier,
            "challenge_per_task": challenge_per_task,
            "render_variants_per_subject_max": render_variants_per_subject,
            "deduplicate_equal_render_sha256": True,
        },
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "registration-positive-cohort-success/v1",
        "cohort_sha256": sha256_file(cohort_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="calibration")
    parser.add_argument("--anchors-per-tier", type=int, default=32)
    parser.add_argument("--challenge-per-task", type=int, default=64)
    parser.add_argument("--render-variants-per-subject", type=int, default=2)
    parser.add_argument("--challenge-task", action="append")
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                benchmark_path=args.benchmark,
                renders_path=args.renders,
                output_dir=args.output_dir,
                split=args.split,
                anchors_per_tier=args.anchors_per_tier,
                challenge_per_task=args.challenge_per_task,
                render_variants_per_subject=args.render_variants_per_subject,
                challenge_tasks=tuple(args.challenge_task)
                if args.challenge_task
                else ("accepted_registration", "transform_recovery"),
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
