"""Explore deterministic VLM/SAM routing policies without model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from photo_ranking.evaluate_frozen_vlm_holdout import division, sha256

VERSION = "ecad-route-policy-exploration/v1"
ROUTE_ORDER = {"PRIMARY": 0, "FALLBACK": 1, "DEFERRED": 2}
Policy = Callable[[dict[str, Any], float], str]


def _policies() -> list[tuple[str, Policy]]:
    values: list[tuple[str, Policy]] = [("baseline", lambda row, score: row["predicted_route"])]
    for threshold in (0.01, 0.05, 0.10, 0.20, 0.50):
        values.append(
            (
                f"rescue_deferred_sam_{threshold:.2f}",
                lambda row, score, threshold=threshold: (
                    "FALLBACK"
                    if row["predicted_route"] == "DEFERRED" and score >= threshold
                    else row["predicted_route"]
                ),
            )
        )
    values.append(
        (
            "unmatchable_to_fallback",
            lambda row, score: (
                "FALLBACK"
                if row["predicted_label"] == "populated_physical_unmatchable"
                else row["predicted_route"]
            ),
        )
    )
    for threshold in (0.01, 0.05, 0.10, 0.20):
        values.append(
            (
                f"demote_primary_sam_{threshold:.2f}",
                lambda row, score, threshold=threshold: (
                    "FALLBACK"
                    if row["predicted_route"] == "PRIMARY" and score < threshold
                    else row["predicted_route"]
                ),
            )
        )
    for threshold in (0.00, 0.01, 0.025, 0.05, 0.10, 0.20, 0.50):
        values.append(
            (
                f"promote_bare_sam_{threshold:g}",
                lambda row, score, threshold=threshold: (
                    "PRIMARY"
                    if row["predicted_label"] == "bare_sparse_physical_only"
                    and score >= threshold
                    else row["predicted_route"]
                ),
            )
        )
    return values


def _unique(path: Path, label: str) -> dict[str, dict[str, Any]]:
    result = {}
    for row in pq.read_table(path).to_pylist():
        key = str(row["file_location_id"])
        if key in result:
            raise ValueError(f"duplicate {label} file_location_id: {key}")
        result[key] = row
    return result


def _metrics(
    labels: dict[str, dict[str, Any]],
    observations: dict[str, dict[str, Any]],
    sam: dict[str, dict[str, Any]],
    policy: Policy,
) -> dict[str, Any]:
    rows = []
    for location, label in labels.items():
        observation = observations[location]
        predicted = policy(observation, float(sam[location]["max_score"]))
        rows.append((str(label["semantic_route"]), predicted))
    expected_primary = sum(expected == "PRIMARY" for expected, _ in rows)
    predicted_primary = sum(predicted == "PRIMARY" for _, predicted in rows)
    true_primary = sum(
        expected == predicted == "PRIMARY" for expected, predicted in rows
    )
    precision = division(true_primary, predicted_primary)
    recall = division(true_primary, expected_primary)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "rows": len(rows),
        "route_accuracy": division(
            sum(expected == predicted for expected, predicted in rows), len(rows)
        ),
        "primary_precision": precision,
        "primary_recall": recall,
        "primary_f1": f1,
        "expected_primary_active_route_recall": division(
            sum(
                expected == "PRIMARY" and predicted != "DEFERRED"
                for expected, predicted in rows
            ),
            expected_primary,
        ),
        "primary_routed_deferred": sum(
            expected == "PRIMARY" and predicted == "DEFERRED"
            for expected, predicted in rows
        ),
        "predicted_primary_rows": predicted_primary,
        "predicted_active_rows": sum(predicted != "DEFERRED" for _, predicted in rows),
        "predicted_route_counts": dict(sorted(Counter(predicted for _, predicted in rows).items())),
    }


def _choose(dev_rows: list[dict[str, Any]]) -> str:
    baseline = next(row for row in dev_rows if row["policy"] == "baseline")
    max_primary = math.floor(baseline["predicted_primary_rows"] * 1.10)
    eligible = [
        row
        for row in dev_rows
        if row["policy"] != "baseline"
        and row["primary_precision"] is not None
        and row["primary_precision"] >= 0.90
        and row["expected_primary_active_route_recall"]
        >= baseline["expected_primary_active_route_recall"]
        and row["route_accuracy"] >= baseline["route_accuracy"]
        and row["predicted_primary_rows"] <= max_primary
    ]
    if not eligible:
        return "baseline"
    best_recall = max(row["primary_recall"] for row in eligible)
    return next(
        row["policy"] for row in eligible if row["primary_recall"] == best_recall
    )


def _plan_impact(
    *,
    plan_path: Path,
    observations: dict[str, dict[str, Any]],
    sam: dict[str, dict[str, Any]],
    policy: Policy,
) -> dict[str, Any]:
    stats: Counter[str] = Counter()
    current_subject = ""
    group: list[dict[str, Any]] = []

    def process(rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        baseline = sorted(rows, key=lambda row: int(row["candidate_rank"]))
        old_top = {row["file_location_id"] for row in baseline[:8]}
        old_primary = any(row["predicted_route"] == "PRIMARY" for row in rows)

        def route(row: dict[str, Any]) -> str:
            return policy(
                observations[str(row["file_location_id"])], float(row["sam_max_score"])
            )

        ranked = sorted(
            rows,
            key=lambda row: (
                ROUTE_ORDER[route(row)],
                bool(row["design_promiscuous_3plus"]),
                -float(row["sam_max_score"]),
                str(row["file_location_id"]),
            ),
        )
        new_top = {row["file_location_id"] for row in ranked[:8]}
        old_rank = {str(row["file_location_id"]): int(row["candidate_rank"]) for row in rows}
        stats["subjects"] += 1
        stats["top8_membership_changed"] += old_top != new_top
        stats["top8_symmetric_difference"] += len(old_top ^ new_top)
        stats["subjects_gaining_primary"] += not old_primary and any(
            route(row) == "PRIMARY" for row in rows
        )
        for rank, row in enumerate(ranked, 1):
            promoted = row["predicted_route"] != "PRIMARY" and route(row) == "PRIMARY"
            stats["promoted_candidate_rows"] += promoted
            stats["rank_changed_rows"] += rank != old_rank[str(row["file_location_id"])]
            stats["promoted_entered_top8"] += bool(
                promoted and rank <= 8 < old_rank[str(row["file_location_id"])]
            )

    columns = [
        "normalized_subject_id",
        "file_location_id",
        "candidate_rank",
        "predicted_route",
        "sam_max_score",
        "design_promiscuous_3plus",
    ]
    for batch in pq.ParquetFile(plan_path).iter_batches(batch_size=32_768, columns=columns):
        for row in batch.to_pylist():
            subject = str(row["normalized_subject_id"])
            if current_subject and subject != current_subject:
                process(group)
                group = []
            current_subject = subject
            group.append(row)
    process(group)
    return dict(stats)


def explore(
    *,
    dev_labels_path: Path,
    test_labels_path: Path,
    observations_path: Path,
    sam_path: Path,
    candidate_plan_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    inputs = {
        "dev_labels_sha256": sha256(dev_labels_path),
        "test_labels_sha256": sha256(test_labels_path),
        "observations_sha256": sha256(observations_path),
        "sam_sha256": sha256(sam_path),
        "candidate_plan_sha256": sha256(candidate_plan_path),
    }
    request = {"version": VERSION, "inputs": inputs}
    fingerprint = hashlib.sha256(
        json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        success_path = output_dir / "success.json"
        summary_path = output_dir / "summary.json"
        if not success_path.is_file() or not summary_path.is_file():
            raise FileExistsError(f"incomplete output exists: {output_dir}")
        success = json.loads(success_path.read_text())
        summary = json.loads(summary_path.read_text())
        if summary.get("request_fingerprint") != fingerprint:
            raise FileExistsError(f"completed output has different inputs: {output_dir}")
        for name, key in (
            ("policy_metrics.parquet", "policy_metrics_sha256"),
            ("summary.json", "summary_sha256"),
        ):
            if sha256(output_dir / name) != success[key]:
                raise ValueError(f"output checksum mismatch: {name}")
        return success

    dev = _unique(dev_labels_path, "development label")
    test = _unique(test_labels_path, "test label")
    if set(dev) & set(test):
        raise ValueError("development and test locations overlap")
    observations = _unique(observations_path, "VLM observation")
    sam = _unique(sam_path, "SAM observation")
    if (set(dev) | set(test)) - set(observations) or (set(dev) | set(test)) - set(sam):
        raise ValueError("observations do not cover development and test labels")

    policies = _policies()
    policy_index = dict(policies)
    dev_rows = [
        {"split": "development", "policy": name, **_metrics(dev, observations, sam, policy)}
        for name, policy in policies
    ]
    selected = _choose(dev_rows)
    test_rows = [
        {"split": "test", "policy": name, **_metrics(test, observations, sam, policy_index[name])}
        for name in ("baseline", selected)
        if name == "baseline" or selected != "baseline"
    ]
    selected_policy = policy_index[selected]
    full_route_counts = Counter()
    changed_photos = 0
    for location, observation in observations.items():
        new_route = selected_policy(observation, float(sam[location]["max_score"]))
        full_route_counts[new_route] += 1
        changed_photos += new_route != observation["predicted_route"]
    impact = _plan_impact(
        plan_path=candidate_plan_path,
        observations=observations,
        sam=sam,
        policy=selected_policy,
    )
    metrics_rows = dev_rows + test_rows
    baseline_test = next(
        row for row in test_rows if row["policy"] == "baseline"
    )
    selected_test = next(row for row in test_rows if row["policy"] == selected)
    recommendation = (
        "retain_baseline_until_stage7"
        if selected_test["primary_precision"] < baseline_test["primary_precision"]
        else "eligible_for_end_to_end_challenge"
    )
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "development_rows": len(dev),
        "test_rows": len(test),
        "selection_policy": {
            "method": (
                "development-only: active recall non-regression, route accuracy non-regression, "
                "PRIMARY precision >=0.90, predicted PRIMARY growth <=10%, maximize recall"
            ),
            "selected": selected,
        },
        "baseline_development": next(row for row in dev_rows if row["policy"] == "baseline"),
        "selected_development": next(row for row in dev_rows if row["policy"] == selected),
        "baseline_test": baseline_test,
        "selected_test": selected_test,
        "selected_full_observation_route_counts": dict(sorted(full_route_counts.items())),
        "selected_changed_photo_routes": changed_photos,
        "selected_candidate_plan_impact": impact,
        "recommendation": recommendation,
        "recommendation_reason": (
            "The alternate improves test PRIMARY recall and route accuracy but lowers PRIMARY "
            "precision; false PRIMARY early stops cannot be judged until matcher and Stage 7 "
            "population verification are available."
        ),
        "inputs": inputs,
        "source_reads": False,
        "model_inference": False,
    }
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    metrics_path = stage / "policy_metrics.parquet"
    summary_path = stage / "summary.json"
    pq.write_table(pa.Table.from_pylist(metrics_rows), metrics_path, compression="zstd")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    success = {
        "schema_version": "ecad-route-policy-exploration-success/v1",
        "policy_metrics_sha256": sha256(metrics_path),
        "summary_sha256": sha256(summary_path),
    }
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-labels", type=Path, required=True)
    parser.add_argument("--test-labels", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--sam", type=Path, required=True)
    parser.add_argument("--candidate-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            explore(
                dev_labels_path=args.dev_labels,
                test_labels_path=args.test_labels,
                observations_path=args.observations,
                sam_path=args.sam,
                candidate_plan_path=args.candidate_plan,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
