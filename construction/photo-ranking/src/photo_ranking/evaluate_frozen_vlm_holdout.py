"""Evaluate frozen production VLM observations on an independent human holdout."""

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

VERSION = "ecad-frozen-vlm-holdout-evaluation/v1"
ROUTES = ("PRIMARY", "FALLBACK", "DEFERRED")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def division(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [row for row in rows if row["status"] == "ok"]
    expected_primary = [row for row in completed if row["expected_route"] == "PRIMARY"]
    predicted_primary = [row for row in completed if row["predicted_route"] == "PRIMARY"]
    true_primary = sum(row["expected_route"] == "PRIMARY" for row in predicted_primary)
    expected_deferred = [row for row in completed if row["expected_route"] == "DEFERRED"]
    predicted_deferred = [row for row in completed if row["predicted_route"] == "DEFERRED"]
    true_deferred = sum(row["expected_route"] == "DEFERRED" for row in predicted_deferred)
    confusion = {
        expected: dict(
            sorted(
                Counter(
                    row["predicted_route"]
                    for row in completed
                    if row["expected_route"] == expected
                ).items()
            )
        )
        for expected in ROUTES
    }
    label_counts = Counter(row["expected_label"] for row in completed)
    label_recall = {
        label: division(
            sum(
                row["expected_label"] == label and row["predicted_label"] == label
                for row in completed
            ),
            count,
        )
        for label, count in sorted(label_counts.items())
    }
    return {
        "rows": len(rows),
        "completed": len(completed),
        "errors": len(rows) - len(completed),
        "route_accuracy": division(
            sum(row["expected_route"] == row["predicted_route"] for row in completed),
            len(completed),
        ),
        "route_confusion": confusion,
        "primary_precision": division(true_primary, len(predicted_primary)),
        "primary_recall": division(true_primary, len(expected_primary)),
        "expected_primary_active_route_recall": division(
            sum(row["predicted_route"] != "DEFERRED" for row in expected_primary),
            len(expected_primary),
        ),
        "primary_routed_deferred": sum(
            row["predicted_route"] == "DEFERRED" for row in expected_primary
        ),
        "deferred_precision": division(true_deferred, len(predicted_deferred)),
        "deferred_recall": division(true_deferred, len(expected_deferred)),
        "semantic_label_accuracy": division(
            sum(row["expected_label"] == row["predicted_label"] for row in completed),
            len(completed),
        ),
        "semantic_label_recall": label_recall,
        "predicted_primary_rows": len(predicted_primary),
    }


def _unique(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row["file_location_id"])
        if key in result:
            raise ValueError(f"duplicate {label} file_location_id: {key}")
        result[key] = row
    return result


def _strata(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {value: _metrics(group) for value, group in sorted(groups.items())}


def evaluate(
    *,
    labels_path: Path,
    observations_path: Path,
    output_dir: Path,
    direct_predictions_path: Path | None = None,
    direct_variant: str = "visible_substrate_v2",
) -> dict[str, Any]:
    input_hashes = {
        "labels_sha256": sha256(labels_path),
        "observations_sha256": sha256(observations_path),
        "direct_predictions_sha256": (
            sha256(direct_predictions_path) if direct_predictions_path else ""
        ),
    }
    request = {
        "implementation_version": VERSION,
        "inputs": input_hashes,
        "direct_variant": direct_variant if direct_predictions_path else "",
    }
    request_fingerprint = hashlib.sha256(
        json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        success_path = output_dir / "success.json"
        summary_path = output_dir / "summary.json"
        if not success_path.is_file() or not summary_path.is_file():
            raise FileExistsError(f"incomplete output exists: {output_dir}")
        success = json.loads(success_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("request_fingerprint") != request_fingerprint:
            raise FileExistsError(f"completed output has different inputs: {output_dir}")
        for name, key in (
            ("evaluation_rows.parquet", "evaluation_rows_sha256"),
            ("summary.json", "summary_sha256"),
        ):
            if sha256(output_dir / name) != success[key]:
                raise ValueError(f"completed output checksum mismatch: {name}")
        return success

    labels = _unique(pq.read_table(labels_path).to_pylist(), "label")
    observations = _unique(
        pq.read_table(observations_path).to_pylist(), "observation"
    )
    missing = sorted(set(labels) - set(observations))
    if missing:
        raise ValueError(f"production observations missing {len(missing)} holdout rows")

    direct: dict[str, dict[str, Any]] = {}
    if direct_predictions_path:
        direct_rows = [
            row
            for row in pq.read_table(direct_predictions_path).to_pylist()
            if row["variant"] == direct_variant
        ]
        direct = _unique(direct_rows, "direct prediction")
        if set(labels) - set(direct):
            raise ValueError("direct predictions do not cover the full holdout")

    rows = []
    for location, label in sorted(labels.items()):
        observation = observations[location]
        direct_row = direct.get(location)
        row = {
            "subject_id": str(label["subject_id"]),
            "example_id": str(label["example_id"]),
            "file_location_id": location,
            "source_dataset": str(label["source_dataset"]),
            "source_format": str(label["source_format"]),
            "selection_bucket": str(label["selection_bucket"]),
            "sam_max_score": float(label["sam_max_score"]),
            "expected_label": str(label["interpreted_human_label"]),
            "expected_route": str(label["semantic_route"]),
            "predicted_label": str(observation["predicted_label"]),
            "predicted_route": str(observation["predicted_route"]),
            "status": str(observation["status"]),
            "error": str(observation["error"] or ""),
            "estimated_batch_cost_usd": float(
                observation["estimated_batch_cost_usd"] or 0
            ),
            "route_correct": observation["predicted_route"] == label["semantic_route"],
            "label_correct": (
                observation["predicted_label"] == label["interpreted_human_label"]
            ),
            "expected_primary_kept_active": bool(
                label["semantic_route"] == "PRIMARY"
                and observation["predicted_route"] != "DEFERRED"
            ),
            "direct_variant": direct_variant if direct_row else "",
            "direct_predicted_label": str(direct_row["predicted_label"])
            if direct_row
            else "",
            "direct_predicted_route": str(direct_row["predicted_route"])
            if direct_row
            else "",
            "batch_direct_route_disagreement": bool(
                direct_row
                and observation["predicted_route"] != direct_row["predicted_route"]
            ),
            "batch_direct_label_disagreement": bool(
                direct_row
                and observation["predicted_label"] != direct_row["predicted_label"]
            ),
        }
        rows.append(row)

    overall = _metrics(rows)
    batch_cost = sum(row["estimated_batch_cost_usd"] for row in rows)
    summary: dict[str, Any] = {
        "schema_version": VERSION,
        "request_fingerprint": request_fingerprint,
        "holdout_warning": (
            "Independent challenge-balanced holdout; metrics do not estimate corpus prevalence."
        ),
        "model_observation_role": "routing evidence, not population or relation truth",
        "label_rows": len(labels),
        "production_observation_rows": len(observations),
        "joined_rows": len(rows),
        "overall": overall,
        "by_source_format": _strata(rows, "source_format"),
        "by_selection_bucket": _strata(rows, "selection_bucket"),
        "holdout_estimated_batch_cost_usd": batch_cost,
        "projected_batch_cost_at_79144_usd": division(batch_cost, len(rows)) * 79_144,
        "inputs": input_hashes,
    }
    if direct:
        batch_right_direct_wrong = sum(
            row["route_correct"]
            and row["direct_predicted_route"] != row["expected_route"]
            for row in rows
        )
        direct_right_batch_wrong = sum(
            not row["route_correct"]
            and row["direct_predicted_route"] == row["expected_route"]
            for row in rows
        )
        summary["direct_comparison"] = {
            "variant": direct_variant,
            "route_disagreements": sum(
                row["batch_direct_route_disagreement"] for row in rows
            ),
            "label_disagreements": sum(
                row["batch_direct_label_disagreement"] for row in rows
            ),
            "batch_right_direct_wrong": batch_right_direct_wrong,
            "direct_right_batch_wrong": direct_right_batch_wrong,
            "direct_metrics": _metrics(
                [
                    {
                        **row,
                        "predicted_label": row["direct_predicted_label"],
                        "predicted_route": row["direct_predicted_route"],
                    }
                    for row in rows
                ]
            ),
        }

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    rows_path = stage / "evaluation_rows.parquet"
    summary_path = stage / "summary.json"
    pq.write_table(pa.Table.from_pylist(rows), rows_path, compression="zstd")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    success = {
        "schema_version": "ecad-frozen-vlm-holdout-evaluation-success/v1",
        "evaluation_rows_sha256": sha256(rows_path),
        "summary_sha256": sha256(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--direct-predictions", type=Path)
    parser.add_argument("--direct-variant", default="visible_substrate_v2")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                labels_path=args.labels,
                observations_path=args.observations,
                direct_predictions_path=args.direct_predictions,
                direct_variant=args.direct_variant,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
