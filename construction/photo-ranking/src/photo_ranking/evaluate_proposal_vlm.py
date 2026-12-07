"""Evaluate VLM crop routing against completed human SAM-proposal labels."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "ecad-sam3-proposal-vlm-evaluation/v1"
POPULATED = {
    "single_populated_physical",
    "multiple_populated_physical",
    "mixed_populated_and_bare_physical",
}
PHYSICAL = POPULATED | {"bare_or_sparse_physical"}
EXPECTED_ROUTE = {
    "single_populated_physical": "PRIMARY",
    "multiple_populated_physical": "PRIMARY",
    "mixed_populated_and_bare_physical": "PRIMARY",
    "bare_or_sparse_physical": "FALLBACK",
    "render_or_diagram": "FALLBACK",
    "not_a_board_or_bad_crop": "OBVIOUS_REJECT",
    "unclear": "FALLBACK",
}


def jsonl(path: Path) -> dict[str, dict[str, Any]]:
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["example_id"]] = row
    return latest


def binary_metrics(rows: list[dict[str, Any]], truth, prediction) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        actual = bool(truth(row))
        predicted = bool(prediction(row))
        if actual and predicted:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "accuracy": (tp + tn) / len(rows) if rows else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new namespace")
    human = {row["subject_id"]: row for row in pq.read_table(args.human).to_pylist()}
    model_results = {}
    joined_all = []
    for path in args.prediction:
        predictions = jsonl(path)
        if set(predictions) != set(human):
            raise RuntimeError(f"prediction IDs mismatch for {path}")
        model_name = next(iter(predictions.values()))["model"]
        rows = []
        errors = []
        cost = 0.0
        for subject_id in sorted(human):
            label = human[subject_id]["label"]
            prediction = predictions[subject_id]
            cost += float((prediction.get("usage") or {}).get("cost") or 0)
            if prediction.get("status") != "ok":
                errors.append(subject_id)
                continue
            row = {
                "subject_id": subject_id,
                "human_label": label,
                "expected_route": EXPECTED_ROUTE[label],
                "predicted_route": prediction["routing_tier"],
                "image_kind": prediction["image_kind"],
                "contains_physical_pcb": prediction["contains_physical_pcb"],
                "multiple_boards": prediction["multiple_boards"],
                "boards_json": json.dumps(prediction.get("boards", []), sort_keys=True),
                "reason": prediction.get("reason", ""),
                "model": model_name,
            }
            rows.append(row)
            joined_all.append(row)
        exact = sum(row["expected_route"] == row["predicted_route"] for row in rows)
        multiple_subset = [
            row
            for row in rows
            if row["human_label"] in {"single_populated_physical", "multiple_populated_physical"}
        ]
        model_results[model_name] = {
            "completed": len(rows),
            "errors": len(errors),
            "error_subject_ids": errors,
            "reported_cost_usd": cost,
            "exact_three_route_accuracy": exact / len(rows) if rows else None,
            "exact_three_route_correct": exact,
            "route_confusion": {
                expected: dict(
                    sorted(
                        Counter(
                            row["predicted_route"]
                            for row in rows
                            if row["expected_route"] == expected
                        ).items()
                    )
                )
                for expected in ("PRIMARY", "FALLBACK", "OBVIOUS_REJECT")
            },
            "route_by_human_label": {
                label: dict(
                    sorted(
                        Counter(
                            row["predicted_route"] for row in rows if row["human_label"] == label
                        ).items()
                    )
                )
                for label in sorted({row["human_label"] for row in rows})
            },
            "populated_primary": binary_metrics(
                rows,
                lambda row: row["human_label"] in POPULATED,
                lambda row: row["predicted_route"] == "PRIMARY",
            ),
            "not_board_reject": binary_metrics(
                rows,
                lambda row: row["human_label"] == "not_a_board_or_bad_crop",
                lambda row: row["predicted_route"] == "OBVIOUS_REJECT",
            ),
            "physical_presence": binary_metrics(
                rows,
                lambda row: row["human_label"] in PHYSICAL,
                lambda row: row["contains_physical_pcb"] == "yes",
            ),
            "render_kind": binary_metrics(
                rows,
                lambda row: row["human_label"] == "render_or_diagram",
                lambda row: row["image_kind"] in {"render_or_pinout", "layout_or_diagram"},
            ),
            "multiple_populated_detection": binary_metrics(
                multiple_subset,
                lambda row: row["human_label"] == "multiple_populated_physical",
                lambda row: row["multiple_boards"] == "yes",
            ),
        }
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_review_complete",
        "human_subjects": len(human),
        "models": model_results,
        "limitations": [
            "Proposal crops are enriched for VLM multiple-board predictions and are not prevalence-representative.",
            "The crop-only call does not receive whole-image context.",
            "Multiple-board labels identify SAM under-segmentation, not cross-proposal board identity.",
        ],
    }
    args.out.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(joined_all), args.out / "proposal_vlm_joined.parquet", compression="zstd")
    (args.out / "evaluation.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.out / "success.json").write_text(
        json.dumps({"status": "experimental_review_complete", "models": len(model_results)}, indent=2, sort_keys=True)
        + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
