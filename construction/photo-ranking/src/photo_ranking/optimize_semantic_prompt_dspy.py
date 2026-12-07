"""Run bounded multimodal GEPA optimization for whole-image PCB routing."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Literal

import dspy
import pyarrow as pa
import pyarrow.parquet as pq
from dspy.teleprompt.gepa.instruction_proposal import MultiModalInstructionProposer

from photo_ranking.gemini_batch_smoke import sha256

VERSION = "ecad-gemini31-whole-image-gepa/v1"
STUDENT = "gemini/gemini-3.1-flash-lite"
REFLECTION = "gemini/gemini-3.5-flash"
RouteLabel = Literal[
    "single_populated_matchable",
    "multiple_populated_matchable",
    "mixed_populated_and_nonprimary",
    "populated_physical_unmatchable",
    "bare_sparse_physical_only",
    "render_ecad_only",
    "no_useful_visible_board",
    "unclear",
]
PRIMARY = {
    "single_populated_matchable",
    "multiple_populated_matchable",
    "mixed_populated_and_nonprimary",
}
FALLBACK = {"bare_sparse_physical_only", "render_ecad_only", "unclear"}
DEFERRED = {"populated_physical_unmatchable", "no_useful_visible_board"}
DEFINITIONS = {
    "single_populated_matchable": "one visible physical PCB with attached parts and enough detail for geometric CAD matching",
    "multiple_populated_matchable": "multiple distinct visible populated physical PCB instances with at least one matchable",
    "mixed_populated_and_nonprimary": "a matchable populated physical PCB plus a separate bare physical or rendered/ECAD board",
    "populated_physical_unmatchable": "a populated physical PCB is visible but too blurry, tiny, cropped, occluded, or distorted for useful matching",
    "bare_sparse_physical_only": "only a visible physical bare board or sparse backside; the visible side has no attached component bodies",
    "render_ecad_only": "only a render, ECAD/layout view, pinout graphic, screenshot, or board diagram",
    "no_useful_visible_board": "no useful visible PCB or board geometry",
    "unclear": "the image cannot be classified reliably",
}


class PCBRoute(dspy.Signature):
    """Classify a whole image for PCB CAD-to-photo matching.

    Judge visible pixels only. A hidden populated front does not make a visibly bare back
    populated. Loose nearby components do not populate a board. Renders and pinout graphics
    are not physical photos. Tiny or blurry populated boards are distinct from images with
    no board because they are semantically populated but unmatchable. Count spatially
    distinct populated physical boards; front and back boards shown together are multiple.
    """

    image: dspy.Image = dspy.InputField(desc="The whole image to classify")
    label: RouteLabel = dspy.OutputField(desc="Exactly one route-aligned label")
    reason: str = dspy.OutputField(desc="One short sentence based on visible evidence")


def route(label: str) -> str:
    if label in PRIMARY:
        return "PRIMARY"
    if label in FALLBACK:
        return "FALLBACK"
    if label in DEFERRED:
        return "DEFERRED"
    return "UNKNOWN"


def metric(example, prediction, trace=None, pred_name=None, pred_trace=None):
    del trace, pred_name, pred_trace
    gold = example.label
    predicted = getattr(prediction, "label", "")
    gold_route = route(gold)
    predicted_route = route(predicted)
    if predicted == gold:
        score = 1.0
        feedback = "Correct."
    elif predicted_route == gold_route and predicted_route != "UNKNOWN":
        score = 0.78
        feedback = (
            f"The routing tier was right but the subtype was wrong. Gold is {gold}: "
            f"{DEFINITIONS[gold]}. Predicted {predicted}."
        )
    elif gold_route == "PRIMARY":
        score = 0.05 if predicted_route == "DEFERRED" else 0.25
        feedback = (
            f"Missed matchable populated physical evidence. Gold is {gold}: {DEFINITIONS[gold]}. "
            f"Do not confuse a real board with a bare side/render, but do not promote unusably weak boards."
        )
    elif predicted_route == "PRIMARY":
        score = 0.10
        feedback = (
            f"False PRIMARY wastes geometric matching. Gold is {gold}: {DEFINITIONS[gold]}. "
            "Require both physical population and useful visible detail."
        )
    else:
        score = 0.40
        feedback = (
            f"Wrong non-primary route. Gold is {gold}: {DEFINITIONS[gold]}; predicted {predicted}."
        )
    return dspy.Prediction(score=score, feedback=feedback)


def stable(value: str) -> str:
    return hashlib.sha256(f"ecad-gepa-split/v1\0{value}".encode()).hexdigest()


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["final_route_label"], []).append(row)
    train = []
    validation = []
    for label, items in sorted(by_label.items()):
        ordered = sorted(items, key=lambda row: stable(row["file_location_id"]))
        validation_count = max(1, round(len(ordered) / 3))
        validation.extend(ordered[:validation_count])
        train.extend(ordered[validation_count:])
    return train, validation


def examples(rows: list[dict]) -> list[dspy.Example]:
    return [
        dspy.Example(
            image=dspy.Image(row["original_media_path"]),
            label=row["final_route_label"],
            file_location_id=row["file_location_id"],
        ).with_inputs("image")
        for row in rows
    ]


def usage_cost(history: list[dict], input_rate: float, output_rate: float) -> tuple[int, int, float]:
    input_tokens = output_tokens = 0
    for item in history:
        usage = item.get("usage") or {}
        input_tokens += int(usage.get("prompt_tokens") or 0)
        output_tokens += int(usage.get("completion_tokens") or 0)
    cost = input_tokens * input_rate / 1_000_000 + output_tokens * output_rate / 1_000_000
    return input_tokens, output_tokens, cost


def predict_rows(program, rows: list[dict], split_name: str) -> list[dict]:
    output = []
    for row in rows:
        try:
            prediction = program(image=dspy.Image(row["original_media_path"]))
            predicted = prediction.label
            output.append(
                {
                    "file_location_id": row["file_location_id"],
                    "split": split_name,
                    "gold_label": row["final_route_label"],
                    "gold_route": route(row["final_route_label"]),
                    "predicted_label": predicted,
                    "predicted_route": route(predicted),
                    "reason": prediction.reason,
                    "score": float(metric(dspy.Example(label=row["final_route_label"]), prediction).score),
                    "status": "ok",
                    "error": "",
                }
            )
        except Exception as error:
            output.append(
                {
                    "file_location_id": row["file_location_id"],
                    "split": split_name,
                    "gold_label": row["final_route_label"],
                    "gold_route": route(row["final_route_label"]),
                    "predicted_label": "",
                    "predicted_route": "UNKNOWN",
                    "reason": "",
                    "score": 0.0,
                    "status": "error",
                    "error": repr(error)[:1000],
                }
            )
    return output


def summarize(rows: list[dict]) -> dict:
    ok = [row for row in rows if row["status"] == "ok"]
    primary_gold = [row for row in ok if row["gold_route"] == "PRIMARY"]
    primary_predicted = [row for row in ok if row["predicted_route"] == "PRIMARY"]
    tp = sum(row["gold_route"] == "PRIMARY" for row in primary_predicted)
    return {
        "rows": len(rows),
        "completed": len(ok),
        "mean_metric": sum(row["score"] for row in rows) / len(rows),
        "exact_label_accuracy": sum(row["gold_label"] == row["predicted_label"] for row in ok) / len(ok),
        "route_accuracy": sum(row["gold_route"] == row["predicted_route"] for row in ok) / len(ok),
        "primary_precision": tp / len(primary_predicted) if primary_predicted else None,
        "primary_recall": tp / len(primary_gold) if primary_gold else None,
        "primary_to_deferred": sum(
            row["gold_route"] == "PRIMARY" and row["predicted_route"] == "DEFERRED"
            for row in ok
        ),
        "errors": len(rows) - len(ok),
        "prediction_counts": dict(sorted(Counter(row["predicted_label"] for row in ok).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set")
    rows = pq.read_table(args.labels).to_pylist()
    train_rows, validation_rows = split(rows)
    trainset = examples(train_rows)
    valset = examples(validation_rows)
    student_lm = dspy.LM(
        STUDENT,
        api_key=os.environ["GEMINI_API_KEY"],
        temperature=0,
        max_tokens=300,
        cache=True,
    )
    reflection_lm = dspy.LM(
        REFLECTION,
        api_key=os.environ["GEMINI_API_KEY"],
        temperature=1.0,
        max_tokens=6000,
        cache=True,
    )
    dspy.configure(lm=student_lm)
    baseline = dspy.Predict(PCBRoute)
    baseline_validation = predict_rows(baseline, validation_rows, "validation")
    optimizer = dspy.GEPA(
        metric=metric,
        reflection_lm=reflection_lm,
        instruction_proposer=MultiModalInstructionProposer(),
        auto="light",
        num_threads=args.threads,
        track_stats=True,
    )
    optimized = optimizer.compile(baseline, trainset=trainset, valset=valset)
    optimized_validation = predict_rows(optimized, validation_rows, "validation")
    optimized_train = predict_rows(optimized, train_rows, "train")

    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    program_path = temporary / "optimized_program.json"
    optimized.save(program_path)
    if program_path.stat().st_size > 1_000_000 or "data:image" in program_path.read_text():
        raise RuntimeError("optimized program unexpectedly embeds image data")
    predictions = [
        {**row, "program": "baseline"} for row in baseline_validation
    ] + [
        {**row, "program": "optimized"}
        for row in optimized_validation + optimized_train
    ]
    predictions_path = temporary / "predictions.parquet"
    pq.write_table(pa.Table.from_pylist(predictions), predictions_path, compression="zstd")
    student_input, student_output, student_cost = usage_cost(student_lm.history, 0.25, 1.50)
    reflection_input, reflection_output, reflection_cost = usage_cost(
        reflection_lm.history, 1.50, 9.00
    )
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_complete",
        "student_model": STUDENT,
        "reflection_model": REFLECTION,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_label_counts": dict(sorted(Counter(row["final_route_label"] for row in train_rows).items())),
        "validation_label_counts": dict(
            sorted(Counter(row["final_route_label"] for row in validation_rows).items())
        ),
        "baseline_validation": summarize(baseline_validation),
        "optimized_validation": summarize(optimized_validation),
        "optimized_train": summarize(optimized_train),
        "usage": {
            "student_input_tokens": student_input,
            "student_output_tokens": student_output,
            "student_standard_cost_usd": student_cost,
            "reflection_input_tokens": reflection_input,
            "reflection_output_tokens": reflection_output,
            "reflection_standard_cost_usd": reflection_cost,
            "total_standard_cost_usd": student_cost + reflection_cost,
        },
        "warning": "Development split only; promotion requires the fresh diverse holdout.",
    }
    summary_path = temporary / "evaluation.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-gemini31-gepa-artifacts/v1",
        "inputs": {"labels_sha256": sha256(args.labels)},
        "outputs": {
            "optimized_program.json": {"sha256": sha256(program_path)},
            "predictions.parquet": {"sha256": sha256(predictions_path), "rows": len(predictions)},
            "evaluation.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (temporary / "success.json").write_text(
        json.dumps(
            {"status": "experimental_complete", "artifact_manifest_sha256": sha256(artifact_path)},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
