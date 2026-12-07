"""Build a focused route/quality adjudication review from prompt disagreements."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "ecad-whole-image-route-adjudication-build/v1"
RARE = {
    "bare_sparse_physical_only",
    "mixed_populated_and_nonprimary",
    "multiple_populated_physical_visible",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--review-rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    labels = {
        row["file_location_id"]: row for row in pq.read_table(args.labels).to_pylist()
    }
    predictions = {
        row["file_location_id"]: row
        for row in pq.read_table(args.predictions).to_pylist()
        if row["variant"] == "visible_substrate_v2"
    }
    review = {
        row["file_location_id"]: row
        for row in pq.read_table(args.review_rows).to_pylist()
    }
    if set(labels) != set(predictions) or set(labels) != set(review):
        raise RuntimeError("label/prediction/review locations differ")
    selected = []
    reasons = Counter()
    for location_id in sorted(labels):
        label = labels[location_id]
        prediction = predictions[location_id]
        selection_reasons = []
        if prediction["predicted_label"] != label["interpreted_human_label"]:
            selection_reasons.append("model_disagreement")
        if label["registration_quality_observation"] != "unassessed":
            selection_reasons.append("quality_comment")
        if label["interpreted_human_label"] in RARE:
            selection_reasons.append("rare_label")
        if not selection_reasons:
            continue
        reasons.update(selection_reasons)
        selected.append(
            {
                **label,
                "selection_reasons": selection_reasons,
                "model_predicted_label": prediction["predicted_label"],
                "model_predicted_route": prediction["predicted_route"],
                "model_response_json": prediction["response_json"],
                "original_media_path": review[location_id]["original_media_path"],
                "sam_media_path": review[location_id]["sam_media_path"],
            }
        )
    items = []
    output_rows = []
    for row in selected:
        items.append(
            {
                "id": row["subject_id"],
                "media": {
                    "original": row["original_media_path"],
                    "sam_proposals": row["sam_media_path"],
                },
                "metadata": {
                    "QUESTION": "Choose the route-aligned whole-image label. Visible population and matcher usability are both relevant.",
                    "prior_comment": row["comment"] or "",
                    "guidance": "A hidden populated front does not make a visibly bare back populated. Use w when a physical populated board exists but is too tiny, blurry, cropped, or occluded to match.",
                },
            }
        )
        output_rows.append(row)
    quick = {
        "schema_version": "review-quick/v1",
        "task_id": "whole_image_route_adjudication_v1",
        "title": "Whole-image semantic route and matcher usability adjudication",
        "layout_mode": "side_by_side",
        "labels": [
            {"value": "single_populated_matchable", "title": "One matchable populated physical PCB", "hotkey": "p"},
            {"value": "multiple_populated_matchable", "title": "Multiple matchable populated physical PCBs", "hotkey": "m"},
            {"value": "mixed_populated_and_nonprimary", "title": "Matchable populated plus bare/render board(s)", "hotkey": "i"},
            {"value": "populated_physical_unmatchable", "title": "Populated physical PCB visible but unusably weak", "hotkey": "w"},
            {"value": "bare_sparse_physical_only", "title": "Only bare/sparse physical PCB surface", "hotkey": "b"},
            {"value": "render_ecad_only", "title": "Only render, ECAD, pinout, or diagram", "hotkey": "r"},
            {"value": "no_useful_visible_board", "title": "No useful visible PCB/board geometry", "hotkey": "n"},
            {"value": "unclear", "title": "Unclear", "hotkey": "x"},
        ],
        "items": items,
    }
    args.out.mkdir(parents=True)
    rows_path = args.out / "adjudication_rows.parquet"
    pq.write_table(pa.Table.from_pylist(output_rows), rows_path, compression="zstd")
    manifest_path = args.out / "review_manifest.json"
    manifest_path.write_text(json.dumps(quick, indent=2, sort_keys=True) + "\n")
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_review_ready",
        "review_subjects": len(selected),
        "selection_reason_counts": dict(sorted(reasons.items())),
        "source_images_read": False,
        "source_roots_enumerated": False,
        "media_reused_from_checksummed_review_v2": True,
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-whole-image-route-adjudication-artifacts/v1",
        "inputs": {
            "labels_sha256": sha256(args.labels),
            "predictions_sha256": sha256(args.predictions),
            "review_rows_sha256": sha256(args.review_rows),
        },
        "outputs": {
            "adjudication_rows.parquet": {"sha256": sha256(rows_path), "rows": len(selected)},
            "review_manifest.json": {"sha256": sha256(manifest_path)},
            "summary.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = args.out / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    temporary = args.out / "success.json.partial"
    temporary.write_text(
        json.dumps(
            {
                "status": "experimental_review_ready",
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


if __name__ == "__main__":
    main()
