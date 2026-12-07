"""Evaluate completed SAM mixed-board proposal review decisions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "ecad-sam3-mixed-instance-evaluation/v1"
POPULATED = {
    "single_populated_physical",
    "multiple_populated_physical",
    "mixed_populated_and_bare_physical",
}
PHYSICAL = POPULATED | {"bare_or_sparse_physical"}
VALID_BOARD = PHYSICAL | {"render_or_diagram"}
UNDERSEGMENTED = {"multiple_populated_physical", "mixed_populated_and_bare_physical"}


def read(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest_decisions(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        current = latest.get(row["subject_id"])
        if current is None or row["revision"] > current["revision"]:
            latest[row["subject_id"]] = row
    return latest


def label_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row["sam_score"]) for row in rows]
    return {
        "count": len(rows),
        "mean_sam_score": sum(scores) / len(scores) if scores else None,
        "median_sam_score": statistics.median(scores) if scores else None,
    }


def vlm_route_metrics(images: list[dict[str, Any]], field: str) -> dict[str, Any]:
    tp = fp = fn = tn = errors = 0
    for image in images:
        prediction = json.loads(image[field] or "{}")
        if prediction.get("status") != "ok":
            errors += 1
            continue
        predicted = prediction.get("routing_tier") == "PRIMARY"
        actual = bool(image["has_populated_proposal"])
        if predicted and actual:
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
        "errors": errors,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "accuracy": (tp + tn) / (tp + fp + fn + tn) if tp + fp + fn + tn else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--seed-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    proposals = read(args.proposals)
    proposal_by_id = {row["subject_id"]: row for row in proposals}
    decisions = latest_decisions(read(args.decisions))
    if set(decisions) != set(proposal_by_id):
        raise RuntimeError(
            f"decision/proposal mismatch: decisions={len(decisions)}, proposals={len(proposal_by_id)}"
        )
    joined = []
    for subject_id in sorted(proposal_by_id):
        proposal = proposal_by_id[subject_id]
        decision = decisions[subject_id]
        joined.append(
            {
                **proposal,
                "label": decision["label"],
                "comment": decision["comment"] or "",
                "decision_id": decision["decision_id"],
                "decision_revision": decision["revision"],
                "decision_created_at": decision["created_at"],
            }
        )
    seed = {row["example_id"]: row for row in read(args.seed_evidence)}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in joined:
        grouped[row["example_id"]].append(row)
    image_rows = []
    for example_id in sorted(grouped):
        rows = sorted(grouped[example_id], key=lambda row: (-row["sam_score"], row["proposal_index"]))
        labels = [row["label"] for row in rows]
        evidence = seed[example_id]
        image_rows.append(
            {
                "example_id": example_id,
                "seed_reason": evidence["seed_reason"],
                "human_decision": evidence["human_decision"],
                "proposal_count": len(rows),
                "review_labels": labels,
                "top_proposal_label": labels[0],
                "has_populated_proposal": any(label in POPULATED for label in labels),
                "has_physical_board_proposal": any(label in PHYSICAL for label in labels),
                "has_valid_board_proposal": any(label in VALID_BOARD for label in labels),
                "has_undersegmented_proposal": any(label in UNDERSEGMENTED for label in labels),
                "has_bare_proposal": "bare_or_sparse_physical" in labels
                or "mixed_populated_and_bare_physical" in labels,
                "has_render_proposal": "render_or_diagram" in labels,
                "all_proposals_bad": all(label == "not_a_board_or_bad_crop" for label in labels),
                "cheap_vlm_json": evidence["cheap_vlm_json"],
                "premium_vlm_json": evidence["premium_vlm_json"],
            }
        )

    by_seed = {}
    for reason in sorted({row["seed_reason"] for row in image_rows}):
        subset = [row for row in image_rows if row["seed_reason"] == reason]
        by_seed[reason] = {
            "images": len(subset),
            "with_populated_proposal": sum(row["has_populated_proposal"] for row in subset),
            "top_proposal_populated": sum(row["top_proposal_label"] in POPULATED for row in subset),
            "with_valid_board_proposal": sum(row["has_valid_board_proposal"] for row in subset),
            "with_undersegmented_proposal": sum(row["has_undersegmented_proposal"] for row in subset),
            "all_proposals_bad": sum(row["all_proposals_bad"] for row in subset),
        }

    rank_metrics = {}
    population_denominator = sum(row["has_populated_proposal"] for row in image_rows)
    for k in (1, 2, 3):
        hits = 0
        for example_id, rows in grouped.items():
            ranked = sorted(rows, key=lambda row: (-row["sam_score"], row["proposal_index"]))
            hits += any(row["label"] in POPULATED for row in ranked[:k])
        rank_metrics[f"populated_recall_at_{k}"] = (
            hits / population_denominator if population_denominator else None
        )
        rank_metrics[f"populated_images_hit_at_{k}"] = hits

    score_thresholds = {}
    for threshold in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
        selected = [row for row in joined if row["sam_score"] >= threshold]
        positives = sum(row["label"] in POPULATED for row in selected)
        total_positives = sum(row["label"] in POPULATED for row in joined)
        score_thresholds[str(threshold)] = {
            "selected": len(selected),
            "populated": positives,
            "precision": positives / len(selected) if selected else None,
            "proposal_recall": positives / total_positives if total_positives else None,
        }

    labels = Counter(row["label"] for row in joined)
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_review_complete",
        "review_subjects": len(joined),
        "seed_images": len(image_rows),
        "label_counts": dict(sorted(labels.items())),
        "label_score_stats": {
            label: label_stats([row for row in joined if row["label"] == label])
            for label in sorted(labels)
        },
        "proposal_rank_counts": {
            str(rank): dict(
                sorted(Counter(row["label"] for row in joined if row["proposal_index"] == rank).items())
            )
            for rank in sorted({row["proposal_index"] for row in joined})
        },
        "image_metrics": {
            "with_populated_proposal": sum(row["has_populated_proposal"] for row in image_rows),
            "top_proposal_populated": sum(row["top_proposal_label"] in POPULATED for row in image_rows),
            "with_valid_board_proposal": sum(row["has_valid_board_proposal"] for row in image_rows),
            "with_undersegmented_proposal": sum(row["has_undersegmented_proposal"] for row in image_rows),
            "all_proposals_bad": sum(row["all_proposals_bad"] for row in image_rows),
        },
        "by_seed_reason": by_seed,
        "rank_metrics": rank_metrics,
        "sam_score_thresholds": score_thresholds,
        "whole_image_vlm_primary_vs_reviewed_populated": {
            "gemini_3_1_flash_lite": vlm_route_metrics(image_rows, "cheap_vlm_json"),
            "gemini_3_5_flash": vlm_route_metrics(image_rows, "premium_vlm_json"),
        },
        "limitations": [
            "The 50-image set is enriched for VLM multiple-board predictions and is not prevalence-representative.",
            "Separate SAM proposals may duplicate one physical board; the review did not assign cross-proposal instance identity.",
            "Existing Gemini predictions are whole-image routes, not predictions on the reviewed SAM proposal crops.",
        ],
    }
    args.out.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(joined), args.out / "proposal_decisions_joined.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(image_rows), args.out / "image_evaluation_rows.parquet", compression="zstd")
    (args.out / "evaluation.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "sam3-mixed-instance-evaluation-artifacts/v1",
        "status": "experimental_review_complete",
        "inputs": {
            "decisions_sha256": sha256(args.decisions),
            "proposals_sha256": sha256(args.proposals),
            "seed_evidence_sha256": sha256(args.seed_evidence),
        },
    }
    (args.out / "artifact_manifest.json").write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    temporary = args.out / "success.json.partial"
    temporary.write_text(
        json.dumps(
            {
                "status": "experimental_review_complete",
                "review_subjects": len(joined),
                "seed_images": len(image_rows),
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
