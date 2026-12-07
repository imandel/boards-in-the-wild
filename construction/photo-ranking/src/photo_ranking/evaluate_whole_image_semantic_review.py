"""Compact and interpret completed whole-image PCB semantic review decisions."""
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

VERSION = "ecad-whole-image-semantic-review-evaluation/v1"
PRIMARY_LABELS = {
    "single_populated_physical_visible",
    "multiple_populated_physical_visible",
    "mixed_populated_and_nonprimary",
}
FALLBACK_LABELS = {"bare_sparse_physical_only", "render_ecad_only", "unclear"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        current = result.get(row["subject_id"])
        if current is None or row["revision"] > current["revision"]:
            result[row["subject_id"]] = row
    return result


def interpret_label(label: str, comment: str) -> tuple[str, str]:
    normalized = comment.lower().strip()
    if "back side" in normalized and "bare" in normalized:
        return "bare_sparse_physical_only", "explicit_comment_visible_backside_is_bare"
    return label, "raw_label"


def route(label: str) -> str:
    if label in PRIMARY_LABELS:
        return "PRIMARY"
    if label in FALLBACK_LABELS:
        return "FALLBACK"
    if label == "no_useful_visible_board":
        return "DEFERRED"
    raise ValueError(f"unknown semantic label: {label}")


def quality(comment: str) -> str:
    normalized = comment.lower().strip()
    if "too blurry" in normalized or "not usable" in normalized:
        return "unusable"
    if "blurry" in normalized:
        return "blurry_or_weak"
    return "unassessed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--review-rows", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    decisions = latest(pq.read_table(args.decisions).to_pylist())
    review_rows = {
        row["subject_id"]: row for row in pq.read_table(args.review_rows).to_pylist()
    }
    manifest = {
        row["file_location_id"]: row
        for row in pq.read_table(args.input_manifest).to_pylist()
    }
    if set(decisions) != set(review_rows):
        raise RuntimeError(
            f"decision/review mismatch: decisions={len(decisions)}, review={len(review_rows)}"
        )
    rows = []
    for subject_id in sorted(review_rows):
        decision = decisions[subject_id]
        review = review_rows[subject_id]
        source = manifest[review["file_location_id"]]
        comment = (decision.get("comment") or "").strip()
        interpreted, basis = interpret_label(decision["label"], comment)
        rows.append(
            {
                "subject_id": subject_id,
                "example_id": review["example_id"],
                "file_location_id": review["file_location_id"],
                "source_dataset": source["source_dataset"],
                "source_format": source["source_format"],
                "legacy_design_ids": source["legacy_design_ids"],
                "selection_bucket": review["selection_bucket"],
                "sam_max_score": review["sam_max_score"],
                "sam_instance_count": review["sam_instance_count"],
                "raw_human_label": decision["label"],
                "interpreted_human_label": interpreted,
                "interpretation_basis": basis,
                "semantic_route": route(interpreted),
                "registration_quality_observation": quality(comment),
                "comment": comment,
                "decision_id": decision["decision_id"],
                "decision_revision": decision["revision"],
                "decision_created_at": decision["created_at"],
                "original_media_path": review["original_media_path"],
                "sam_media_path": review["sam_media_path"],
            }
        )
    by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        by_bucket[row["selection_bucket"]][row["interpreted_human_label"]] += 1
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_review_complete",
        "rows": len(rows),
        "raw_label_counts": dict(sorted(Counter(row["raw_human_label"] for row in rows).items())),
        "interpreted_label_counts": dict(
            sorted(Counter(row["interpreted_human_label"] for row in rows).items())
        ),
        "semantic_route_counts": dict(sorted(Counter(row["semantic_route"] for row in rows).items())),
        "registration_quality_observation_counts": dict(
            sorted(Counter(row["registration_quality_observation"] for row in rows).items())
        ),
        "interpretation_basis_counts": dict(
            sorted(Counter(row["interpretation_basis"] for row in rows).items())
        ),
        "labels_by_selection_bucket": {
            bucket: dict(sorted(counts.items())) for bucket, counts in sorted(by_bucket.items())
        },
        "limitations": [
            "Registration quality was optional free-text feedback and is unassessed for most rows.",
            "Selection deliberately over-samples legacy/SAM disagreement strata and is not prevalence-representative.",
        ],
    }
    args.out.mkdir(parents=True)
    output_path = args.out / "whole_image_semantic_labels.parquet"
    pq.write_table(pa.Table.from_pylist(rows), output_path, compression="zstd")
    summary_path = args.out / "evaluation.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-whole-image-semantic-evaluation-artifacts/v1",
        "inputs": {
            "decisions_sha256": sha256(args.decisions),
            "review_rows_sha256": sha256(args.review_rows),
            "input_manifest_sha256": sha256(args.input_manifest),
        },
        "outputs": {
            "whole_image_semantic_labels.parquet": {"sha256": sha256(output_path), "rows": len(rows)},
            "evaluation.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = args.out / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    temporary = args.out / "success.json.partial"
    temporary.write_text(
        json.dumps(
            {
                "status": "experimental_review_complete",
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
