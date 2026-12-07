"""Compact completed whole-image holdout decisions into immutable labels."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from photo_ranking.gemini_batch_smoke import sha256

VERSION = "ecad-whole-image-route-holdout-labels/v1"
PRIMARY = {
    "single_populated_matchable",
    "multiple_populated_matchable",
    "mixed_populated_and_nonprimary",
}
FALLBACK = {"bare_sparse_physical_only", "render_ecad_only", "unclear"}
DEFERRED = {"populated_physical_unmatchable", "no_useful_visible_board"}


def route(label: str) -> str:
    if label in PRIMARY:
        return "PRIMARY"
    if label in FALLBACK:
        return "FALLBACK"
    if label in DEFERRED:
        return "DEFERRED"
    raise ValueError(f"unknown label: {label}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-rows", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    review = {row["subject_id"]: row for row in pq.read_table(args.review_rows).to_pylist()}
    revisions: dict[str, list[dict]] = {}
    for decision in pq.read_table(args.decisions).to_pylist():
        revisions.setdefault(decision["subject_id"], []).append(decision)
    if set(review) != set(revisions):
        raise RuntimeError("review and decision subjects differ")
    labels = []
    for subject, row in sorted(review.items()):
        decisions = revisions[subject]
        latest_revision = max(item["revision"] for item in decisions)
        latest = [item for item in decisions if item["revision"] == latest_revision]
        if len(latest) != 1 or latest[0]["conflict_status"] != "none":
            raise RuntimeError(f"unresolved latest decision for {subject}")
        decision = latest[0]
        label = decision["label"]
        labels.append(
            {
                **row,
                "interpreted_human_label": label,
                "semantic_route": route(label),
                "reviewer_id": decision["reviewer_id"],
                "decision_id": decision["decision_id"],
                "decision_revision": decision["revision"],
                "decision_created_at": decision["created_at"],
                "decision_comment": decision["comment"] or "",
            }
        )
    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    labels_path = temporary / "whole_image_route_holdout_labels.parquet"
    pq.write_table(pa.Table.from_pylist(labels), labels_path, compression="zstd")
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_complete",
        "rows": len(labels),
        "label_counts": dict(sorted(Counter(row["interpreted_human_label"] for row in labels).items())),
        "route_counts": dict(sorted(Counter(row["semantic_route"] for row in labels).items())),
        "warning": "Independent holdout labels; do not use for prompt optimization.",
    }
    summary_path = temporary / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-whole-image-route-holdout-label-artifacts/v1",
        "inputs": {
            "review_rows_sha256": sha256(args.review_rows),
            "decisions_sha256": sha256(args.decisions),
        },
        "outputs": {
            "whole_image_route_holdout_labels.parquet": {"sha256": sha256(labels_path), "rows": len(labels)},
            "summary.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (temporary / "success.json").write_text(
        json.dumps({"status": "experimental_complete", "artifact_manifest_sha256": sha256(artifact_path)}, indent=2, sort_keys=True) + "\n"
    )
    os.replace(temporary, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
