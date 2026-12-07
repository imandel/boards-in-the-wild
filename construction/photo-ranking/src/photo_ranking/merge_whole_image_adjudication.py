"""Merge route-aligned adjudication decisions into the 120-image development labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "ecad-whole-image-route-adjudication-merge/v1"
OLD_TO_NEW = {
    "single_populated_physical_visible": "single_populated_matchable",
    "multiple_populated_physical_visible": "multiple_populated_matchable",
    "mixed_populated_and_nonprimary": "mixed_populated_and_nonprimary",
    "bare_sparse_physical_only": "bare_sparse_physical_only",
    "render_ecad_only": "render_ecad_only",
    "no_useful_visible_board": "no_useful_visible_board",
    "unclear": "unclear",
}
PRIMARY = {
    "single_populated_matchable",
    "multiple_populated_matchable",
    "mixed_populated_and_nonprimary",
}
FALLBACK = {"bare_sparse_physical_only", "render_ecad_only", "unclear"}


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


def route(label: str) -> str:
    if label in PRIMARY:
        return "PRIMARY"
    if label in FALLBACK:
        return "FALLBACK"
    if label in {"populated_physical_unmatchable", "no_useful_visible_board"}:
        return "DEFERRED"
    raise ValueError(label)


def facts(label: str) -> tuple[str, str, str, str]:
    populated = "yes" if label in PRIMARY | {"populated_physical_unmatchable"} else "no"
    count = (
        "multiple"
        if label == "multiple_populated_matchable"
        else "one"
        if label == "single_populated_matchable"
        else "uncertain"
        if label in {"mixed_populated_and_nonprimary", "populated_physical_unmatchable"}
        else "zero"
    )
    bare = "yes" if label in {"bare_sparse_physical_only", "mixed_populated_and_nonprimary"} else "no"
    render = "yes" if label in {"render_ecad_only", "mixed_populated_and_nonprimary"} else "no"
    return populated, count, bare, render


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-labels", type=Path, required=True)
    parser.add_argument("--adjudication-decisions", type=Path, required=True)
    parser.add_argument("--adjudication-rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    base = pq.read_table(args.base_labels).to_pylist()
    decisions = latest(pq.read_table(args.adjudication_decisions).to_pylist())
    adjudication_rows = {
        row["subject_id"]: row for row in pq.read_table(args.adjudication_rows).to_pylist()
    }
    if set(decisions) != set(adjudication_rows):
        raise RuntimeError("adjudication decisions do not exactly cover adjudication rows")
    output = []
    for row in base:
        decision = decisions.get(row["subject_id"])
        if decision:
            final_label = decision["label"]
            basis = "route_adjudication_v1"
            adjudication_comment = (decision.get("comment") or "").strip()
            adjudication_decision_id = decision["decision_id"]
        else:
            final_label = OLD_TO_NEW[row["interpreted_human_label"]]
            basis = "whole_image_semantic_review_v2_not_selected_for_adjudication"
            adjudication_comment = ""
            adjudication_decision_id = ""
        populated, count, bare, render = facts(final_label)
        output.append(
            {
                **row,
                "final_route_label": final_label,
                "final_semantic_route": route(final_label),
                "visible_populated_physical_board": populated,
                "visible_populated_board_count": count,
                "visible_bare_sparse_physical_board": bare,
                "visible_render_ecad_board": render,
                "matchability": (
                    "matchable"
                    if final_label in PRIMARY
                    else "unmatchable"
                    if final_label in {"populated_physical_unmatchable", "no_useful_visible_board"}
                    else "registration_only"
                ),
                "final_label_basis": basis,
                "adjudication_comment": adjudication_comment,
                "adjudication_decision_id": adjudication_decision_id,
            }
        )
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_complete",
        "rows": len(output),
        "adjudicated_rows": len(decisions),
        "final_label_counts": dict(sorted(Counter(row["final_route_label"] for row in output).items())),
        "final_route_counts": dict(sorted(Counter(row["final_semantic_route"] for row in output).items())),
        "matchability_counts": dict(sorted(Counter(row["matchability"] for row in output).items())),
        "limitations": [
            "This is a targeted development set, not a corpus prevalence sample.",
            "Populated-unmatchable labels do not retain reliable single-versus-multiple cardinality.",
        ],
    }
    args.out.mkdir(parents=True)
    labels_path = args.out / "whole_image_route_labels.parquet"
    pq.write_table(pa.Table.from_pylist(output), labels_path, compression="zstd")
    summary_path = args.out / "evaluation.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-whole-image-route-adjudication-merge-artifacts/v1",
        "inputs": {
            "base_labels_sha256": sha256(args.base_labels),
            "adjudication_decisions_sha256": sha256(args.adjudication_decisions),
            "adjudication_rows_sha256": sha256(args.adjudication_rows),
        },
        "outputs": {
            "whole_image_route_labels.parquet": {"sha256": sha256(labels_path), "rows": len(output)},
            "evaluation.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = args.out / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    temporary = args.out / "success.json.partial"
    temporary.write_text(
        json.dumps(
            {"status": "experimental_complete", "artifact_manifest_sha256": sha256(artifact_path)},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, args.out / "success.json")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
