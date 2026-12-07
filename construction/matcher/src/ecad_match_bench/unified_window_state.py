"""Derive cumulative matcher window state and the next immutable execution wave."""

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


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(
    *,
    pairs_path: Path,
    subjects_path: Path,
    selections_path: Path,
    current_batch: int,
    max_batches: int,
    output_dir: Path,
) -> dict[str, Any]:
    if current_batch < 1 or max_batches < current_batch:
        raise ValueError("require 1 <= current_batch <= max_batches")
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    pairs = pq.read_table(pairs_path).to_pylist()
    subjects = pq.read_table(subjects_path).to_pylist()
    selections = {
        str(row["board_side_group_id"]): row
        for row in pq.read_table(selections_path).to_pylist()
    }
    by_subject: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        if row["predicted_route"] != "DEFERRED":
            by_subject[str(row["board_side_group_id"])].append(row)

    states = []
    unresolved = set()
    for subject in sorted(subjects, key=lambda row: row["normalized_subject_id"]):
        subject_id = str(subject["normalized_subject_id"])
        candidates = by_subject.get(subject_id, [])
        selected = selections.get(subject_id)
        accepted_primary = bool(
            selected
            and selected["selection_status"] == "accepted"
            and selected["predicted_route"] == "PRIMARY"
        )
        later = [row for row in candidates if row["matcher_batch_index"] > current_batch]
        later_within_cap = [
            row for row in later if row["matcher_batch_index"] <= max_batches
        ]
        if subject["render_status"] != "succeeded":
            window_status = "render_unavailable"
        elif not candidates:
            window_status = "no_candidates"
        elif accepted_primary:
            window_status = "primary_accepted"
        elif not later:
            window_status = "queue_exhausted"
        elif current_batch >= max_batches:
            window_status = "exhausted_at_batch_cap"
        elif not later_within_cap:
            window_status = "exhausted_at_batch_cap"
        else:
            window_status = "unresolved"
            unresolved.add(subject_id)
        states.append(
            {
                "normalized_subject_id": subject_id,
                "normalized_object_id": str(subject["normalized_object_id"]),
                "side": str(subject["side"]),
                "render_status": str(subject["render_status"]),
                "selection_status": str(selected["selection_status"]) if selected else "not_attempted",
                "selected_pair_id": str(selected["pair_id"]) if selected else "",
                "selected_route": str(selected["predicted_route"]) if selected else "",
                "window_status": window_status,
                "current_batch": current_batch,
                "max_batches": max_batches,
                "executed_candidate_count": sum(
                    row["matcher_batch_index"] <= current_batch for row in candidates
                ),
                "remaining_candidate_count": len(later),
                "remaining_within_cap_count": len(later_within_cap),
            }
        )

    next_batch = current_batch + 1
    next_pairs = [
        row
        for row in pairs
        if row["board_side_group_id"] in unresolved
        and row["predicted_route"] != "DEFERRED"
        and row["matcher_batch_index"] == next_batch
    ]
    next_pairs.sort(key=lambda row: row["pair_id"])
    unresolved_fingerprint = hashlib.sha256(
        ("\n".join(sorted(unresolved)) + "\n").encode()
    ).hexdigest()
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    states_path = stage / "subject_window_status.parquet"
    next_path = stage / "next_pairs.parquet"
    pq.write_table(pa.Table.from_pylist(states), states_path, compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(next_pairs, schema=pq.read_schema(pairs_path)),
        next_path,
        compression="zstd",
    )
    summary = {
        "schema_version": "unified-matcher-window-state/v1",
        "current_batch": current_batch,
        "next_batch": next_batch,
        "max_batches": max_batches,
        "subjects": len(states),
        "status_counts": dict(sorted(Counter(row["window_status"] for row in states).items())),
        "unresolved_subjects": len(unresolved),
        "unresolved_subject_fingerprint": unresolved_fingerprint,
        "next_pairs": len(next_pairs),
        "route_policy": "PRIMARY and FALLBACK execute; DEFERRED review-only",
        "pairs_sha256": sha256_file(pairs_path),
        "subjects_sha256": sha256_file(subjects_path),
        "selections_sha256": sha256_file(selections_path),
    }
    summary_path = stage / "summary.json"
    _write_json(summary_path, summary)
    success = {
        "schema_version": "unified-matcher-window-state-success/v1",
        "subject_window_status_sha256": sha256_file(states_path),
        "next_pairs_sha256": sha256_file(next_path),
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--current-batch", type=int, required=True)
    parser.add_argument("--max-batches", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                pairs_path=args.pairs,
                subjects_path=args.subjects,
                selections_path=args.selections,
                current_batch=args.current_batch,
                max_batches=args.max_batches,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
