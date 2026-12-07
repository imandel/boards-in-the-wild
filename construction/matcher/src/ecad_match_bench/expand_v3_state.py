"""Compare cumulative selection after completion with the frozen run; surface v2 conflicts.

Frozen semantics are unchanged: production ``joint_side_selection`` picks one relation per
board side from every executed PRIMARY/FALLBACK candidate. After completion a side can
therefore (a) keep its frozen selection, (b) select a different, more direct candidate,
(c) lose its selection to opposite-side suppression, or (d) gain a first accepted
selection. For sides that hold a ``paper-accepted-mappings/v2`` member, (b) and (c) are
never applied silently: the v2 member is retained and the event is written to
``v2_conflicts.parquet`` for human review.

Window status after completion (ADR 0018 vocabulary plus one explicit completion state):

* ``primary_accepted`` — selection is an accepted PRIMARY relation;
* ``queue_exhausted`` — every frozen-route candidate executed, no accepted PRIMARY;
* ``reopened_after_suppression`` — frozen ``primary_accepted`` side whose PRIMARY
  selection was removed by cross-side suppression (its remaining queue was executed in
  the same completion);
* ``not_in_scope`` — side not touched by this completion (frozen state carries over).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_inputs import sha256_file

VERSION = "match-expand-v3-state/v1"
SEL_COLUMNS = [
    "board_side_group_id",
    "board_group_id",
    "pair_id",
    "predicted_route",
    "predicted_label",
    "selection_status",
    "joint_selection_reason",
    "loma_roma_corner_delta",
    "photo_file_location_id",
    "matcher_batch_index",
    "cross_side_suppressed",
]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build(
    *,
    census_dir: Path,
    frozen_selections_path: Path,
    new_joint_dir: Path,
    v2_accepted_path: Path,
    executed_pairs_paths: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
        for name, digest in success["outputs"].items():
            if sha256_file(output_dir / name) != digest:
                raise ValueError(f"checksum mismatch: {name}")
        return success
    frozen = {
        str(row["board_side_group_id"]): row
        for row in pq.read_table(frozen_selections_path, columns=SEL_COLUMNS).to_pylist()
    }
    new = {
        str(row["board_side_group_id"]): row
        for row in pq.read_table(new_joint_dir / "selections.parquet", columns=SEL_COLUMNS).to_pylist()
    }
    rankings = pq.read_table(
        new_joint_dir / "rankings.parquet",
        columns=[
            "pair_id",
            "board_side_group_id",
            "predicted_route",
            "consensus_accepted",
            "geometry_gate",
            "cross_side_suppressed",
            "cross_side_suppressed_by_pair_id",
            "cross_side_mask_intersection_over_min",
            "loma_roma_corner_delta",
            "photo_file_location_id",
        ],
    ).to_pylist()
    ranking_by_pair = {str(row["pair_id"]): row for row in rankings}
    v2 = {
        str(row["normalized_subject_id"]): row
        for row in pq.read_table(
            v2_accepted_path,
            columns=["normalized_subject_id", "pair_id", "relation_id", "photo_file_location_id", "acceptance_cohort"],
        ).to_pylist()
    }
    census = {
        str(row["normalized_subject_id"]): row
        for row in pq.read_table(
            census_dir / "pair_census.parquet",
            columns=["normalized_subject_id", "window_status", "side_class", "executable_frozen_route", "attempted", "pair_id"],
        ).to_pylist()
    }
    remaining_by_side: Counter[str] = Counter()
    for row in pq.read_table(
        census_dir / "pair_census.parquet",
        columns=["normalized_subject_id", "executable_frozen_route", "attempted"],
    ).to_pylist():
        if row["executable_frozen_route"] and not row["attempted"]:
            remaining_by_side[str(row["normalized_subject_id"])] += 1
    executed_by_side: Counter[str] = Counter()
    for path in executed_pairs_paths:
        for row in pq.read_table(path, columns=["board_side_group_id", "predicted_route"]).to_pylist():
            if row["predicted_route"] != "DEFERRED":
                executed_by_side[str(row["board_side_group_id"])] += 1

    outcomes = []
    conflicts = []
    for side_id, selection in sorted(new.items()):
        before = frozen.get(side_id)
        member = v2.get(side_id)
        accepted_primary = (
            selection["selection_status"] == "accepted" and selection["predicted_route"] == "PRIMARY"
        )
        frozen_state = census[side_id]["window_status"] if side_id in census else "no_candidates"
        completed = executed_by_side[side_id] >= remaining_by_side[side_id] and remaining_by_side[side_id] > 0
        touched = executed_by_side[side_id] > 0
        suppressed_frozen = False
        if before is not None and before["selection_status"] == "accepted":
            prior = ranking_by_pair.get(str(before["pair_id"]))
            suppressed_frozen = bool(prior and prior["cross_side_suppressed"])
        if not touched and not (before and before["pair_id"] != selection["pair_id"]):
            window = "not_in_scope"
        elif accepted_primary:
            window = "primary_accepted"
        elif frozen_state == "primary_accepted" and suppressed_frozen:
            window = "reopened_after_suppression"
        elif completed or remaining_by_side[side_id] == 0:
            window = "queue_exhausted"
        else:
            window = "partially_executed"
        changed = before is None or str(before["pair_id"]) != str(selection["pair_id"])
        if member is None:
            v2_status = "not_v2_side"
        elif str(member["pair_id"]) == str(selection["pair_id"]):
            v2_status = "v2_member_still_selected"
        else:
            prior = ranking_by_pair.get(str(member["pair_id"]))
            if prior and prior["cross_side_suppressed"]:
                v2_status = "v2_member_suppressed_cross_side"
            else:
                v2_status = "v2_member_not_selected_after_completion"
            conflicts.append(
                {
                    "conflict_type": v2_status,
                    "normalized_subject_id": side_id,
                    "v2_pair_id": str(member["pair_id"]),
                    "v2_relation_id": str(member["relation_id"]),
                    "v2_photo_file_location_id": str(member["photo_file_location_id"]),
                    "v2_acceptance_cohort": str(member["acceptance_cohort"]),
                    "new_selected_pair_id": str(selection["pair_id"]),
                    "new_selected_status": str(selection["selection_status"]),
                    "new_selected_route": str(selection["predicted_route"]),
                    "new_selected_photo_file_location_id": str(selection["photo_file_location_id"]),
                    "suppressed_by_pair_id": str(prior["cross_side_suppressed_by_pair_id"]) if prior else "",
                    "suppression_intersection_over_min": prior["cross_side_mask_intersection_over_min"] if prior else None,
                    "resolution": "v2_member_retained_pending_human_review",
                }
            )
        outcomes.append(
            {
                "normalized_subject_id": side_id,
                "board_group_id": str(selection["board_group_id"]),
                "frozen_window_status": frozen_state,
                "completion_window_status": window,
                "frozen_selected_pair_id": str(before["pair_id"]) if before else "",
                "frozen_selection_status": str(before["selection_status"]) if before else "not_attempted",
                "frozen_selected_route": str(before["predicted_route"]) if before else "",
                "selected_pair_id": str(selection["pair_id"]),
                "selection_status": str(selection["selection_status"]),
                "selected_route": str(selection["predicted_route"]),
                "selected_label": str(selection["predicted_label"]),
                "selected_delta": selection["loma_roma_corner_delta"],
                "selected_batch_index": int(selection["matcher_batch_index"]),
                "selection_changed": changed,
                "executed_frozen_route_pairs": executed_by_side[side_id],
                "remaining_frozen_route_pairs_before": remaining_by_side[side_id],
                "v2_status": v2_status,
            }
        )
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(outcomes), stage / "side_outcomes.parquet", compression="zstd")
    conflict_schema = pa.schema(
        [
            ("conflict_type", pa.string()),
            ("normalized_subject_id", pa.string()),
            ("v2_pair_id", pa.string()),
            ("v2_relation_id", pa.string()),
            ("v2_photo_file_location_id", pa.string()),
            ("v2_acceptance_cohort", pa.string()),
            ("new_selected_pair_id", pa.string()),
            ("new_selected_status", pa.string()),
            ("new_selected_route", pa.string()),
            ("new_selected_photo_file_location_id", pa.string()),
            ("suppressed_by_pair_id", pa.string()),
            ("suppression_intersection_over_min", pa.float64()),
            ("resolution", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(conflicts, schema=conflict_schema),
        stage / "v2_conflicts.parquet",
        compression="zstd",
    )
    summary = {
        "schema_version": VERSION,
        "sides": len(outcomes),
        "completion_window_status": dict(Counter(row["completion_window_status"] for row in outcomes)),
        "transitions": dict(
            sorted(
                Counter(
                    f"{row['frozen_window_status']} -> {row['completion_window_status']}" for row in outcomes
                ).items()
            )
        ),
        "selection_changed_sides": sum(row["selection_changed"] for row in outcomes),
        "v2_status": dict(Counter(row["v2_status"] for row in outcomes)),
        "v2_conflicts": len(conflicts),
        "new_primary_accepted_sides_without_v2": sum(
            row["completion_window_status"] == "primary_accepted" and row["v2_status"] == "not_v2_side"
            and not (row["frozen_selection_status"] == "accepted" and row["frozen_selected_route"] == "PRIMARY")
            for row in outcomes
        ),
        "inputs": {
            "frozen_selections": sha256_file(frozen_selections_path),
            "new_selections": sha256_file(new_joint_dir / "selections.parquet"),
            "new_rankings": sha256_file(new_joint_dir / "rankings.parquet"),
            "v2_accepted": sha256_file(v2_accepted_path),
            "census": sha256_file(census_dir / "pair_census.parquet"),
            "executed_pairs": [sha256_file(path) for path in executed_pairs_paths],
        },
    }
    _write_json(stage / "summary.json", summary)
    names = ["side_outcomes.parquet", "v2_conflicts.parquet", "summary.json"]
    success = {
        "schema_version": f"{VERSION}-success",
        "outputs": {name: sha256_file(stage / name) for name in names},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census-dir", type=Path, required=True)
    parser.add_argument("--frozen-selections", type=Path, required=True)
    parser.add_argument("--new-joint-dir", type=Path, required=True)
    parser.add_argument("--v2-accepted", type=Path, required=True)
    parser.add_argument("--executed-pairs", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                census_dir=args.census_dir,
                frozen_selections_path=args.frozen_selections,
                new_joint_dir=args.new_joint_dir,
                v2_accepted_path=args.v2_accepted,
                executed_pairs_paths=args.executed_pairs,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
