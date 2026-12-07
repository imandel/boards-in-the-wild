"""Report the frozen legacy-overlap comparison under selected render recipes."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def _fraction(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def run(
    *,
    pairs_path: Path,
    selections_path: Path,
    rankings_path: Path,
    target_ranks_path: Path,
    cascade_summary_path: Path,
    shortlist_summary_path: Path,
    roma_summary_path: Path,
    render_summary_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    selections = pq.read_table(selections_path).to_pylist()
    target_ranks = pq.read_table(target_ranks_path).to_pylist()
    target_groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in target_ranks:
        target_groups[pairs[row["pair_id"]]["board_side_group_id"]].append(row)
    side_rows = []
    disagreements = []
    for selection in selections:
        pair = pairs[selection["pair_id"]]
        targets = target_groups.get(selection["board_side_group_id"], [])
        best_target_rank = min(
            (row["cascade_rank"] for row in targets if row["cascade_rank"] is not None),
            default=None,
        )
        row = {
            "board_group_id": selection["board_group_id"],
            "board_side_group_id": selection["board_side_group_id"],
            "side": selection["side"],
            "canonical_format": pair["canonical_format"],
            "render_variant": pair["render_variant"],
            "pair_id": selection["pair_id"],
            "source_pair_id": pair["source_pair_id"],
            "photo_file_location_id": selection["photo_file_location_id"],
            "selection_status": selection["selection_status"],
            "has_legacy_target": bool(targets),
            "legacy_target_count": len(targets),
            "selected_exact_legacy_target": selection["legacy_accepted_target"],
            "best_legacy_target_rank": best_target_rank,
            "consensus_within_2pct": selection["consensus_within_2pct"],
            "geometry_gate": selection["geometry_gate"],
            "projective_distortion": selection["projective_distortion"],
            "shortlist_size": selection["shortlist_size"],
        }
        side_rows.append(row)
        if row["has_legacy_target"] and not row["selected_exact_legacy_target"]:
            disagreements.append({**row, "disagreement_type": "alternate_selected"})
        elif row["selected_exact_legacy_target"] and row["selection_status"] != "accepted":
            disagreements.append({**row, "disagreement_type": "legacy_target_abstained"})
    by_board: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in side_rows:
        by_board[row["board_group_id"]].append(row)
    cross_side_conflicts = []
    for board_id, rows in sorted(by_board.items()):
        accepted = [row for row in rows if row["selection_status"] == "accepted"]
        if len(accepted) == 2 and len({row["photo_file_location_id"] for row in accepted}) == 1:
            cross_side_conflicts.append(
                {
                    "board_group_id": board_id,
                    "photo_file_location_id": accepted[0]["photo_file_location_id"],
                    "front_pair_id": next(row["pair_id"] for row in accepted if row["side"] == "F"),
                    "back_pair_id": next(row["pair_id"] for row in accepted if row["side"] == "B"),
                    "reason_code": "cross_side_conflict_or_multi_instance_photo",
                }
            )
    status_counts = Counter(row["selection_status"] for row in side_rows)
    target_side_rows = [row for row in side_rows if row["has_legacy_target"]]
    non_target_side_rows = [row for row in side_rows if not row["has_legacy_target"]]
    accepted_rows = [row for row in side_rows if row["selection_status"] == "accepted"]
    exact_accepted = [row for row in accepted_rows if row["selected_exact_legacy_target"]]
    format_breakdown = {}
    for canonical_format in sorted({row["canonical_format"] for row in side_rows}):
        rows = [row for row in side_rows if row["canonical_format"] == canonical_format]
        accepted = [row for row in rows if row["selection_status"] == "accepted"]
        format_breakdown[canonical_format] = {
            "sides": len(rows),
            "status_counts": dict(sorted(Counter(row["selection_status"] for row in rows).items())),
            "legacy_target_sides": sum(row["has_legacy_target"] for row in rows),
            "selected_exact_legacy_target": sum(
                row["selected_exact_legacy_target"] for row in rows
            ),
            "accepted_exact_legacy_target": sum(
                row["selected_exact_legacy_target"] for row in accepted
            ),
        }
    cascade_summary = json.loads(cascade_summary_path.read_text(encoding="utf-8"))
    shortlist_summary = json.loads(shortlist_summary_path.read_text(encoding="utf-8"))
    roma_summary = json.loads(roma_summary_path.read_text(encoding="utf-8"))
    render_summary = json.loads(render_summary_path.read_text(encoding="utf-8"))
    summary = {
        "schema_version": "legacy-overlap-winning-recipes-analysis/v1",
        "boards": len(by_board),
        "sides": len(side_rows),
        "candidate_pairs": cascade_summary["original_candidate_pairs"],
        "roma_pairs": cascade_summary["roma_evaluated_pairs"],
        "candidate_reduction_fraction": cascade_summary["candidate_reduction_fraction"],
        "roma_calls_per_side_mean": cascade_summary["roma_evaluations_per_side_mean"],
        "status_counts": dict(sorted(status_counts.items())),
        "boards_with_any_accepted_side": sum(
            any(row["selection_status"] == "accepted" for row in rows) for rows in by_board.values()
        ),
        "boards_with_both_sides_accepted": sum(
            sum(row["selection_status"] == "accepted" for row in rows) == 2
            for rows in by_board.values()
        ),
        "legacy_target_rows": len(target_ranks),
        "legacy_target_sides": len(target_side_rows),
        "weak_target_recall": cascade_summary["weak_target_recall"],
        "weak_target_shortlist_recall": shortlist_summary["weak_target_shortlist_recall"],
        "selected_exact_legacy_target": sum(
            row["selected_exact_legacy_target"] for row in side_rows
        ),
        "accepted_exact_legacy_target": len(exact_accepted),
        "accepted_exact_fraction_of_accepted": _fraction(len(exact_accepted), len(accepted_rows)),
        "accepted_exact_fraction_of_legacy_target_sides": _fraction(
            len(exact_accepted), len(target_side_rows)
        ),
        "accepted_alternate_on_legacy_target_side": sum(
            row["selection_status"] == "accepted"
            and row["has_legacy_target"]
            and not row["selected_exact_legacy_target"]
            for row in side_rows
        ),
        "accepted_on_side_without_legacy_target": sum(
            row["selection_status"] == "accepted" for row in non_target_side_rows
        ),
        "target_side_status_counts": dict(
            sorted(Counter(row["selection_status"] for row in target_side_rows).items())
        ),
        "non_target_side_status_counts": dict(
            sorted(Counter(row["selection_status"] for row in non_target_side_rows).items())
        ),
        "cross_side_conflict_or_multi_instance_cases": len(cross_side_conflicts),
        "format_breakdown": format_breakdown,
        "render_recipes": render_summary["selected_recipes_by_side"],
        "render_failures": render_summary["render_failures"],
        "roma_runtime_seconds_sum": roma_summary["runtime_seconds_sum"],
        "legacy_targets_are_weak_evidence": True,
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    side_path = stage / "side_comparison.parquet"
    disagreement_path = stage / "disagreements.parquet"
    conflict_path = stage / "cross_side_conflicts.parquet"
    pq.write_table(pa.Table.from_pylist(side_rows), side_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(disagreements), disagreement_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(cross_side_conflicts), conflict_path, compression="zstd")
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = f"""# Frozen 760-board legacy-overlap comparison

**Status:** experimental and unpromoted; legacy accepted rows are weak evidence.

- Inputs: {summary["boards"]} boards, {summary["sides"]} sides, {summary["candidate_pairs"]:,} candidate pairs, {summary["legacy_target_rows"]:,} legacy target rows across {summary["legacy_target_sides"]:,} sides.
- Recipes: {render_summary["selected_recipes_by_side"]}; render failures: {summary["render_failures"]}.
- Cascade: {summary["roma_pairs"]:,} RoMa calls ({summary["roma_calls_per_side_mean"]:.2f}/side; {100 * summary["candidate_reduction_fraction"]:.1f}% reduction).
- Status: {summary["status_counts"]["accepted"]} accepted, {summary["status_counts"]["uncertain"]} uncertain, {summary["status_counts"]["no_plausible_match"]} no plausible match.
- Board coverage: {summary["boards_with_any_accepted_side"]} with at least one accepted side; {summary["boards_with_both_sides_accepted"]} with both sides accepted.
- Weak-target Recall@1/3/5/10/20: {cascade_summary["weak_target_recall"]["recall_at_1"]:.1%} / {cascade_summary["weak_target_recall"]["recall_at_3"]:.1%} / {cascade_summary["weak_target_recall"]["recall_at_5"]:.1%} / {cascade_summary["weak_target_recall"]["recall_at_10"]:.1%} / {cascade_summary["weak_target_recall"]["recall_at_20"]:.1%}.
- Exact accepted legacy target: {summary["accepted_exact_legacy_target"]} sides ({summary["accepted_exact_fraction_of_legacy_target_sides"]:.1%} of legacy-target sides; {summary["accepted_exact_fraction_of_accepted"]:.1%} of accepted outputs).
- Accepted disagreements: {summary["accepted_alternate_on_legacy_target_side"]} alternate candidates on a legacy-target side; {summary["accepted_on_side_without_legacy_target"]} accepted sides with no legacy target.
- Cross-side triage: {summary["cross_side_conflict_or_multi_instance_cases"]} boards accept F/B on the same photo and require conflict-versus-multi-instance adjudication.

Do not interpret exact legacy agreement as ground-truth accuracy. The accepted alternatives include possible improvements and errors; abstentions are intentional.
"""
    report_path = stage / "report.md"
    report_path.write_text(report, encoding="utf-8")
    success = {
        "schema_version": "legacy-overlap-winning-recipes-analysis-success/v1",
        "side_comparison_sha256": sha256_file(side_path),
        "disagreements_sha256": sha256_file(disagreement_path),
        "cross_side_conflicts_sha256": sha256_file(conflict_path),
        "summary_sha256": sha256_file(summary_path),
        "report_sha256": sha256_file(report_path),
        "rankings_sha256": sha256_file(rankings_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--target-ranks", type=Path, required=True)
    parser.add_argument("--cascade-summary", type=Path, required=True)
    parser.add_argument("--shortlist-summary", type=Path, required=True)
    parser.add_argument("--roma-summary", type=Path, required=True)
    parser.add_argument("--render-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                pairs_path=args.pairs,
                selections_path=args.selections,
                rankings_path=args.rankings,
                target_ranks_path=args.target_ranks,
                cascade_summary_path=args.cascade_summary,
                shortlist_summary_path=args.shortlist_summary,
                roma_summary_path=args.roma_summary,
                render_summary_path=args.render_summary,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
