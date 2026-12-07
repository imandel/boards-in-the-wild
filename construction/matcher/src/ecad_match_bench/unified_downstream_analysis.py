"""Regenerate unified post-matcher coverage, calibration, and Stage 7 handoff tables."""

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

_POSITIVE_LABELS = {"good", "correct_needs_refinement", "wrong_homography"}
_NEGATIVE_LABELS = {"wrong_side", "wrong_board_or_version"}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _empty_safe(rows: list[dict[str, Any]], schema: pa.Schema | None = None) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=schema)


def _relation_id(pair_id: str) -> str:
    return "stage7_relation_" + hashlib.sha256(
        f"stage7-candidate-v1\0{pair_id}".encode()
    ).hexdigest()[:24]


def _latest_decisions(path: Path) -> list[dict[str, Any]]:
    rows = pq.read_table(path).to_pylist()
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        subject = str(row["subject_id"])
        if subject not in latest or int(row["revision"]) > int(latest[subject]["revision"]):
            latest[subject] = row
    return [latest[key] for key in sorted(latest)]


def run(
    *,
    subject_snapshot_dir: Path,
    pair_manifest_dir: Path,
    render_bank_dir: Path,
    final_rankings_path: Path,
    final_selections_path: Path,
    final_window_path: Path,
    xfeat_pairs_path: Path,
    xfeat_attempts_path: Path,
    xfeat_decisions_path: Path,
    negative_cohort_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    objects = {
        str(row["normalized_object_id"]): row
        for row in pq.read_table(subject_snapshot_dir / "objects.parquet").to_pylist()
    }
    raw_to_objects: defaultdict[str, set[str]] = defaultdict(set)
    for object_id, row in objects.items():
        for digest in row["raw_content_sha256s"]:
            raw_to_objects[str(digest)].add(object_id)
    rankings = pq.read_table(final_rankings_path).to_pylist()
    ranking_index = {
        (str(row["normalized_object_id"]), str(row["side"]), str(row["photo_file_location_id"])): row
        for row in rankings
    }
    selections = {
        str(row["board_side_group_id"]): row
        for row in pq.read_table(final_selections_path).to_pylist()
    }
    window_rows = pq.read_table(final_window_path).to_pylist()

    subject_outcomes = []
    for window in window_rows:
        subject_id = str(window["normalized_subject_id"])
        selected = selections.get(subject_id)
        subject_outcomes.append(
            {
                **window,
                "selected_photo_file_location_id": (
                    str(selected["photo_file_location_id"]) if selected else ""
                ),
                "selected_candidate_rank": int(selected["candidate_rank"]) if selected else None,
                "selected_matcher_batch_index": (
                    int(selected["matcher_batch_index"]) if selected else None
                ),
                "selected_consensus_delta": (
                    float(selected["loma_roma_corner_delta"])
                    if selected and selected["loma_roma_corner_delta"] is not None
                    else None
                ),
                "accepted_primary": bool(
                    selected
                    and selected["selection_status"] == "accepted"
                    and selected["predicted_route"] == "PRIMARY"
                ),
                "accepted_registration_only": bool(
                    selected
                    and selected["selection_status"] == "accepted"
                    and selected["predicted_route"] != "PRIMARY"
                ),
            }
        )
    subject_outcomes.sort(key=lambda row: row["normalized_subject_id"])

    relation_rows = []
    stage7_rows = []
    for subject_id, selected in sorted(selections.items()):
        if selected["selection_status"] != "accepted":
            continue
        object_id = str(selected["normalized_object_id"])
        object_row = objects[object_id]
        route = str(selected["predicted_route"])
        relation = {
            "relation_id": _relation_id(str(selected["pair_id"])),
            "relation_status": "accepted_registration",
            "downstream_disposition": (
                "pending_stage7_population_and_instance_validation"
                if route == "PRIMARY"
                else "identity_registration_only"
                if route == "FALLBACK"
                else "review_only_deferred_route"
            ),
            "pair_id": str(selected["pair_id"]),
            "normalized_subject_id": subject_id,
            "normalized_object_id": object_id,
            "normalization_version_id": str(object_row["normalization_version_id"]),
            "normalized_sha256": str(object_row["normalized_sha256"]),
            "normalized_path_runtime": str(object_row["normalized_path_runtime"]),
            "raw_content_sha256s": object_row["raw_content_sha256s"],
            "cad_file_location_ids": object_row["file_location_ids"],
            "source_record_ids": object_row["source_record_ids"],
            "project_group_ids": object_row["project_group_ids"],
            "side": str(selected["side"]),
            "render_path": str(selected["render_path"]),
            "render_sha256": str(selected["render_sha256"]),
            "render_meta_path": str(selected["render_meta_path"]),
            "render_meta_sha256": str(selected["render_meta_sha256"]),
            "photo_file_location_id": str(selected["photo_file_location_id"]),
            "photo_path": str(selected["photo_path"]),
            "source_snapshot_id": str(selected["source_snapshot_id"]),
            "logical_root_id": str(selected["logical_root_id"]),
            "relative_path": str(selected["relative_path"]),
            "catalog_size_bytes": int(selected["catalog_size_bytes"]),
            "catalog_mtime_ns": int(selected["catalog_mtime_ns"]),
            "candidate_rank": int(selected["candidate_rank"]),
            "matcher_batch_index": int(selected["matcher_batch_index"]),
            "predicted_route": route,
            "predicted_label": str(selected["predicted_label"]),
            "candidate_edge_source": str(selected["candidate_edge_source"]),
            "sam_max_score": float(selected["sam_max_score"]),
            "sam_instance_count": int(selected["sam_instance_count"]),
            "top_boxes_xyxy_normalized": selected["top_boxes_xyxy_normalized"],
            "top_box_scores": selected["top_box_scores"],
            "q75_homography_json": str(selected["q75_homography_json"]),
            "loma_roma_corner_delta": float(selected["loma_roma_corner_delta"]),
            "consensus_threshold": float(selected["consensus_threshold"]),
            "q75_inlier_count": int(selected["q75_inlier_count"] or 0),
            "loma_inlier_count": int(selected["loma_inlier_count"] or 0),
            "joint_source_coverage": float(selected["joint_source_coverage"] or 0),
            "q75_projected_area_ratio": float(selected["q75_projected_area_ratio"] or 0),
            "q75_projected_in_frame_fraction": float(
                selected["q75_projected_in_frame_fraction"] or 0
            ),
            "projective_distortion": selected["projective_distortion"],
            "joint_selection_reason": str(selected["joint_selection_reason"]),
            "cross_side_suppressed": bool(selected["cross_side_suppressed"]),
            "population_verified": False,
            "board_instance_verified": False,
            "component_projection_verified": False,
        }
        relation_rows.append(relation)
        if route == "PRIMARY":
            stage7_rows.append(relation)
    relation_rows.sort(key=lambda row: row["relation_id"])
    stage7_rows.sort(key=lambda row: row["relation_id"])

    board_subjects: defaultdict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in subject_outcomes:
        board_subjects[str(row["normalized_object_id"])][str(row["side"])] = row
    board_rows = []
    for object_id, sides in sorted(board_subjects.items()):
        accepted_primary_sides = [
            side for side, row in sides.items() if row["accepted_primary"]
        ]
        accepted_relation_sides = [
            side
            for side, row in sides.items()
            if row["accepted_primary"] or row["accepted_registration_only"]
        ]
        board_rows.append(
            {
                "normalized_object_id": object_id,
                "front_window_status": sides.get("F", {}).get("window_status", "missing"),
                "back_window_status": sides.get("B", {}).get("window_status", "missing"),
                "front_selection_status": sides.get("F", {}).get("selection_status", "missing"),
                "back_selection_status": sides.get("B", {}).get("selection_status", "missing"),
                "accepted_primary_sides": sorted(accepted_primary_sides),
                "accepted_registration_sides": sorted(accepted_relation_sides),
                "has_primary_relation": bool(accepted_primary_sides),
                "has_both_primary_sides": len(accepted_primary_sides) == 2,
                "has_registration_relation": bool(accepted_relation_sides),
            }
        )

    xfeat_pairs = {
        str(row["pair_id"]): row for row in pq.read_table(xfeat_pairs_path).to_pylist()
    }
    attempt_to_pair = {
        str(row["attempt_id"]): str(row["pair_id"])
        for row in pq.read_table(xfeat_attempts_path, columns=["attempt_id", "pair_id"]).to_pylist()
    }
    calibration = []
    human_keys: set[tuple[str, str, str]] = set()
    for decision in _latest_decisions(xfeat_decisions_path):
        attempt_id = str(decision["subject_id"])
        old_pair = xfeat_pairs.get(attempt_to_pair.get(attempt_id, ""))
        if old_pair is None:
            continue
        label = str(decision["label"])
        label_class = (
            "positive_identity"
            if label in _POSITIVE_LABELS
            else "negative_identity"
            if label in _NEGATIVE_LABELS
            else "other_reviewed"
        )
        for object_id in sorted(raw_to_objects.get(str(old_pair["cad_content_sha256"]), set())):
            key = (object_id, str(old_pair["side"]), str(old_pair["photo_file_location_id"]))
            human_keys.add(key)
            observed = ranking_index.get(key)
            calibration.append(
                {
                    "calibration_source": "xfeat_near_miss_human_review",
                    "label": label,
                    "label_class": label_class,
                    "normalized_object_id": object_id,
                    "normalized_subject_id": f"{object_id}:{old_pair['side']}",
                    "side": str(old_pair["side"]),
                    "photo_file_location_id": str(old_pair["photo_file_location_id"]),
                    "executed_in_unified_cap": observed is not None,
                    "unified_pair_id": str(observed["pair_id"]) if observed else "",
                    "geometry_gate": bool(observed["geometry_gate"]) if observed else False,
                    "loma_roma_corner_delta": (
                        observed["loma_roma_corner_delta"] if observed else None
                    ),
                    "unified_selection_status": (
                        selections.get(f"{object_id}:{old_pair['side']}", {}).get(
                            "selection_status", "not_attempted"
                        )
                    ),
                }
            )
    for negative in pq.read_table(negative_cohort_path).to_pylist():
        for object_id in sorted(raw_to_objects.get(str(negative["cad_content_sha256"]), set())):
            key = (object_id, str(negative["side"]), str(negative["photo_file_location_id"]))
            if key in human_keys:
                continue
            observed = ranking_index.get(key)
            calibration.append(
                {
                    "calibration_source": "heldout_exact_side_revision_negative",
                    "label": str(negative["review_label"]),
                    "label_class": "negative_identity",
                    "normalized_object_id": object_id,
                    "normalized_subject_id": f"{object_id}:{negative['side']}",
                    "side": str(negative["side"]),
                    "photo_file_location_id": str(negative["photo_file_location_id"]),
                    "executed_in_unified_cap": observed is not None,
                    "unified_pair_id": str(observed["pair_id"]) if observed else "",
                    "geometry_gate": bool(observed["geometry_gate"]) if observed else False,
                    "loma_roma_corner_delta": (
                        observed["loma_roma_corner_delta"] if observed else None
                    ),
                    "unified_selection_status": (
                        selections.get(f"{object_id}:{negative['side']}", {}).get(
                            "selection_status", "not_attempted"
                        )
                    ),
                }
            )
    calibration.sort(
        key=lambda row: (
            row["calibration_source"],
            row["normalized_subject_id"],
            row["photo_file_location_id"],
        )
    )

    threshold_metrics = {}
    for threshold in (0.02, 0.03, 0.05, 0.10):
        positives = [
            row
            for row in calibration
            if row["label_class"] == "positive_identity" and row["executed_in_unified_cap"]
        ]
        negatives = [
            row
            for row in calibration
            if row["label_class"] == "negative_identity" and row["executed_in_unified_cap"]
        ]
        def passes(row: dict[str, Any]) -> bool:
            return bool(
                row["geometry_gate"]
                and row["loma_roma_corner_delta"] is not None
                and row["loma_roma_corner_delta"] <= threshold
            )
        threshold_metrics[f"{threshold:.2f}"] = {
            "covered_positives": len(positives),
            "covered_negatives": len(negatives),
            "positive_recall": sum(map(passes, positives)) / len(positives) if positives else None,
            "negative_leak": sum(map(passes, negatives)) / len(negatives) if negatives else None,
        }

    review_pool = []
    for row in selections.values():
        stratum = (
            "accepted_primary_new_project_edge"
            if row["selection_status"] == "accepted"
            and row["predicted_route"] == "PRIMARY"
            and row["candidate_edge_source"] == "project_group_claim"
            else "accepted_registration_only"
            if row["selection_status"] == "accepted"
            and row["predicted_route"] != "PRIMARY"
            else "cross_side_conflict"
            if row["joint_selection_reason"] == "cross_side_conflict_abstention"
            else "uncertain"
            if row["selection_status"] == "uncertain"
            else "no_plausible_match"
            if row["selection_status"] == "no_plausible_match"
            else ""
        )
        if stratum:
            review_pool.append({**row, "review_stratum": stratum})
    review_sample = []
    for stratum in sorted({row["review_stratum"] for row in review_pool}):
        rows = [row for row in review_pool if row["review_stratum"] == stratum]
        rows.sort(key=lambda row: hashlib.sha256(str(row["pair_id"]).encode()).hexdigest())
        review_sample.extend(rows[:100])
    review_sample.sort(key=lambda row: (row["review_stratum"], row["pair_id"]))

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    paths = {
        "subject_outcomes": stage / "subject_outcomes.parquet",
        "board_outcomes": stage / "board_outcomes.parquet",
        "registration_relations": stage / "registration_relations.parquet",
        "stage7_candidates": stage / "stage7_candidates.parquet",
        "calibration_rows": stage / "calibration_rows.parquet",
        "review_sample": stage / "review_sample.parquet",
    }
    pq.write_table(_empty_safe(subject_outcomes), paths["subject_outcomes"], compression="zstd")
    pq.write_table(_empty_safe(board_rows), paths["board_outcomes"], compression="zstd")
    relation_table = _empty_safe(relation_rows)
    pq.write_table(relation_table, paths["registration_relations"], compression="zstd")
    pq.write_table(
        _empty_safe(stage7_rows, relation_table.schema),
        paths["stage7_candidates"],
        compression="zstd",
    )
    pq.write_table(_empty_safe(calibration), paths["calibration_rows"], compression="zstd")
    pq.write_table(_empty_safe(review_sample), paths["review_sample"], compression="zstd")
    summary = {
        "schema_version": "unified-post-matcher-analysis/v1",
        "subjects": len(subject_outcomes),
        "boards": len(board_rows),
        "selection_status_counts": dict(
            sorted(Counter(row["selection_status"] for row in subject_outcomes).items())
        ),
        "window_status_counts": dict(
            sorted(Counter(row["window_status"] for row in subject_outcomes).items())
        ),
        "accepted_registration_relations": len(relation_rows),
        "stage7_primary_candidates": len(stage7_rows),
        "boards_with_primary_relation": sum(row["has_primary_relation"] for row in board_rows),
        "boards_with_both_primary_sides": sum(
            row["has_both_primary_sides"] for row in board_rows
        ),
        "calibration_rows": len(calibration),
        "threshold_calibration": threshold_metrics,
        "review_sample_rows": len(review_sample),
        "review_sample_strata": dict(
            sorted(Counter(row["review_stratum"] for row in review_sample).items())
        ),
        "stage7_boundary": (
            "accepted PRIMARY registrations are candidates only; population, instance, and "
            "component projection remain unverified"
        ),
        "inputs": {
            "subject_snapshot_success": sha256_file(subject_snapshot_dir / "success.json"),
            "pair_manifest_success": sha256_file(pair_manifest_dir / "success.json"),
            "render_bank_success": sha256_file(render_bank_dir / "success.json"),
            "final_rankings": sha256_file(final_rankings_path),
            "final_selections": sha256_file(final_selections_path),
            "final_window": sha256_file(final_window_path),
            "xfeat_pairs": sha256_file(xfeat_pairs_path),
            "xfeat_attempts": sha256_file(xfeat_attempts_path),
            "xfeat_decisions": sha256_file(xfeat_decisions_path),
            "negative_cohort": sha256_file(negative_cohort_path),
        },
        "source_writes": False,
    }
    summary_path = stage / "summary.json"
    _write_json(summary_path, summary)
    success = {
        "schema_version": "unified-post-matcher-analysis-success/v1",
        **{f"{key}_sha256": sha256_file(path) for key, path in paths.items()},
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject-snapshot-dir", type=Path, required=True)
    parser.add_argument("--pair-manifest-dir", type=Path, required=True)
    parser.add_argument("--render-bank-dir", type=Path, required=True)
    parser.add_argument("--final-rankings", type=Path, required=True)
    parser.add_argument("--final-selections", type=Path, required=True)
    parser.add_argument("--final-window", type=Path, required=True)
    parser.add_argument("--xfeat-pairs", type=Path, required=True)
    parser.add_argument("--xfeat-attempts", type=Path, required=True)
    parser.add_argument("--xfeat-decisions", type=Path, required=True)
    parser.add_argument("--negative-cohort", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                subject_snapshot_dir=args.subject_snapshot_dir,
                pair_manifest_dir=args.pair_manifest_dir,
                render_bank_dir=args.render_bank_dir,
                final_rankings_path=args.final_rankings,
                final_selections_path=args.final_selections,
                final_window_path=args.final_window,
                xfeat_pairs_path=args.xfeat_pairs,
                xfeat_attempts_path=args.xfeat_attempts,
                xfeat_decisions_path=args.xfeat_decisions,
                negative_cohort_path=args.negative_cohort,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
