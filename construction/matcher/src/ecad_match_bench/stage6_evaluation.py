"""Freeze the Stage 6 production evaluation gate and relation-review plan.

This stage reads only already-derived project tables. It does not open source photos.
A separate media materializer consumes the frozen ``review_input_files.parquet`` manifest.
"""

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

VERSION = "stage6-production-evaluation/v1"
_VALID_MATCHER_FEED_LABELS = {"valid_in_ranks_1_8", "valid_in_ranks_9_16"}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_table(path: Path, rows: list[dict[str, Any]], schema: pa.Schema | None = None) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _request_fingerprint(inputs: dict[str, str], config: dict[str, Any]) -> str:
    payload = json.dumps(
        {"implementation": VERSION, "inputs": inputs, "config": config},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _verify_completed(output_dir: Path, request_fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    request_path = output_dir / "request.json"
    if not success_path.is_file() or not request_path.is_file():
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != request_fingerprint:
        raise ValueError(f"completed output has a different request fingerprint: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success.get("outputs", {}).items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"completed output checksum mismatch: {path}")
    return success


def _latest_decisions(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(path).to_pylist():
        subject = str(row["subject_id"])
        if subject not in latest or int(row["revision"]) > int(latest[subject]["revision"]):
            latest[subject] = row
    return latest


def _selected_category(old_rank: int | None) -> str:
    if old_rank is None:
        return "outside_reviewed_candidate_pool"
    if old_rank <= 8:
        return "old_rank_1_8"
    if old_rank <= 16:
        return "old_rank_9_16"
    if old_rank <= 24:
        return "old_rank_17_24"
    return "old_rank_25_plus"


def _matcher_feed_rows(
    *,
    review_rows: list[dict[str, Any]],
    review_candidates: list[dict[str, Any]],
    decisions: dict[str, dict[str, Any]],
    benchmark_rows: list[dict[str, Any]],
    aliases: list[dict[str, Any]],
    selections: dict[str, dict[str, Any]],
    outcomes: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    board_hashes: defaultdict[str, set[str]] = defaultdict(set)
    for row in benchmark_rows:
        board_hashes[str(row["normalized_board_id"])].add(str(row["cad_content_sha256"]))
    raw_to_objects: defaultdict[str, set[str]] = defaultdict(set)
    for row in aliases:
        raw_to_objects[str(row["raw_content_sha256"])].add(str(row["normalized_object_id"]))
    old_ranks = {
        (str(row["group_id"]), str(row["file_location_id"])): int(row["candidate_rank"])
        for row in review_candidates
    }
    result: list[dict[str, Any]] = []
    for review in sorted(review_rows, key=lambda row: str(row["subject_id"])):
        review_subject = str(review["subject_id"])
        decision = decisions.get(review_subject)
        if decision is None:
            raise ValueError(f"matcher-feed subject has no decision: {review_subject}")
        hashes = board_hashes.get(str(review["normalized_board_id"]), set())
        if len(hashes) != 1:
            raise ValueError(
                f"matcher-feed board requires exactly one CAD hash: {review['normalized_board_id']}"
            )
        cad_hash = next(iter(hashes))
        object_ids = sorted(raw_to_objects.get(cad_hash, set()))
        if not object_ids:
            raise ValueError(f"matcher-feed CAD hash did not crosswalk: {cad_hash}")
        for object_id in object_ids:
            normalized_subject_id = f"{object_id}:{review['side']}"
            selected = selections.get(normalized_subject_id)
            outcome = outcomes.get(normalized_subject_id)
            if outcome is None:
                raise ValueError(f"matcher-feed subject has no production outcome: {normalized_subject_id}")
            selected_location = str(selected["photo_file_location_id"]) if selected else ""
            old_rank = old_ranks.get((str(review["group_id"]), selected_location))
            label = str(decision["label"])
            primary_accepted = bool(
                selected
                and selected["selection_status"] == "accepted"
                and selected["predicted_route"] == "PRIMARY"
            )
            registration_accepted = bool(selected and selected["selection_status"] == "accepted")
            contradiction = ""
            if primary_accepted and label == "valid_in_ranks_9_16" and old_rank is not None:
                if old_rank <= 8:
                    contradiction = "primary_selected_before_first_human_valid_bucket"
            if (
                primary_accepted
                and label == "no_valid_populated_candidate"
                and old_rank is not None
                and old_rank <= 24
            ):
                contradiction = "primary_selected_from_human_no_valid_through_24_pool"
            result.append(
                {
                    "review_subject_id": review_subject,
                    "review_label": label,
                    "review_decision_id": str(decision["decision_id"]),
                    "legacy_normalized_board_id": str(review["normalized_board_id"]),
                    "cad_content_sha256": cad_hash,
                    "normalized_object_id": object_id,
                    "normalized_subject_id": normalized_subject_id,
                    "side": str(review["side"]),
                    "production_window_status": str(outcome["window_status"]),
                    "production_selection_status": str(outcome["selection_status"]),
                    "registration_accepted": registration_accepted,
                    "primary_accepted": primary_accepted,
                    "selected_pair_id": str(selected["pair_id"]) if selected else "",
                    "selected_photo_file_location_id": selected_location,
                    "selected_candidate_rank": int(selected["candidate_rank"]) if selected else None,
                    "selected_matcher_batch_index": (
                        int(selected["matcher_batch_index"]) if selected else None
                    ),
                    "selected_route": str(selected["predicted_route"]) if selected else "",
                    "selected_old_review_rank": old_rank,
                    "selected_old_review_rank_category": _selected_category(old_rank),
                    "diagnostic_contradiction": contradiction,
                }
            )
    result.sort(key=lambda row: (row["review_subject_id"], row["normalized_subject_id"]))
    return result


def _calibration_rows(
    rows: list[dict[str, Any]], selections: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        selected = selections.get(str(row["normalized_subject_id"]))
        selected_accepted = bool(selected and selected["selection_status"] == "accepted")
        exact_selected = bool(
            selected_accepted
            and selected["photo_file_location_id"] == row["photo_file_location_id"]
        )
        result.append(
            {
                **row,
                "selected_pair_id": str(selected["pair_id"]) if selected else "",
                "selected_status": str(selected["selection_status"]) if selected else "missing",
                "selected_route": str(selected["predicted_route"]) if selected else "",
                "selected_photo_file_location_id": (
                    str(selected["photo_file_location_id"]) if selected else ""
                ),
                "subject_has_accepted_registration": selected_accepted,
                "exact_calibration_photo_selected_accepted": exact_selected,
            }
        )
    result.sort(
        key=lambda row: (
            str(row["calibration_source"]),
            str(row["normalized_subject_id"]),
            str(row["photo_file_location_id"]),
        )
    )
    return result


def _passes(row: dict[str, Any], threshold: float) -> bool:
    return bool(
        row["executed_in_unified_cap"]
        and row["geometry_gate"]
        and row["loma_roma_corner_delta"] is not None
        and float(row["loma_roma_corner_delta"]) <= threshold
    )


def _class_metrics(rows: list[dict[str, Any]], label_class: str, threshold: float) -> dict[str, Any]:
    selected = [row for row in rows if row["label_class"] == label_class]
    covered = [row for row in selected if row["executed_in_unified_cap"]]
    passing = sum(_passes(row, threshold) for row in selected)
    exact = sum(bool(row["exact_calibration_photo_selected_accepted"]) for row in selected)
    subjects = {str(row["normalized_subject_id"]) for row in selected}
    accepted_subjects = {
        str(row["normalized_subject_id"])
        for row in selected
        if row["subject_has_accepted_registration"]
    }
    return {
        "rows": len(selected),
        "subjects": len(subjects),
        "covered_rows": len(covered),
        "coverage": len(covered) / len(selected) if selected else None,
        "consensus_pass_rows": passing,
        "consensus_rate_covered": passing / len(covered) if covered else None,
        "consensus_rate_end_to_end": passing / len(selected) if selected else None,
        "exact_labeled_photo_selected_accepted": exact,
        "exact_labeled_photo_selection_rate": exact / len(selected) if selected else None,
        "subjects_with_any_accepted_registration": len(accepted_subjects),
        "subject_any_registration_rate": len(accepted_subjects) / len(subjects) if subjects else None,
    }


def _calibration_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    thresholds: dict[str, Any] = {}
    for threshold in (0.02, 0.03, 0.05, 0.10):
        thresholds[f"{threshold:.2f}"] = {
            "positive_identity": _class_metrics(rows, "positive_identity", threshold),
            "negative_identity": _class_metrics(rows, "negative_identity", threshold),
        }
    by_label = {}
    for label in sorted({str(row["label"]) for row in rows}):
        selected = [row for row in rows if row["label"] == label]
        covered = [row for row in selected if row["executed_in_unified_cap"]]
        passing = sum(_passes(row, 0.03) for row in selected)
        by_label[label] = {
            "rows": len(selected),
            "covered_rows": len(covered),
            "consensus_pass_at_3pct": passing,
            "consensus_rate_covered_at_3pct": passing / len(covered) if covered else None,
            "exact_labeled_photo_selected_accepted": sum(
                bool(row["exact_calibration_photo_selected_accepted"]) for row in selected
            ),
        }
    return {"thresholds": thresholds, "by_label_at_3pct": by_label}


def _deterministic_take(
    rows: list[dict[str, Any]], count: int, seed: str, stratum: str
) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{seed}\0{stratum}\0{row['pair_id']}".encode()
        ).hexdigest(),
    )[:count]


def _review_row(
    row: dict[str, Any],
    *,
    stratum: str,
    outcome: dict[str, Any] | None,
    matcher_feed: dict[str, Any] | None,
    calibration_labels: list[str],
) -> dict[str, Any]:
    pair_id = str(row["pair_id"])
    review_id = "stage6_review_" + hashlib.sha256(
        f"stage6-relation-review-v1\0{pair_id}".encode()
    ).hexdigest()[:24]
    return {
        "review_id": review_id,
        "review_stratum": stratum,
        "pair_id": pair_id,
        "normalized_subject_id": str(row["normalized_subject_id"]),
        "normalized_object_id": str(row["normalized_object_id"]),
        "normalized_sha256": str(row["normalized_sha256"]),
        "canonical_format": str(row["canonical_format"]),
        "side": str(row["side"]),
        "selection_status": str(row["selection_status"]),
        "predicted_route": str(row["predicted_route"]),
        "predicted_label": str(row["predicted_label"]),
        "candidate_edge_source": str(row["candidate_edge_source"]),
        "candidate_rank": int(row["candidate_rank"]),
        "matcher_batch_index": int(row["matcher_batch_index"]),
        "window_status": str(outcome["window_status"]) if outcome else "",
        "loma_roma_corner_delta": row["loma_roma_corner_delta"],
        "geometry_gate": bool(row["geometry_gate"]),
        "q75_inlier_count": int(row["q75_inlier_count"] or 0),
        "loma_inlier_count": int(row["loma_inlier_count"] or 0),
        "joint_source_coverage": float(row["joint_source_coverage"] or 0),
        "q75_projected_area_ratio": row["q75_projected_area_ratio"],
        "q75_projected_in_frame_fraction": row["q75_projected_in_frame_fraction"],
        "projective_distortion": row["projective_distortion"],
        "joint_selection_reason": str(row["joint_selection_reason"]),
        "q75_homography_json": str(row["q75_homography_json"] or ""),
        "render_path": str(row["render_path"]),
        "render_sha256": str(row["render_sha256"]),
        "photo_file_location_id": str(row["photo_file_location_id"]),
        "photo_path": str(row["photo_path"]),
        "source_snapshot_id": str(row["source_snapshot_id"]),
        "logical_root_id": str(row["logical_root_id"]),
        "relative_path": str(row["relative_path"]),
        "path_bytes_b64": str(row.get("path_bytes_b64") or ""),
        "catalog_size_bytes": int(row["catalog_size_bytes"]),
        "catalog_mtime_ns": int(row["catalog_mtime_ns"]),
        "matcher_feed_label": str(matcher_feed["review_label"]) if matcher_feed else "",
        "matcher_feed_old_rank": (
            matcher_feed["selected_old_review_rank"] if matcher_feed else None
        ),
        "matcher_feed_diagnostic": (
            str(matcher_feed["diagnostic_contradiction"]) if matcher_feed else ""
        ),
        "calibration_labels": sorted(calibration_labels),
    }


def _review_sample(
    *,
    selections: list[dict[str, Any]],
    outcomes: dict[str, dict[str, Any]],
    matcher_feed_rows: list[dict[str, Any]],
    calibration_rows: list[dict[str, Any]],
    seed: str,
) -> list[dict[str, Any]]:
    by_pair = {str(row["pair_id"]): row for row in selections}
    matcher_by_pair = {
        str(row["selected_pair_id"]): row
        for row in matcher_feed_rows
        if row["selected_pair_id"]
    }
    calibration_by_pair: defaultdict[str, list[str]] = defaultdict(list)
    negative_exact_pairs: set[str] = set()
    for row in calibration_rows:
        if row["exact_calibration_photo_selected_accepted"] and row["selected_pair_id"]:
            pair_id = str(row["selected_pair_id"])
            calibration_by_pair[pair_id].append(str(row["label"]))
            if row["label_class"] == "negative_identity":
                negative_exact_pairs.add(pair_id)
    selected_ids: set[str] = set()
    result: list[dict[str, Any]] = []

    def add(stratum: str, rows: list[dict[str, Any]], count: int | None = None) -> None:
        available = [row for row in rows if str(row["pair_id"]) not in selected_ids]
        chosen = available if count is None else _deterministic_take(available, count, seed, stratum)
        for row in chosen:
            pair_id = str(row["pair_id"])
            selected_ids.add(pair_id)
            result.append(
                _review_row(
                    row,
                    stratum=stratum,
                    outcome=outcomes.get(str(row["normalized_subject_id"])),
                    matcher_feed=matcher_by_pair.get(pair_id),
                    calibration_labels=calibration_by_pair.get(pair_id, []),
                )
            )

    accepted = [row for row in selections if row["selection_status"] == "accepted"]
    add(
        "matcher_feed_accepted_registration",
        [
            by_pair[pair]
            for pair in sorted(matcher_by_pair)
            if pair in by_pair and matcher_by_pair[pair]["registration_accepted"]
        ],
    )
    add(
        "known_negative_exact_selected",
        [by_pair[pair] for pair in sorted(negative_exact_pairs) if pair in by_pair],
    )
    add(
        "accepted_primary_near_gate",
        [
            row
            for row in accepted
            if row["predicted_route"] == "PRIMARY"
            and row["loma_roma_corner_delta"] is not None
            and float(row["loma_roma_corner_delta"]) > 0.02
        ],
        50,
    )
    add(
        "accepted_primary_project_only",
        [
            row
            for row in accepted
            if row["predicted_route"] == "PRIMARY"
            and row["candidate_edge_source"] == "project_group_claim"
        ],
        80,
    )
    add(
        "accepted_primary_legacy_edge",
        [
            row
            for row in accepted
            if row["predicted_route"] == "PRIMARY"
            and row["candidate_edge_source"] != "project_group_claim"
        ],
        80,
    )
    add(
        "accepted_fallback_registration",
        [row for row in accepted if row["predicted_route"] == "FALLBACK"],
        50,
    )
    add(
        "cross_side_conflict_abstention",
        [
            row
            for row in selections
            if row["joint_selection_reason"] == "cross_side_conflict_abstention"
        ],
    )
    add(
        "uncertain_3_to_5pct_review_band",
        [
            row
            for row in selections
            if row["selection_status"] == "uncertain"
            and row["geometry_gate"]
            and row["loma_roma_corner_delta"] is not None
            and 0.03 < float(row["loma_roma_corner_delta"]) <= 0.05
        ],
        40,
    )
    add(
        "batch_cap_exhausted",
        [
            row
            for row in selections
            if outcomes.get(str(row["normalized_subject_id"]), {}).get("window_status")
            == "exhausted_at_batch_cap"
        ],
        40,
    )
    add(
        "queue_exhausted",
        [
            row
            for row in selections
            if outcomes.get(str(row["normalized_subject_id"]), {}).get("window_status")
            == "queue_exhausted"
        ],
        40,
    )
    result.sort(key=lambda row: (row["review_stratum"], row["review_id"]))
    return result


def _review_input_files(review_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for row in review_rows:
        location = str(row["photo_file_location_id"])
        evidence = {
            "source_snapshot_id": str(row["source_snapshot_id"]),
            "file_location_id": location,
            "logical_root_id": str(row["logical_root_id"]),
            "relative_path": str(row["relative_path"]),
            "path_bytes_b64": str(row["path_bytes_b64"]),
            "absolute_path_runtime": str(row["photo_path"]),
            "catalog_size_bytes": int(row["catalog_size_bytes"]),
            "catalog_mtime_ns": int(row["catalog_mtime_ns"]),
            "purpose": "stage6_relation_evaluation_media",
            "output_namespace": "stage6_relation_evaluation_media_v1",
        }
        prior = unique.get(location)
        if prior is not None and prior != evidence:
            raise ValueError(f"conflicting photo evidence for {location}")
        unique[location] = evidence
    return [unique[key] for key in sorted(unique)]


def _matcher_feed_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row["review_label"] in _VALID_MATCHER_FEED_LABELS]
    no_valid = [row for row in rows if row["review_label"] == "no_valid_populated_candidate"]
    by_label = {}
    for label in sorted({str(row["review_label"]) for row in rows}):
        selected = [row for row in rows if row["review_label"] == label]
        by_label[label] = {
            "subjects": len(selected),
            "primary_accepted": sum(bool(row["primary_accepted"]) for row in selected),
            "registration_accepted": sum(bool(row["registration_accepted"]) for row in selected),
            "window_status_counts": dict(
                sorted(Counter(str(row["production_window_status"]) for row in selected).items())
            ),
        }
    return {
        "rows": len(rows),
        "review_label_counts": dict(sorted(Counter(row["review_label"] for row in rows).items())),
        "valid_candidate_label_rows": len(valid),
        "valid_candidate_primary_accepted": sum(bool(row["primary_accepted"]) for row in valid),
        "valid_candidate_primary_yield": (
            sum(bool(row["primary_accepted"]) for row in valid) / len(valid) if valid else None
        ),
        "valid_candidate_registration_accepted": sum(
            bool(row["registration_accepted"]) for row in valid
        ),
        "valid_candidate_registration_yield": (
            sum(bool(row["registration_accepted"]) for row in valid) / len(valid)
            if valid
            else None
        ),
        "no_valid_through_24_rows": len(no_valid),
        "no_valid_through_24_primary_accepted": sum(
            bool(row["primary_accepted"]) for row in no_valid
        ),
        "primary_selected_before_first_human_valid_bucket": sum(
            row["diagnostic_contradiction"]
            == "primary_selected_before_first_human_valid_bucket"
            for row in rows
        ),
        "primary_selected_from_human_no_valid_through_24_pool": sum(
            row["diagnostic_contradiction"]
            == "primary_selected_from_human_no_valid_through_24_pool"
            for row in rows
        ),
        "accepted_primary_outside_reviewed_candidate_pool": sum(
            row["primary_accepted"] and row["selected_old_review_rank"] is None for row in rows
        ),
        "by_label": by_label,
        "interpretation": (
            "Matcher-feed labels identify the first valid rank bucket, not the exact valid photo. "
            "Yield is not precision; selected photos outside the reviewed pool are unadjudicated."
        ),
    }


def run(
    *,
    subject_snapshot_dir: Path,
    final_selections_path: Path,
    subject_outcomes_path: Path,
    calibration_rows_path: Path,
    matcher_feed_review_rows_path: Path,
    matcher_feed_input_manifest_path: Path,
    matcher_feed_decisions_path: Path,
    legacy_benchmark_rows_path: Path,
    output_dir: Path,
    review_seed: str = "stage6-evaluation-review-v1",
) -> dict[str, Any]:
    paths = {
        "subject_aliases": subject_snapshot_dir / "aliases.parquet",
        "final_selections": final_selections_path,
        "subject_outcomes": subject_outcomes_path,
        "calibration_rows": calibration_rows_path,
        "matcher_feed_review_rows": matcher_feed_review_rows_path,
        "matcher_feed_input_manifest": matcher_feed_input_manifest_path,
        "matcher_feed_decisions": matcher_feed_decisions_path,
        "legacy_benchmark_rows": legacy_benchmark_rows_path,
    }
    input_hashes = {name: sha256_file(path) for name, path in paths.items()}
    config = {"review_seed": review_seed}
    fingerprint = _request_fingerprint(input_hashes, config)
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    aliases = pq.read_table(paths["subject_aliases"]).to_pylist()
    selections_list = pq.read_table(final_selections_path).to_pylist()
    selections = {str(row["board_side_group_id"]): row for row in selections_list}
    outcomes = {
        str(row["normalized_subject_id"]): row
        for row in pq.read_table(subject_outcomes_path).to_pylist()
    }
    matcher_feed_review_rows = pq.read_table(matcher_feed_review_rows_path).to_pylist()
    matcher_feed_candidate_rows = pq.read_table(matcher_feed_input_manifest_path).to_pylist()
    matcher_feed_decision_rows = pq.read_table(matcher_feed_decisions_path).to_pylist()
    matcher_rows = _matcher_feed_rows(
        review_rows=matcher_feed_review_rows,
        review_candidates=matcher_feed_candidate_rows,
        decisions=_latest_decisions(matcher_feed_decisions_path),
        benchmark_rows=pq.read_table(legacy_benchmark_rows_path).to_pylist(),
        aliases=aliases,
        selections=selections,
        outcomes=outcomes,
    )
    calibration = _calibration_rows(
        pq.read_table(calibration_rows_path).to_pylist(), selections
    )
    review_rows = _review_sample(
        selections=selections_list,
        outcomes=outcomes,
        matcher_feed_rows=matcher_rows,
        calibration_rows=calibration,
        seed=review_seed,
    )
    review_inputs = _review_input_files(review_rows)

    invariant_checks = {
        "matcher_feed_decisions_complete": len(matcher_rows) == len(matcher_feed_review_rows),
        "matcher_feed_subjects_unique": len(
            {row["review_subject_id"] for row in matcher_rows}
        )
        == len(matcher_feed_review_rows),
        "production_subject_outcomes_unique": len(outcomes)
        == len(pq.read_table(subject_outcomes_path)),
        "production_selections_unique": len(selections) == len(selections_list),
        "review_ids_unique": len({row["review_id"] for row in review_rows}) == len(review_rows),
        "review_pairs_unique": len({row["pair_id"] for row in review_rows}) == len(review_rows),
    }
    if not all(invariant_checks.values()):
        raise ValueError(f"Stage 6 evaluation invariant failure: {invariant_checks}")

    matcher_summary = _matcher_feed_summary(matcher_rows)
    calibration_summary = _calibration_summary(calibration)
    known_negative_exact = sum(
        row["label_class"] == "negative_identity"
        and row["exact_calibration_photo_selected_accepted"]
        for row in calibration
    )
    summary = {
        "schema_version": VERSION,
        "evaluation_status": "pending_human_relation_review",
        "automated_invariants": invariant_checks,
        "matcher_feed": matcher_summary,
        "calibration": calibration_summary,
        "known_negative_exact_photos_selected_accepted": known_negative_exact,
        "review_plan": {
            "rows": len(review_rows),
            "unique_photos": len(review_inputs),
            "strata": dict(sorted(Counter(row["review_stratum"] for row in review_rows).items())),
            "decision_authority": "append-only review server decisions",
        },
        "promotion_gate": {
            "current_decision": "pending_review",
            "release_finalization_allowed": False,
            "stage7_pilot_allowed": False,
            "next_action": (
                "materialize review media, complete relation-level review, then issue an "
                "immutable promote_stage6_v1, tune_v2, or block decision"
            ),
            "reasons": [
                "matcher-feed bucket labels do not establish selected-relation precision",
                f"{known_negative_exact} known negative photos are exact accepted selections",
                "population and physical board-instance validity remain unreviewed",
            ],
        },
        "inputs": input_hashes,
        "request_fingerprint": fingerprint,
        "source_reads": False,
        "source_writes": False,
    }

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    output_paths = {
        "matcher_feed_evaluation.parquet": matcher_rows,
        "calibration_evaluation.parquet": calibration,
        "relation_review_plan.parquet": review_rows,
        "review_input_files.parquet": review_inputs,
        "frozen_matcher_feed_review_rows.parquet": matcher_feed_review_rows,
        "frozen_matcher_feed_candidate_rows.parquet": matcher_feed_candidate_rows,
        "frozen_matcher_feed_decisions.parquet": matcher_feed_decision_rows,
    }
    for name, rows in output_paths.items():
        _write_table(stage / name, rows)
    request = {
        "schema_version": "stage6-production-evaluation-request/v1",
        "implementation": VERSION,
        "inputs": input_hashes,
        "config": config,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    _write_json(stage / "summary.json", summary)
    report = "\n".join(
        [
            "# Stage 6 production evaluation gate",
            "",
            "**Decision: pending relation-level human review.** Stage 6 v1 remains immutable; release finalization is blocked.",
            "",
            f"- Matcher-feed subjects: {matcher_summary['rows']:,}; valid-candidate labels: {matcher_summary['valid_candidate_label_rows']:,}.",
            f"- PRIMARY accepted on valid-candidate labels: {matcher_summary['valid_candidate_primary_accepted']:,}/{matcher_summary['valid_candidate_label_rows']:,} ({matcher_summary['valid_candidate_primary_yield']:.1%}).",
            f"- Any registration accepted on valid-candidate labels: {matcher_summary['valid_candidate_registration_accepted']:,}/{matcher_summary['valid_candidate_label_rows']:,} ({matcher_summary['valid_candidate_registration_yield']:.1%}).",
            f"- Known negative exact photos selected as accepted: {known_negative_exact:,}.",
            f"- Frozen relation-review rows: {len(review_rows):,} across {len(review_inputs):,} exact manifested photos.",
            "",
            "The matcher-feed review identifies only the first valid rank bucket, so these yields are not selected-relation precision. Complete the frozen overlay review before promotion or Stage 7 scale-out.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    outputs = {
        name: sha256_file(stage / name)
        for name in [
            *output_paths,
            "request.json",
            "summary.json",
            "report.md",
        ]
    }
    success = {
        "schema_version": "stage6-production-evaluation-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject-snapshot-dir", type=Path, required=True)
    parser.add_argument("--final-selections", type=Path, required=True)
    parser.add_argument("--subject-outcomes", type=Path, required=True)
    parser.add_argument("--calibration-rows", type=Path, required=True)
    parser.add_argument("--matcher-feed-review-rows", type=Path, required=True)
    parser.add_argument("--matcher-feed-input-manifest", type=Path, required=True)
    parser.add_argument("--matcher-feed-decisions", type=Path, required=True)
    parser.add_argument("--legacy-benchmark-rows", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--review-seed", default="stage6-evaluation-review-v1")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                subject_snapshot_dir=args.subject_snapshot_dir,
                final_selections_path=args.final_selections,
                subject_outcomes_path=args.subject_outcomes,
                calibration_rows_path=args.calibration_rows,
                matcher_feed_review_rows_path=args.matcher_feed_review_rows,
                matcher_feed_input_manifest_path=args.matcher_feed_input_manifest,
                matcher_feed_decisions_path=args.matcher_feed_decisions,
                legacy_benchmark_rows_path=args.legacy_benchmark_rows,
                output_dir=args.output_dir,
                review_seed=args.review_seed,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
