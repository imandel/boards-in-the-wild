from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecad_match_bench.stage6_evaluation import run
from ecad_match_bench.stage6_evaluation_decision import run as run_decision
from ecad_match_bench.stage6_review_media import run as run_review_media


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _selection(subject: str, pair: str, photo: str, *, rank: int = 1) -> dict:
    object_id, side = subject.split(":")
    return {
        "pair_id": pair,
        "board_side_group_id": subject,
        "normalized_subject_id": subject,
        "normalized_object_id": object_id,
        "normalized_sha256": "n" * 64,
        "canonical_format": "kicad_pcb",
        "source_format": "eagle",
        "side": side,
        "selection_status": "accepted",
        "predicted_route": "PRIMARY",
        "predicted_label": "single_populated_matchable",
        "candidate_edge_source": "project_group_claim",
        "candidate_rank": rank,
        "matcher_batch_index": (rank - 1) // 8 + 1,
        "loma_roma_corner_delta": 0.01,
        "geometry_gate": True,
        "q75_inlier_count": 100,
        "loma_inlier_count": 90,
        "joint_source_coverage": 0.5,
        "q75_projected_area_ratio": 0.4,
        "q75_projected_in_frame_fraction": 1.0,
        "projective_distortion": 0.02,
        "joint_selection_reason": "identity_leader_retained",
        "q75_homography_json": "[[1,0,0],[0,1,0],[0,0,1]]",
        "render_path": f"/project/{pair}.png",
        "render_sha256": "r" * 64,
        "photo_file_location_id": photo,
        "photo_path": f"/source/{photo}.jpg",
        "source_snapshot_id": "snapshot",
        "logical_root_id": "legacy_test",
        "relative_path": f"photos/{photo}.jpg",
        "path_bytes_b64": "",
        "catalog_size_bytes": 123,
        "catalog_mtime_ns": 456,
    }


def test_stage6_evaluation_crosswalks_labels_and_freezes_review(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    _write(
        snapshot / "aliases.parquet",
        [
            {"normalized_object_id": "object1", "raw_content_sha256": "cad1"},
            {"normalized_object_id": "object2", "raw_content_sha256": "cad2"},
        ],
    )
    selections = _write(
        tmp_path / "selections.parquet",
        [
            _selection("object1:F", "pair1", "photo1"),
            _selection("object2:B", "pair2", "photo2"),
        ],
    )
    outcomes = _write(
        tmp_path / "outcomes.parquet",
        [
            {
                "normalized_subject_id": "object1:F",
                "window_status": "primary_accepted",
                "selection_status": "accepted",
            },
            {
                "normalized_subject_id": "object2:B",
                "window_status": "primary_accepted",
                "selection_status": "accepted",
            },
        ],
    )
    calibration = _write(
        tmp_path / "calibration.parquet",
        [
            {
                "calibration_source": "human",
                "label": "good",
                "label_class": "positive_identity",
                "normalized_subject_id": "object1:F",
                "photo_file_location_id": "photo1",
                "executed_in_unified_cap": True,
                "geometry_gate": True,
                "loma_roma_corner_delta": 0.01,
            },
            {
                "calibration_source": "human",
                "label": "wrong_side",
                "label_class": "negative_identity",
                "normalized_subject_id": "object2:B",
                "photo_file_location_id": "photo2",
                "executed_in_unified_cap": True,
                "geometry_gate": True,
                "loma_roma_corner_delta": 0.01,
            },
        ],
    )
    review_rows = _write(
        tmp_path / "review_rows.parquet",
        [
            {
                "subject_id": "review1",
                "group_id": "group1",
                "normalized_board_id": "old1",
                "side": "F",
            },
            {
                "subject_id": "review2",
                "group_id": "group2",
                "normalized_board_id": "old2",
                "side": "B",
            },
        ],
    )
    review_candidates = _write(
        tmp_path / "review_candidates.parquet",
        [
            {"group_id": "group1", "file_location_id": "photo1", "candidate_rank": 1},
            {"group_id": "group2", "file_location_id": "photo2", "candidate_rank": 1},
            {"group_id": "group2", "file_location_id": "photo3", "candidate_rank": 9},
        ],
    )
    decisions = _write(
        tmp_path / "decisions.parquet",
        [
            {
                "subject_id": "review1",
                "revision": 1,
                "label": "valid_in_ranks_1_8",
                "decision_id": "decision1",
            },
            {
                "subject_id": "review2",
                "revision": 1,
                "label": "valid_in_ranks_9_16",
                "decision_id": "decision2",
            },
        ],
    )
    benchmark = _write(
        tmp_path / "benchmark.parquet",
        [
            {"normalized_board_id": "old1", "cad_content_sha256": "cad1"},
            {"normalized_board_id": "old2", "cad_content_sha256": "cad2"},
        ],
    )
    output = tmp_path / "evaluation"
    success = run(
        subject_snapshot_dir=snapshot,
        final_selections_path=selections,
        subject_outcomes_path=outcomes,
        calibration_rows_path=calibration,
        matcher_feed_review_rows_path=review_rows,
        matcher_feed_input_manifest_path=review_candidates,
        matcher_feed_decisions_path=decisions,
        legacy_benchmark_rows_path=benchmark,
        output_dir=output,
    )
    assert success["schema_version"] == "stage6-production-evaluation-success/v1"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["evaluation_status"] == "pending_human_relation_review"
    assert summary["matcher_feed"]["valid_candidate_primary_accepted"] == 2
    assert summary["matcher_feed"]["primary_selected_before_first_human_valid_bucket"] == 1
    assert summary["known_negative_exact_photos_selected_accepted"] == 1
    assert summary["promotion_gate"]["release_finalization_allowed"] is False
    evaluated = pq.read_table(output / "matcher_feed_evaluation.parquet").to_pylist()
    assert len(evaluated) == 2
    assert evaluated[1]["diagnostic_contradiction"] == (
        "primary_selected_before_first_human_valid_bucket"
    )
    review = pq.read_table(output / "relation_review_plan.parquet").to_pylist()
    assert {row["pair_id"] for row in review} == {"pair1", "pair2"}
    assert all(row["review_stratum"] == "matcher_feed_accepted_registration" for row in review)
    frozen_inputs = pq.read_table(output / "review_input_files.parquet").to_pylist()
    assert {row["file_location_id"] for row in frozen_inputs} == {"photo1", "photo2"}
    assert {row["output_namespace"] for row in frozen_inputs} == {
        "stage6_relation_evaluation_media_v1"
    }

    assert (
        run(
            subject_snapshot_dir=snapshot,
            final_selections_path=selections,
            subject_outcomes_path=outcomes,
            calibration_rows_path=calibration,
            matcher_feed_review_rows_path=review_rows,
            matcher_feed_input_manifest_path=review_candidates,
            matcher_feed_decisions_path=decisions,
            legacy_benchmark_rows_path=benchmark,
            output_dir=output,
        )
        == success
    )
    with pytest.raises(ValueError, match="different request fingerprint"):
        run(
            subject_snapshot_dir=snapshot,
            final_selections_path=selections,
            subject_outcomes_path=outcomes,
            calibration_rows_path=calibration,
            matcher_feed_review_rows_path=review_rows,
            matcher_feed_input_manifest_path=review_candidates,
            matcher_feed_decisions_path=decisions,
            legacy_benchmark_rows_path=benchmark,
            output_dir=output,
            review_seed="different",
        )


def test_stage6_review_media_preflights_exact_manifest_and_is_idempotent(
    tmp_path: Path,
) -> None:
    import cv2
    import numpy as np

    from ecad_match_bench.benchmark_snapshot import sha256_file

    source_root = tmp_path / "source"
    photo_path = source_root / "photos" / "photo.jpg"
    photo_path.parent.mkdir(parents=True)
    render_path = tmp_path / "render.png"
    photo = np.full((80, 120, 3), (40, 100, 160), dtype=np.uint8)
    render = np.zeros((60, 90, 3), dtype=np.uint8)
    cv2.rectangle(render, (10, 10), (80, 50), (255, 255, 255), 2)
    assert cv2.imwrite(str(photo_path), photo)
    assert cv2.imwrite(str(render_path), render)
    photo_stat = photo_path.stat()

    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    _write(
        evaluation / "relation_review_plan.parquet",
        [
            {
                "review_id": "review1",
                "review_stratum": "accepted_primary_project_only",
                "pair_id": "pair1",
                "normalized_subject_id": "object1:F",
                "normalized_object_id": "object1",
                "normalized_sha256": "n" * 64,
                "canonical_format": "kicad_pcb",
                "side": "F",
                "selection_status": "accepted",
                "predicted_route": "PRIMARY",
                "predicted_label": "single_populated_matchable",
                "candidate_edge_source": "project_group_claim",
                "candidate_rank": 1,
                "matcher_batch_index": 1,
                "window_status": "primary_accepted",
                "loma_roma_corner_delta": 0.01,
                "geometry_gate": True,
                "q75_inlier_count": 100,
                "loma_inlier_count": 90,
                "joint_source_coverage": 0.5,
                "q75_projected_area_ratio": 0.4,
                "q75_projected_in_frame_fraction": 1.0,
                "projective_distortion": 0.02,
                "joint_selection_reason": "identity_leader_retained",
                "q75_homography_json": "[[1,0,0],[0,1,0],[0,0,1]]",
                "render_path": str(render_path),
                "render_sha256": sha256_file(render_path),
                "photo_file_location_id": "location1",
                "photo_path": str(photo_path),
                "source_snapshot_id": "snapshot",
                "logical_root_id": "legacy_test",
                "relative_path": "photos/photo.jpg",
                "path_bytes_b64": "",
                "catalog_size_bytes": photo_stat.st_size,
                "catalog_mtime_ns": photo_stat.st_mtime_ns,
                "matcher_feed_label": "",
                "matcher_feed_old_rank": None,
                "matcher_feed_diagnostic": "",
                "calibration_labels": [],
            }
        ],
    )
    _write(
        evaluation / "review_input_files.parquet",
        [
            {
                "file_location_id": "location1",
                "logical_root_id": "legacy_test",
                "relative_path": "photos/photo.jpg",
                "path_bytes_b64": "",
                "absolute_path_runtime": str(photo_path),
                "catalog_size_bytes": photo_stat.st_size,
                "catalog_mtime_ns": photo_stat.st_mtime_ns,
            }
        ],
    )
    (evaluation / "success.json").write_text("{}\n")

    output = tmp_path / "media"
    success = run_review_media(
        evaluation_dir=evaluation,
        source_roots={"legacy_test": source_root},
        output_dir=output,
    )
    assert success["schema_version"] == "stage6-relation-review-media-success/v1"
    assert (output / "media" / "review1.jpg").is_file()
    rows = pq.read_table(output / "review_rows.parquet").to_pylist()
    assert rows[0]["overview_uri"] == "media://stage6/media/review1.jpg"
    assert (
        run_review_media(
            evaluation_dir=evaluation,
            source_roots={"legacy_test": source_root},
            output_dir=output,
        )
        == success
    )


def test_stage6_decision_promotes_only_to_pilot_after_complete_review(
    tmp_path: Path,
) -> None:
    selections_path = _write(
        tmp_path / "selections.parquet",
        [
            _selection("object1:F", "pair1", "photo1"),
            _selection("object2:B", "pair2", "photo2"),
        ],
    )
    review_media = tmp_path / "review_media"
    _write(
        review_media / "review_rows.parquet",
        [
            {
                "review_id": "review1",
                "pair_id": "pair1",
                "review_stratum": "accepted_primary_project_only",
                "selection_status": "accepted",
                "predicted_route": "PRIMARY",
            },
            {
                "review_id": "review2",
                "pair_id": "pair2",
                "review_stratum": "accepted_primary_project_only",
                "selection_status": "accepted",
                "predicted_route": "PRIMARY",
            },
        ],
    )
    (review_media / "success.json").write_text("{}\n")
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "success.json").write_text("{}\n")
    (evaluation / "summary.json").write_text("{}\n")
    decisions = _write(
        tmp_path / "complete_decisions.parquet",
        [
            {
                "subject_id": "review1",
                "revision": 1,
                "decision_id": "decision1",
                "label": "correct_populated_board_instance",
                "conflict_status": "none",
                "comment": None,
            },
            {
                "subject_id": "review2",
                "revision": 1,
                "decision_id": "decision2",
                "label": "correct_identity_bare_or_unpopulated",
                "conflict_status": "none",
                "comment": None,
            },
        ],
    )
    output = tmp_path / "decision"
    success = run_decision(
        evaluation_dir=evaluation,
        review_media_dir=review_media,
        final_selections_path=selections_path,
        decisions_path=decisions,
        output_dir=output,
    )
    assert success["schema_version"] == "stage6-production-evaluation-decision-success/v1"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["decision"] == "promote_stage6_v1_to_stage7_pilot"
    assert summary["accepted_primary"]["registration_identity_valid"] == 2
    assert summary["accepted_primary"]["populated_instance_valid"] == 1
    assert summary["stage7_pilot_allowed"] is True
    assert summary["release_finalization_allowed"] is False
    assert (
        run_decision(
            evaluation_dir=evaluation,
            review_media_dir=review_media,
            final_selections_path=selections_path,
            decisions_path=decisions,
            output_dir=output,
        )
        == success
    )
