from __future__ import annotations

import pytest

from ecad_match_bench.stage7_accepted_mappings import compose_rows, final_decisions


def _candidate(index: int) -> dict[str, object]:
    return {
        "relation_id": f"relation_{index}",
        "pair_id": f"pair_{index}",
        "normalized_object_id": f"object_{index}",
        "photo_file_location_id": f"photo_{index}",
    }


def _crosswalk(index: int) -> dict[str, object]:
    return {
        "relation_id": f"relation_{index}",
        "stage7_instance_cluster_id": f"cluster_{index}",
        "candidate_polygon_json": "[[0,0],[1,0],[1,1],[0,1]]",
        "source_format": "eagle",
    }


def _decision(
    subject: str, label: str, revision: int = 1, decision_id: str | None = None
) -> dict[str, object]:
    return {
        "subject_id": subject,
        "label": label,
        "revision": revision,
        "decision_id": decision_id or f"decision_{subject}_{revision}",
        "conflict_status": "none",
    }


def test_final_decisions_select_highest_revision() -> None:
    rows = [
        _decision("review_1", "wrong_side", revision=1),
        _decision("review_1", "correct_populated_board_instance", revision=2),
    ]
    assert final_decisions(rows)["review_1"]["label"] == (
        "correct_populated_board_instance"
    )


def test_final_decisions_reject_open_conflict() -> None:
    row = _decision("review_1", "correct_populated_board_instance")
    row["conflict_status"] = "open"
    with pytest.raises(ValueError, match="open final decision conflict"):
        final_decisions([row])


def test_compose_rows_preserves_base_promotions_and_failures() -> None:
    candidates = [_candidate(index) for index in range(4)]
    crosswalk = [_crosswalk(index) for index in range(4)]
    metrics = [
        {
            "normalized_object_id": f"object_{index}",
            "source_format": "Eagle",
            "source_group": "SparkFun",
        }
        for index in range(4)
    ]
    base = [
        {
            "relation_id": f"relation_{index}",
            "paper_policy_id": "primary-single-populated-delta002-singleton/v1",
        }
        for index in range(2)
    ]
    multiboard = [
        {"review_id": "review_2", "relation_id": "relation_2"},
        {"review_id": "review_3", "relation_id": "relation_3"},
    ]
    decisions = [
        _decision("review_2", "correct_populated_board_instance"),
        _decision("review_3", "bad_homography"),
    ]
    accepted, nonpromoted, counts = compose_rows(
        base_members=base,
        candidates=candidates,
        crosswalk=crosswalk,
        multiboard_candidates=multiboard,
        decisions=decisions,
        design_metrics=metrics,
        expected_base=2,
        expected_promoted=1,
        expected_nonpromoted=1,
    )
    assert [row["relation_id"] for row in accepted] == [
        "relation_0",
        "relation_1",
        "relation_2",
    ]
    assert accepted[0]["acceptance_cohort"] == "base_policy_v1"
    assert accepted[2]["direct_decision_label"] == (
        "correct_populated_board_instance"
    )
    assert [row["direct_decision_label"] for row in nonpromoted] == [
        "bad_homography"
    ]
    assert counts == {
        "accepted_mappings": 3,
        "base_policy_mappings": 2,
        "direct_review_promotions": 1,
        "reviewed_nonpromoted_mappings": 1,
        "accepted_photo_locations": 3,
        "accepted_normalized_objects": 3,
        "accepted_spatial_clusters": 3,
        "accepted_source_groups": 1,
        "accepted_formats": {"Eagle": 3},
        "direct_review_label_counts": {
            "bad_homography": 1,
            "correct_populated_board_instance": 1,
        },
    }
