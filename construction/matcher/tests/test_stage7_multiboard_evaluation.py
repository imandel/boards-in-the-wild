from __future__ import annotations

from ecad_match_bench.stage7_multiboard_evaluation import _review_spec, _select_candidates


def _rows(index: int, label: str, *, delta: float = 0.01, relation_count: int = 1):
    pair_id = f"pair-{index}"
    cluster_id = f"cluster-{index}"
    return (
        {
            "pair_id": pair_id,
            "predicted_route": "PRIMARY",
            "predicted_label": label,
            "loma_roma_corner_delta": delta,
        },
        {
            "stage7_instance_cluster_id": cluster_id,
            "relation_count": relation_count,
            "content_media_sha256_768_hint": f"visual-{index}",
        },
        {"pair_id": pair_id, "stage7_instance_cluster_id": cluster_id},
        {"pair_id": pair_id, "source_format": "eagle"},
    )


def test_selects_complete_marginal_multiboard_policy_cohort() -> None:
    raw = [
        _rows(1, "multiple_populated_matchable"),
        _rows(2, "mixed_populated_and_nonprimary"),
        _rows(3, "single_populated_matchable"),
        _rows(4, "multiple_populated_matchable", delta=0.03),
        _rows(5, "mixed_populated_and_nonprimary", relation_count=2),
    ]
    tables = [[], [], [], []]
    for group in raw:
        for table, row in zip(tables, group, strict=True):
            table.append(row)
    selected = _select_candidates(*tables)
    assert [row["pair_id"] for row in selected] == ["pair-1", "pair-2"]
    assert {row["predicted_label"] for row in selected} == {
        "multiple_populated_matchable",
        "mixed_populated_and_nonprimary",
    }
    assert all(row["source_format"] == "eagle" for row in selected)


def test_review_spec_hides_model_metadata_and_preserves_endpoint_labels() -> None:
    spec = _review_spec()
    assert spec["task"]["id"] == "stage7_multiboard_candidate_evaluation_v1"
    assert spec["metadata"] == []
    labels = {row["value"] for row in spec["labels"]}
    assert "correct_populated_board_instance" in labels
    assert "wrong_board_or_revision" in labels
    assert "bad_homography" in labels
