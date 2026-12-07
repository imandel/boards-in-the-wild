from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import ecad_match_bench.stage7_backside_adjudication as module


def test_backside_adjudication_selects_only_good_bare_disagreements_and_is_noop(
    tmp_path: Path, monkeypatch
) -> None:
    good = module.STRICT_GOOD
    bare = module.BARE
    joined = [
        {
            "review_id": "review-1",
            "pair_id": "pair-1",
            "normalized_subject_id": "object-1:B",
            "source_format": "eagle",
            "side": "B",
            "reviewer_1_label": good,
            "reviewer_2_label": bare,
            "reviewer_3_label": good,
        },
        {
            "review_id": "review-2",
            "pair_id": "pair-2",
            "normalized_subject_id": "object-2:B",
            "source_format": "kicad",
            "side": "B",
            "reviewer_1_label": good,
            "reviewer_2_label": good,
            "reviewer_3_label": bare,
        },
        {
            "review_id": "review-3",
            "pair_id": "pair-3",
            "normalized_subject_id": "object-3:B",
            "source_format": "kicad",
            "side": "B",
            "reviewer_1_label": good,
            "reviewer_2_label": good,
            "reviewer_3_label": good,
        },
        {
            "review_id": "review-4",
            "pair_id": "pair-4",
            "normalized_subject_id": "object-4:F",
            "source_format": "eagle",
            "side": "F",
            "reviewer_1_label": good,
            "reviewer_2_label": bare,
            "reviewer_3_label": good,
        },
    ]
    candidates = [
        {
            "review_id": f"review-{index}",
            "overview_uri": f"media://evaluation/media/review-{index}.jpg",
            "overview_sha256": str(index) * 64,
        }
        for index in range(1, 5)
    ]
    joined_path = tmp_path / "joined.parquet"
    candidates_path = tmp_path / "candidates.parquet"
    pq.write_table(pa.Table.from_pylist(joined), joined_path)
    pq.write_table(pa.Table.from_pylist(candidates), candidates_path)
    agreement_success = tmp_path / "agreement-success.json"
    evaluation_success = tmp_path / "evaluation-success.json"
    agreement_success.write_text("{}\n", encoding="utf-8")
    evaluation_success.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(module, "EXPECTED_SUBJECTS", 2)
    output = tmp_path / "output"
    kwargs = {
        "joined_decisions_path": joined_path,
        "agreement_success_path": agreement_success,
        "evaluation_candidates_path": candidates_path,
        "evaluation_success_path": evaluation_success,
        "output_dir": output,
        "code_revision": "a" * 40,
    }
    first = module.run(**kwargs)
    assert first["subjects"] == 2
    assignment = pq.read_table(output / "review_assignment.parquet").to_pylist()
    assert {row["review_id"] for row in assignment} == {"review-1", "review-2"}
    assert all(
        set(row) == {"review_id", "overview_uri", "review_status", "review_order"}
        for row in assignment
    )
    context = pq.read_table(output / "coordinator_context.parquet").to_pylist()
    assert {row["reviewer_2_label"] for row in context} == {good, bare}
    spec = json.loads((output / "review_spec.json").read_text(encoding="utf-8"))
    assert spec["task"]["id"] == module.TASK_ID
    assert "physical board instance as a whole" in (
        output / "review_guidelines.md"
    ).read_text(encoding="utf-8")
    assert module.run(**kwargs) == first
