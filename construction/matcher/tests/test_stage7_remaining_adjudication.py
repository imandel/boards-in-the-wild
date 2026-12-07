from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import ecad_match_bench.stage7_remaining_adjudication as module


def test_remaining_queue_excludes_completed_cohort_and_hides_votes(
    tmp_path: Path, monkeypatch
) -> None:
    good = module.STRICT_GOOD
    bare = module.BARE
    wrong = "wrong_board_or_revision"
    no_board = "no_visible_candidate_board"
    definitions = [
        ("F", (good, bare, good), False),
        ("F", (good, wrong, good), False),
        ("B", (no_board, wrong, wrong), False),
        ("B", (good, bare, good), False),
        ("F", (good, good, good), True),
    ]
    joined = []
    candidates = []
    for index, (side, labels, unanimous) in enumerate(definitions, 1):
        review_id = f"review-{index}"
        joined.append(
            {
                "review_id": review_id,
                "pair_id": f"pair-{index}",
                "normalized_subject_id": f"object-{index}:{side}",
                "source_format": "eagle" if index % 2 else "kicad",
                "side": side,
                "raw_unanimous": unanimous,
                "reviewer_1_label": labels[0],
                "reviewer_2_label": labels[1],
                "reviewer_3_label": labels[2],
            }
        )
        candidates.append(
            {
                "review_id": review_id,
                "overview_uri": f"media://evaluation/{review_id}.jpg",
                "overview_sha256": str(index) * 64,
            }
        )
    joined_path = tmp_path / "joined.parquet"
    candidates_path = tmp_path / "candidates.parquet"
    context_path = tmp_path / "completed-context.parquet"
    pq.write_table(pa.Table.from_pylist(joined), joined_path)
    pq.write_table(pa.Table.from_pylist(candidates), candidates_path)
    pq.write_table(pa.Table.from_pylist([{"review_id": "review-4"}]), context_path)
    agreement_success = tmp_path / "agreement-success.json"
    sensitivity_success = tmp_path / "sensitivity-success.json"
    evaluation_success = tmp_path / "evaluation-success.json"
    for path in (agreement_success, sensitivity_success, evaluation_success):
        path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(module, "EXPECTED_SUBJECTS", 3)
    monkeypatch.setattr(module, "EXPECTED_BINARY_DISAGREEMENTS", 2)
    output = tmp_path / "output"
    kwargs = {
        "joined_decisions_path": joined_path,
        "agreement_success_path": agreement_success,
        "completed_backside_context_path": context_path,
        "completed_backside_sensitivity_success_path": sensitivity_success,
        "evaluation_candidates_path": candidates_path,
        "evaluation_success_path": evaluation_success,
        "output_dir": output,
        "code_revision": "a" * 40,
    }
    first = module.run(**kwargs)
    assert first["subjects"] == 3
    assert first["binary_endpoint_disagreements"] == 2
    assignment = pq.read_table(output / "review_assignment.parquet").to_pylist()
    assert {row["review_id"] for row in assignment} == {
        "review-1",
        "review-2",
        "review-3",
    }
    assert all(
        set(row) == {"review_id", "overview_uri", "review_status", "review_order"}
        for row in assignment
    )
    context = pq.read_table(output / "coordinator_context.parquet").to_pylist()
    categories = {row["disagreement_category"] for row in context}
    assert categories == {
        "population_good_vs_bare",
        "identity_good_vs_wrong_board_or_revision",
        "failure_subtype_no_visible_vs_wrong_revision",
    }
    spec = json.loads((output / "review_spec.json").read_text(encoding="utf-8"))
    assert spec["task"]["id"] == module.TASK_ID
    assert module.run(**kwargs) == first
