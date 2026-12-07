from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from ecad_corpus.review.decisions import DecisionLog, DecisionRecord, compact_to_parquet

import ecad_match_bench.stage7_final_adjudication as module

RAW_LABELS = (
    module.STRICT_GOOD,
    "correct_identity_bare_or_unpopulated",
    "correct_identity_render_or_ecad_image",
    "correct_registration_population_unclear",
    "wrong_side",
    "wrong_board_or_revision",
    "bad_homography",
    "no_visible_candidate_board",
    "unclear",
)


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _authority(root: Path, task_id: str, labels: dict[str, str]) -> Path:
    root.mkdir()
    log = DecisionLog(root / "decisions.jsonl")
    for index, (subject, label) in enumerate(sorted(labels.items()), 1):
        log.append(
            DecisionRecord(
                decision_id=f"decision-{task_id}-{index}",
                reviewer_id="adjudicator",
                created_at=f"2026-07-25T00:00:{index:02d}.000000Z",
                task_id=task_id,
                subject_id=subject,
                label=label,
                revision=1,
                base_revision=0,
            )
        )
    compact_to_parquet(root / "decisions.jsonl", root / "decisions.parquet")
    _write_json(root / "session.json", {"task_id": task_id, "subjects": sorted(labels)})
    _write_json(
        root / "status.json",
        {
            "task_id": task_id,
            "labeled": len(labels),
            "unresolved": 0,
            "by_label": dict(Counter(labels.values())),
        },
    )
    return root


def test_final_adjudication_partitions_disagreements_and_estimates_precision(
    tmp_path: Path, monkeypatch
) -> None:
    good = module.STRICT_GOOD
    bare = "correct_identity_bare_or_unpopulated"
    wrong = "wrong_board_or_revision"
    definitions = [
        ("F", (good, good, good), True),
        ("B", (wrong, wrong, wrong), True),
        ("F", (good, bare, good), False),
        ("B", (good, bare, bare), False),
        ("F", (good, wrong, good), False),
        ("B", (good, bare, good), False),
    ]
    joined = []
    for index, (side, labels, unanimous) in enumerate(definitions, 1):
        joined.append(
            {
                "review_id": f"review-{index}",
                "pair_id": f"pair-{index}",
                "normalized_subject_id": f"object-{index}:{side}",
                "source_format": "eagle",
                "side": side,
                "raw_unanimous": unanimous,
                "reviewer_1_label": labels[0],
                "reviewer_2_label": labels[1],
                "reviewer_3_label": labels[2],
            }
        )
    joined_path = tmp_path / "joined.parquet"
    pq.write_table(pa.Table.from_pylist(joined), joined_path)
    frame_path = tmp_path / "frame.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"source_format": "eagle", "side": side}
                for side in ("F", "F", "F", "F", "B", "B", "B", "B")
            ]
        ),
        frame_path,
    )
    focused_context = tmp_path / "focused-context.parquet"
    remaining_context = tmp_path / "remaining-context.parquet"
    pq.write_table(
        pa.Table.from_pylist([{"review_id": "review-3"}, {"review_id": "review-4"}]),
        focused_context,
    )
    pq.write_table(
        pa.Table.from_pylist([{"review_id": "review-5"}, {"review_id": "review-6"}]),
        remaining_context,
    )
    focused = _authority(
        tmp_path / "focused",
        module.FOCUSED_TASK_ID,
        {"review-3": good, "review-4": good},
    )
    remaining = _authority(
        tmp_path / "remaining",
        module.REMAINING_TASK_ID,
        {"review-5": good, "review-6": bare},
    )
    retry_receipt = tmp_path / "retry.json"
    _write_json(
        retry_receipt,
        {
            "retry_authority": {
                "uri": "ecad-corpus://reviews/stage7_paper_remaining_adjudication_retry_v1/decisions"
            }
        },
    )
    review_spec = tmp_path / "spec.json"
    _write_json(review_spec, {"labels": [{"value": label} for label in RAW_LABELS]})
    agreement_success = tmp_path / "agreement-success.json"
    evaluation_success = tmp_path / "evaluation-success.json"
    agreement_success.write_text("{}\n", encoding="utf-8")
    evaluation_success.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(module, "EXPECTED_SUBJECTS", 6)
    monkeypatch.setattr(module, "EXPECTED_RAW_DISAGREEMENTS", 4)
    monkeypatch.setattr(module, "EXPECTED_FOCUSED_SUBJECTS", 2)
    monkeypatch.setattr(module, "EXPECTED_REMAINING_SUBJECTS", 2)
    output = tmp_path / "output"
    kwargs = {
        "joined_decisions_path": joined_path,
        "agreement_success_path": agreement_success,
        "sampling_frame_path": frame_path,
        "evaluation_success_path": evaluation_success,
        "focused_context_path": focused_context,
        "focused_decisions_root": focused,
        "remaining_context_path": remaining_context,
        "remaining_decisions_root": remaining,
        "retry_receipt_path": retry_receipt,
        "review_spec_path": review_spec,
        "output_dir": output,
        "code_revision": "a" * 40,
        "bootstrap_replicates": 100,
    }
    first = module.run(**kwargs)
    assert first["sample_strict_good"] == 4
    assert first["sample_total"] == 6
    final = pq.read_table(output / "final_adjudicated_labels.parquet").to_pylist()
    assert Counter(row["final_label"] for row in final) == Counter({good: 4, wrong: 1, bare: 1})
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["raw_unanimous_subjects"] == 2
    assert summary["adjudicated_subjects"] == 4
    assert summary["precision"]["overall:all"]["sampling_frame_size"] == 8
    assert (output / "remaining_adjudication_raw" / "decisions.jsonl").read_bytes() == (
        remaining / "decisions.jsonl"
    ).read_bytes()
    assert module.run(**kwargs) == first
