from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import ecad_match_bench.stage7_agreement_sensitivity as module

RAW_LABELS = (
    "correct_populated_board_instance",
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


def _adjudication_root(root: Path, subjects: list[str]) -> Path:
    root.mkdir()
    events = [
        {
            "schema_version": "review-decision/v1",
            "decision_id": f"decision-{index}",
            "reviewer_id": "adjudicator",
            "created_at": f"2026-07-25T00:00:{index:02d}.000000Z",
            "task_id": module.ADJUDICATION_TASK_ID,
            "subject_id": subject,
            "label": module.STRICT_GOOD,
            "revision": 1,
            "base_revision": 0,
            "comment": None,
            "conflict_status": "none",
            "conflict_with": [],
            "supersedes_decision_id": None,
            "resolves_decision_ids": [],
        }
        for index, subject in enumerate(subjects, 1)
    ]
    (root / "decisions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in events), encoding="utf-8"
    )
    pq.write_table(pa.Table.from_pylist(events), root / "decisions.parquet")
    _write_json(
        root / "session.json",
        {"task_id": module.ADJUDICATION_TASK_ID, "subjects": subjects},
    )
    _write_json(
        root / "status.json",
        {
            "task_id": module.ADJUDICATION_TASK_ID,
            "labeled": len(subjects),
            "unresolved": 0,
            "by_label": dict(Counter(event["label"] for event in events)),
            "updated_at": "2026-07-25T00:01:00.000000Z",
        },
    )
    return root


def test_sensitivity_freezes_adjudication_and_builds_requested_cohorts(
    tmp_path: Path, monkeypatch
) -> None:
    good = module.STRICT_GOOD
    bare = "correct_identity_bare_or_unpopulated"
    joined = []
    definitions = [
        ("F", (good, good, good)),
        ("F", (good, bare, good)),
        ("F", (good, good, good)),
        ("F", (bare, bare, bare)),
        ("B", (good, bare, good)),
        ("B", (good, bare, bare)),
        ("B", (good, good, good)),
        ("B", (good, good, bare)),
    ]
    for index, (side, labels) in enumerate(definitions, 1):
        joined.append(
            {
                "review_id": f"review-{index}",
                "pair_id": f"pair-{index}",
                "normalized_subject_id": f"object-{index}:{side}",
                "source_format": "eagle" if index % 2 else "kicad",
                "side": side,
                "reviewer_1_label": labels[0],
                "reviewer_2_label": labels[1],
                "reviewer_3_label": labels[2],
            }
        )
    joined_path = tmp_path / "joined.parquet"
    pq.write_table(pa.Table.from_pylist(joined), joined_path)
    context_path = tmp_path / "context.parquet"
    pq.write_table(
        pa.Table.from_pylist([{"review_id": "review-5"}, {"review_id": "review-6"}]),
        context_path,
    )
    agreement_summary = tmp_path / "agreement-summary.json"
    _write_json(
        agreement_summary,
        {
            "agreement": {
                "primary_endpoint_binary": {
                    "multi_rater": {
                        "mean_pairwise_observed_agreement": 0.8,
                        "fleiss_kappa": 0.2,
                        "gwet_ac1": 0.7,
                        "krippendorff_alpha_nominal": 0.2,
                        "unanimous_fraction": 0.75,
                    }
                }
            }
        },
    )
    backside_success = tmp_path / "backside-success.json"
    backside_success.write_text("{}\n", encoding="utf-8")
    review_spec = tmp_path / "review-spec.json"
    _write_json(
        review_spec,
        {
            "spec_id": "stage7-paper-evaluation-v1",
            "labels": [{"value": label} for label in RAW_LABELS],
        },
    )
    decisions = _adjudication_root(tmp_path / "decisions", ["review-5", "review-6"])
    monkeypatch.setattr(module, "EXPECTED_ADJUDICATION_SUBJECTS", 2)
    monkeypatch.setattr(module, "EXPECTED_TOTAL_SUBJECTS", 8)
    monkeypatch.setattr(
        module,
        "EXPECTED_COHORT_COUNTS",
        {
            "front_only": 4,
            "exclude_backside_population_disagreements": 6,
            "back_without_population_disagreements": 2,
        },
    )
    output = tmp_path / "output"
    kwargs = {
        "joined_decisions_path": joined_path,
        "agreement_summary_path": agreement_summary,
        "backside_context_path": context_path,
        "backside_success_path": backside_success,
        "review_spec_path": review_spec,
        "adjudication_decisions_root": decisions,
        "output_dir": output,
        "code_revision": "a" * 40,
        "bootstrap_replicates": 100,
    }
    first = module.run(**kwargs)
    assert first["adjudicated_subjects"] == 2
    assert first["cohorts"] == {
        "front_only": 4,
        "exclude_backside_population_disagreements": 6,
        "back_without_population_disagreements": 2,
    }
    adjudicated = pq.read_table(output / "backside_adjudication_final.parquet").to_pylist()
    assert {row["label"] for row in adjudicated} == {good}
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["interpretation"]["sensitivity_status"] == "post_hoc_diagnostic"
    assert summary["cohorts"]["front_only"]["subjects"] == 4
    assert (output / "raw_adjudication" / "decisions.jsonl").read_bytes() == (
        decisions / "decisions.jsonl"
    ).read_bytes()
    assert module.run(**kwargs) == first
