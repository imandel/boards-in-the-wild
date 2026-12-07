from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecad_match_bench.stage7_paper_agreement import (
    STRICT_GOOD,
    _cohen_kappa,
    _gwet_ac1_pair,
    _multi_rater_metrics,
    run,
)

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


def _review_root(
    root: Path, reviewer_id: str, subjects: list[str], labels: list[str]
) -> Path:
    root.mkdir(parents=True)
    events = []
    for index, (subject, label) in enumerate(zip(subjects, labels, strict=True), 1):
        events.append(
            {
                "schema_version": "review-decision/v1",
                "decision_id": f"{reviewer_id}-decision-{index}",
                "reviewer_id": reviewer_id,
                "created_at": f"2026-07-24T00:{index // 60:02d}:{index % 60:02d}.000000Z",
                "task_id": "stage7_paper_evaluation_v1",
                "subject_id": subject,
                "label": label,
                "revision": 1,
                "base_revision": 0,
                "comment": None,
                "conflict_status": "none",
                "conflict_with": [],
                "supersedes_decision_id": None,
                "resolves_decision_ids": [],
            }
        )
    root.joinpath("decisions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in events), encoding="utf-8"
    )
    pq.write_table(pa.Table.from_pylist(events), root / "decisions.parquet")
    _write_json(
        root / "session.json",
        {
            "schema_version": "review-server/v1",
            "reviewer_id": reviewer_id,
            "spec_id": "stage7-paper-evaluation-v1",
            "task_id": "stage7_paper_evaluation_v1",
            "subjects": subjects,
        },
    )
    counts = Counter(labels)
    _write_json(
        root / "status.json",
        {
            "schema_version": "review-server/v1",
            "spec_id": "stage7-paper-evaluation-v1",
            "task_id": "stage7_paper_evaluation_v1",
            "total": len(subjects),
            "labeled": len(subjects),
            "unresolved": 0,
            "by_label": dict(counts),
            "updated_at": "2026-07-24T01:00:00.000000Z",
        },
    )
    return root


def test_agreement_formulas_handle_perfect_and_prevalence_skewed_ratings() -> None:
    categories = ("good", "fail")
    perfect = ["good", "good", "fail", "good"]
    assert _cohen_kappa(perfect, perfect, categories)["estimate"] == pytest.approx(1.0)
    assert _gwet_ac1_pair(perfect, perfect, categories)["estimate"] == pytest.approx(1.0)
    multi = _multi_rater_metrics([[label, label, label] for label in perfect], categories)
    assert multi["fleiss_kappa"] == pytest.approx(1.0)
    assert multi["gwet_ac1"] == pytest.approx(1.0)
    assert multi["krippendorff_alpha_nominal"] == pytest.approx(1.0)

    first = ["good"] * 98 + ["fail"] * 2
    second = ["good"] * 90 + ["fail"] * 10
    observed = _cohen_kappa(first, second, categories)
    ac1 = _gwet_ac1_pair(first, second, categories)
    assert observed["observed_agreement"] == pytest.approx(0.92)
    assert ac1["estimate"] > observed["estimate"]


def test_three_completed_logs_are_frozen_analyzed_and_exact_noop(tmp_path: Path) -> None:
    formats = ("eagle", "hw_altium", "kicad", "hw_allegro")
    candidates = []
    frame = []
    strata_indices: dict[tuple[str, str], list[int]] = {}
    index = 0
    for source_format in formats:
        for side, count in (("F", 100), ("B", 50)):
            indices = []
            for _ in range(count):
                review_id = f"review-{index:04d}"
                pair_id = f"pair-{index:04d}"
                candidates.append(
                    {
                        "review_id": review_id,
                        "pair_id": pair_id,
                        "normalized_subject_id": f"object-{index}:{side}",
                        "source_format": source_format,
                        "side": side,
                    }
                )
                frame.append(
                    {
                        "pair_id": pair_id,
                        "source_format": source_format,
                        "side": side,
                        "stratum_size": count,
                        "stratum_quota": count,
                        "inclusion_probability": 1.0,
                        "selected": True,
                    }
                )
                indices.append(index)
                index += 1
            strata_indices[(source_format, side)] = indices
    assert index == 600
    subjects = [row["review_id"] for row in candidates]
    labels_1 = [STRICT_GOOD] * 600
    labels_2 = [STRICT_GOOD] * 600
    labels_3 = [STRICT_GOOD] * 600
    for indices in strata_indices.values():
        labels_2[indices[-1]] = "correct_identity_bare_or_unpopulated"
        labels_3[indices[0]] = "correct_identity_bare_or_unpopulated"

    candidates_path = tmp_path / "evaluation_candidates.parquet"
    frame_path = tmp_path / "sampling_frame.parquet"
    pq.write_table(pa.Table.from_pylist(candidates), candidates_path)
    pq.write_table(pa.Table.from_pylist(frame), frame_path)
    evaluation_success = tmp_path / "evaluation_success.json"
    extension_success = tmp_path / "extension_success.json"
    evaluation_success.write_text("{}\n", encoding="utf-8")
    extension_success.write_text("{}\n", encoding="utf-8")
    spec_path = tmp_path / "review_spec.json"
    _write_json(
        spec_path,
        {
            "spec_id": "stage7-paper-evaluation-v1",
            "labels": [{"value": label} for label in RAW_LABELS],
        },
    )
    reviewer_roots = {
        "reviewer_1": _review_root(tmp_path / "r1", "r1", subjects, labels_1),
        "reviewer_2": _review_root(tmp_path / "r2", "r2", subjects, labels_2),
        "reviewer_3": _review_root(tmp_path / "r3", "r3", subjects, labels_3),
    }
    output = tmp_path / "agreement"
    kwargs = {
        "evaluation_candidates_path": candidates_path,
        "sampling_frame_path": frame_path,
        "evaluation_success_path": evaluation_success,
        "reviewer_extension_success_path": extension_success,
        "review_spec_path": spec_path,
        "reviewer_roots": reviewer_roots,
        "output_dir": output,
        "code_revision": "a" * 40,
        "bootstrap_replicates": 100,
    }
    first = run(**kwargs)
    assert first["reviewers"] == 3
    assert first["subjects_per_reviewer"] == 600
    assert first["raw_disagreement_subjects"] == 16
    assert first["primary_endpoint_disagreement_subjects"] == 16
    assert pq.read_table(output / "joined_final_decisions.parquet").num_rows == 600
    assert pq.read_table(output / "raw_disagreements.parquet").num_rows == 16
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["primary_endpoint_vote_summary"]["all_three_strict_good"] == 584
    assert summary["primary_endpoint_vote_summary"]["at_least_two_strict_good"] == 600
    assert summary["interpretation"]["status"] == "pre_adjudication_only"
    assert (
        output / "raw_decisions" / "reviewer_2" / "decisions.jsonl"
    ).read_bytes() == (reviewer_roots["reviewer_2"] / "decisions.jsonl").read_bytes()
    assert run(**kwargs) == first
