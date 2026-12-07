"""Build the final adjudication queue for remaining Stage 7 review disagreements."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.stage7_backside_adjudication import BARE, STRICT_GOOD, _review_spec

VERSION = "stage7-remaining-adjudication/v1"
TASK_ID = "stage7_paper_remaining_adjudication_v1"
SPEC_ID = "stage7-paper-remaining-adjudication-v1"
SEED = "stage7-paper-remaining-adjudication-v1"
EXPECTED_SUBJECTS = 48
EXPECTED_BINARY_DISAGREEMENTS = 47

LABEL_SHORT = {
    STRICT_GOOD: "good",
    BARE: "bare",
    "correct_identity_render_or_ecad_image": "render",
    "correct_registration_population_unclear": "population_unclear",
    "wrong_side": "wrong_side",
    "wrong_board_or_revision": "wrong_board_or_revision",
    "bad_homography": "bad_homography",
    "no_visible_candidate_board": "no_visible_candidate_board",
    "unclear": "unclear",
}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _remaining_review_spec() -> dict[str, Any]:
    spec = _review_spec()
    spec["spec_id"] = SPEC_ID
    spec["task"] = {
        "id": TASK_ID,
        "title": "Final Stage 7 correspondence adjudication",
        "subject_type": "photo_region_cad_correspondence",
    }
    spec["labels"][0]["title"] = (
        "Correct populated physical board; judge the whole board, not one face's density"
    )
    return spec


def _guidelines() -> str:
    return """# Final Stage 7 disagreement adjudication guidelines

## Scope

This queue contains the 48 raw-label disagreements left after the focused back-side population
adjudication. Prior reviewer votes, source, format, route, and matcher scores are hidden from the
interface. Forty-seven items can change the strict populated-instance endpoint; one is already a
conservative failure but needs a failure subtype.

## Population rule

Judge the **physical board instance as a whole**, not component density on only the requested face.
A sparse face is not automatically bare. Use:

- **g — correct populated physical board** when identity, side, and registration are usable and the
  photograph affirmatively shows an assembled/populated physical board overall;
- **b — clearly bare/unassembled** only when the physical instance itself is visibly unassembled or
  materially unpopulated;
- **p — population unclear** when the correspondence is correct but the photograph does not provide
  enough evidence about whole-board population.

Do not infer population merely from how a product normally ships.

## Identity and geometry precedence

Identity/revision and side take precedence over homography: use `w` or `s` when those are clearly
wrong. Use `h` only when identity and side are plausible but the transform is unusable. Use `n` when
no corresponding physical board is visible, `r` for rendered/ECAD media, and `x` only when no more
specific decision is reliable. For an item with multiple defects, choose the earliest decisive
failure under this precedence and add a short comment if useful.

## Interface

The panes are CAD reference, outlined context, crop, and magenta registration overlay. Keys are
`g/b/r/p/s/w/h/n/x`; press `Enter` to save and `j/k` to navigate. Decisions append immediately to
the separate adjudication authority.
"""


def _category(labels: set[str]) -> str:
    short = {LABEL_SHORT[label] for label in labels}
    if short == {"good", "bare"}:
        return "population_good_vs_bare"
    if short == {"good", "wrong_board_or_revision"}:
        return "identity_good_vs_wrong_board_or_revision"
    if short == {"no_visible_candidate_board", "wrong_board_or_revision"}:
        return "failure_subtype_no_visible_vs_wrong_revision"
    return "mixed_" + "__".join(sorted(short))


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete remaining-adjudication output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed remaining-adjudication output has another fingerprint")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"remaining-adjudication checksum mismatch: {path}")
    return success


def run(
    *,
    joined_decisions_path: Path,
    agreement_success_path: Path,
    completed_backside_context_path: Path,
    completed_backside_sensitivity_success_path: Path,
    evaluation_candidates_path: Path,
    evaluation_success_path: Path,
    output_dir: Path,
    code_revision: str,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "joined_decisions": joined_decisions_path,
        "agreement_success": agreement_success_path,
        "completed_backside_context": completed_backside_context_path,
        "completed_backside_sensitivity_success": completed_backside_sensitivity_success_path,
        "evaluation_candidates": evaluation_candidates_path,
        "evaluation_success": evaluation_success_path,
    }
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    config = {
        "selection": "all raw three-reviewer disagreements excluding completed focused back-side cohort",
        "expected_subjects": EXPECTED_SUBJECTS,
        "expected_binary_endpoint_disagreements": EXPECTED_BINARY_DISAGREEMENTS,
        "order_seed": SEED,
        "prior_reviewer_votes_visible_in_assignment": False,
        "population_rule": "physical_board_instance_whole_not_visible_face_density/v1",
        "code_revision": code_revision,
    }
    fingerprint_payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    joined = pq.read_table(joined_decisions_path).to_pylist()
    candidates = pq.read_table(evaluation_candidates_path).to_pylist()
    candidate_by_id = {str(row["review_id"]): row for row in candidates}
    if len(candidate_by_id) != len(candidates):
        raise ValueError("evaluation candidates repeat review IDs")
    completed_ids = {
        str(row["review_id"])
        for row in pq.read_table(completed_backside_context_path).to_pylist()
    }
    selected = []
    for row in joined:
        review_id = str(row["review_id"])
        if bool(row["raw_unanimous"]) or review_id in completed_ids:
            continue
        candidate = candidate_by_id.get(review_id)
        if candidate is None:
            raise ValueError(f"remaining disagreement lacks evaluation candidate: {review_id}")
        labels = [str(row[f"reviewer_{index}_label"]) for index in (1, 2, 3)]
        label_set = set(labels)
        selected.append(
            {
                "review_id": review_id,
                "pair_id": str(row["pair_id"]),
                "normalized_subject_id": str(row["normalized_subject_id"]),
                "source_format": str(row["source_format"]),
                "side": str(row["side"]),
                "overview_uri": str(candidate["overview_uri"]),
                "overview_sha256": str(candidate["overview_sha256"]),
                "reviewer_1_label": labels[0],
                "reviewer_2_label": labels[1],
                "reviewer_3_label": labels[2],
                "strict_good_votes": sum(label == STRICT_GOOD for label in labels),
                "binary_endpoint_disagreement": 0
                < sum(label == STRICT_GOOD for label in labels)
                < 3,
                "disagreement_category": _category(label_set),
                "raw_label_set_json": json.dumps(sorted(label_set), separators=(",", ":")),
            }
        )
    if len(selected) != EXPECTED_SUBJECTS:
        raise ValueError(
            f"expected {EXPECTED_SUBJECTS} remaining disagreements, got {len(selected)}"
        )
    binary_count = sum(bool(row["binary_endpoint_disagreement"]) for row in selected)
    if binary_count != EXPECTED_BINARY_DISAGREEMENTS:
        raise ValueError(
            f"expected {EXPECTED_BINARY_DISAGREEMENTS} binary disagreements, got {binary_count}"
        )
    if len({str(row["review_id"]) for row in selected}) != len(selected):
        raise ValueError("remaining adjudication selection repeats review IDs")

    ordered = sorted(
        selected,
        key=lambda row: hashlib.sha256(f"{SEED}\0{row['review_id']}".encode()).hexdigest(),
    )
    assignment = [
        {
            "review_id": row["review_id"],
            "overview_uri": row["overview_uri"],
            "review_status": "unresolved",
            "review_order": index,
        }
        for index, row in enumerate(ordered, 1)
    ]
    if any(
        set(row) != {"review_id", "overview_uri", "review_status", "review_order"}
        for row in assignment
    ):
        raise ValueError("remaining adjudication assignment contains unblinded fields")

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(assignment), stage / "review_assignment.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(sorted(selected, key=lambda row: row["review_id"])),
        stage / "coordinator_context.parquet",
        compression="zstd",
    )
    _write_json(stage / "review_spec.json", _remaining_review_spec())
    (stage / "review_guidelines.md").write_text(_guidelines(), encoding="utf-8")
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "subjects": len(selected),
        "binary_endpoint_disagreements": binary_count,
        "failure_subtype_only_disagreements": len(selected) - binary_count,
        "by_side": dict(sorted(Counter(str(row["side"]) for row in selected).items())),
        "by_source_format": dict(
            sorted(Counter(str(row["source_format"]) for row in selected).items())
        ),
        "by_disagreement_category": dict(
            sorted(Counter(str(row["disagreement_category"]) for row in selected).items())
        ),
        "reviewer_votes_hidden_from_assignment": True,
        "coordinator_context_contains_prior_votes": True,
        "paper_files_modified": False,
        "inputs": inputs,
        "config": config,
    }
    _write_json(stage / "summary.json", summary)
    report = "\n".join(
        [
            "# Final Stage 7 disagreement adjudication v1",
            "",
            f"- Remaining raw disagreements: {len(selected)}.",
            f"- Strict binary endpoint disagreements: {binary_count}.",
            f"- Failure-subtype-only disagreements: {len(selected) - binary_count}.",
            "- Prior reviewer votes, scores, source, and format are absent from the assignment.",
            "- Whole-physical-board population semantics are explicit in the frozen guidelines.",
            "- Completing this queue closes all three-reviewer raw disagreements.",
            "- No accepted-set membership or paper source is changed by queue construction.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    request = {
        "schema_version": "stage7-remaining-adjudication-request/v1",
        **fingerprint_payload,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    output_names = [
        "review_assignment.parquet",
        "coordinator_context.parquet",
        "review_spec.json",
        "review_guidelines.md",
        "summary.json",
        "report.md",
        "request.json",
    ]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": "stage7-remaining-adjudication-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
        "subjects": len(selected),
        "binary_endpoint_disagreements": binary_count,
        "paper_files_modified": False,
    }
    _write_json(stage / "success.json", success)
    for path in stage.rglob("*"):
        os.chmod(path, 0o770 if path.is_dir() else 0o660)
    os.chmod(stage, 0o770)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--joined-decisions", type=Path, required=True)
    parser.add_argument("--agreement-success", type=Path, required=True)
    parser.add_argument("--completed-backside-context", type=Path, required=True)
    parser.add_argument("--completed-backside-sensitivity-success", type=Path, required=True)
    parser.add_argument("--evaluation-candidates", type=Path, required=True)
    parser.add_argument("--evaluation-success", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                joined_decisions_path=args.joined_decisions,
                agreement_success_path=args.agreement_success,
                completed_backside_context_path=args.completed_backside_context,
                completed_backside_sensitivity_success_path=args.completed_backside_sensitivity_success,
                evaluation_candidates_path=args.evaluation_candidates,
                evaluation_success_path=args.evaluation_success,
                output_dir=args.output_dir,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
