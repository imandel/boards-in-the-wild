"""Build a focused adjudication queue for back-side good-versus-bare disagreements."""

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

VERSION = "stage7-backside-population-adjudication/v1"
TASK_ID = "stage7_paper_backside_population_adjudication_v1"
SPEC_ID = "stage7-paper-backside-population-adjudication-v1"
SEED = "stage7-paper-backside-population-adjudication-v1"
STRICT_GOOD = "correct_populated_board_instance"
BARE = "correct_identity_bare_or_unpopulated"
EXPECTED_SUBJECTS = 84


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _review_spec() -> dict[str, Any]:
    return {
        "schema_version": "review-spec/v1",
        "spec_id": SPEC_ID,
        "task": {
            "id": TASK_ID,
            "title": "Back-side populated-board adjudication",
            "subject_type": "photo_region_cad_correspondence",
        },
        "subject": {"id_field": "review_id"},
        "media": [
            {
                "key": "overview",
                "uri_field": "overview_uri",
                "kind": "image",
                "role": "primary",
            }
        ],
        "layout": {"mode": "single_image"},
        "metadata": [],
        "labels": [
            {
                "value": STRICT_GOOD,
                "title": (
                    "Correct populated physical board; the requested back face may itself be sparse"
                ),
                "hotkey": "g",
            },
            {
                "value": BARE,
                "title": "Correct correspondence, but the physical board is clearly bare/unassembled",
                "hotkey": "b",
            },
            {
                "value": "correct_identity_render_or_ecad_image",
                "title": "Correct identity/registration, but rendered or ECAD media",
                "hotkey": "r",
            },
            {
                "value": "correct_registration_population_unclear",
                "title": "Correct identity/side/registration; whole-board population remains unclear",
                "hotkey": "p",
            },
            {"value": "wrong_side", "title": "Wrong board side", "hotkey": "s"},
            {
                "value": "wrong_board_or_revision",
                "title": "Wrong board identity or revision",
                "hotkey": "w",
            },
            {
                "value": "bad_homography",
                "title": "Identity/side plausible, but homography unusable",
                "hotkey": "h",
            },
            {
                "value": "no_visible_candidate_board",
                "title": "No usable corresponding physical board is visible",
                "hotkey": "n",
            },
            {
                "value": "unclear",
                "title": "Cannot determine reliably; needs further evidence",
                "hotkey": "x",
            },
        ],
        "decision": {
            "revision_required": True,
            "comment": {"enabled": True, "required": False},
            "conflict": {"enabled": True},
        },
        "keyboard": {"next": "j", "previous": "k", "save": "enter", "comment": "c"},
        "ordering": {
            "sort": [{"field": "review_order", "direction": "asc"}],
            "filters": [
                {"id": "unresolved", "field": "review_status", "equals": "unresolved"}
            ],
        },
    }


def _guidelines() -> str:
    return """# Back-side population adjudication guidelines

## Purpose

This focused queue contains only requested **back-side** correspondences where the three
independent reviewers disagreed between `correct_populated_board_instance` and
`correct_identity_bare_or_unpopulated`. Prior votes, matcher scores, source, and format remain
hidden from the review interface. This is an adjudicator decision, not a fourth independent rating.

## Population rule clarified before adjudication

Judge the **physical board instance as a whole**, not component density on the requested face.
A populated/assembled board can have a nearly empty back face.

Use **g — correct populated physical board** when identity, requested back side, and registration
are usable and the available photograph supplies affirmative evidence that the physical board is
assembled/populated overall. Such evidence can include components elsewhere in the context,
through-hole pins or solder joints from front-side components, fitted connectors, or an assembled
product context. Do not require many components on the visible back face.

Use **b — clearly bare/unassembled** only when the physical instance itself is visibly an
unassembled or materially unpopulated board. A sparse back face alone is not enough for `b`.

Use **p — population unclear** when the correspondence is correct but the image does not show
enough evidence to decide whether the hidden/opposite face is populated. Do not infer `g` merely
because the design normally ships assembled, and do not infer `b` merely because the back is sparse.

The original identity/geometry precedence still applies: use `s`, `w`, `h`, `n`, `r`, or `x` if
that is the actual primary issue. Comments are useful for difficult population cues but optional.

## Interface

The four panes are the CAD reference, outlined candidate in context, candidate crop, and magenta
registration overlay. Keys are `g/b/r/p/s/w/h/n/x`; press `Enter` to save and `j/k` to navigate.
Decisions append immediately to the separate adjudication log.
"""


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete back-side adjudication output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed back-side adjudication output has another fingerprint")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"back-side adjudication output checksum mismatch: {path}")
    return success


def run(
    *,
    joined_decisions_path: Path,
    agreement_success_path: Path,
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
        "evaluation_candidates": evaluation_candidates_path,
        "evaluation_success": evaluation_success_path,
    }
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    config = {
        "selection": {
            "side": "B",
            "raw_labels_allowed": [STRICT_GOOD, BARE],
            "raw_label_disagreement_required": True,
        },
        "expected_subjects": EXPECTED_SUBJECTS,
        "order_seed": SEED,
        "reviewer_votes_visible_in_assignment": False,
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
    selected = []
    allowed = {STRICT_GOOD, BARE}
    for row in joined:
        labels = [str(row[f"reviewer_{index}_label"]) for index in (1, 2, 3)]
        if str(row["side"]) != "B" or not set(labels).issubset(allowed) or len(set(labels)) == 1:
            continue
        review_id = str(row["review_id"])
        candidate = candidate_by_id.get(review_id)
        if candidate is None:
            raise ValueError(f"agreement subject missing evaluation candidate: {review_id}")
        selected.append(
            {
                "review_id": review_id,
                "pair_id": str(row["pair_id"]),
                "normalized_subject_id": str(row["normalized_subject_id"]),
                "source_format": str(row["source_format"]),
                "side": "B",
                "overview_uri": str(candidate["overview_uri"]),
                "overview_sha256": str(candidate["overview_sha256"]),
                "reviewer_1_label": labels[0],
                "reviewer_2_label": labels[1],
                "reviewer_3_label": labels[2],
                "strict_good_votes": sum(label == STRICT_GOOD for label in labels),
                "selection_reason": "backside_good_vs_bare_raw_disagreement",
            }
        )
    if len(selected) != EXPECTED_SUBJECTS:
        raise ValueError(
            f"expected {EXPECTED_SUBJECTS} back-side population disagreements, got {len(selected)}"
        )
    if len({str(row["review_id"]) for row in selected}) != len(selected):
        raise ValueError("back-side adjudication selection repeats review IDs")

    ordered = sorted(
        selected,
        key=lambda row: hashlib.sha256(
            f"{SEED}\0{row['review_id']}".encode()
        ).hexdigest(),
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
    if any(set(row) != {"review_id", "overview_uri", "review_status", "review_order"} for row in assignment):
        raise ValueError("adjudication assignment contains unblinded fields")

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
    _write_json(stage / "review_spec.json", _review_spec())
    (stage / "review_guidelines.md").write_text(_guidelines(), encoding="utf-8")
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "subjects": len(selected),
        "side": "B",
        "selection_reason": "raw three-reviewer disagreement limited to strict-good versus bare",
        "by_source_format": dict(
            sorted(Counter(str(row["source_format"]) for row in selected).items())
        ),
        "reviewer_votes_hidden_from_assignment": True,
        "coordinator_context_contains_prior_votes": True,
        "population_rule": "judge assembled physical board as a whole; sparse back alone is not bare",
        "coverage_of_agreement_disagreements": {
            "selected": len(selected),
            "all_raw_disagreements": 132,
            "all_binary_disagreements": 131,
            "other_disagreements_deferred": 48,
        },
        "paper_files_modified": False,
        "inputs": inputs,
        "config": config,
    }
    _write_json(stage / "summary.json", summary)
    report = "\n".join(
        [
            "# Back-side population adjudication v1",
            "",
            f"- Focused subjects: {len(selected)}.",
            "- Every subject is a requested B-side relation with only strict-good versus bare labels across the three independent reviewers.",
            "- Prior reviewer votes, scores, source, and format are absent from the review assignment.",
            "- Clarified rule: judge whether the physical board is assembled/populated overall; a sparse back face alone is not bare.",
            "- `population unclear` remains available when the photograph does not establish opposite-face population.",
            "- This is a partial adjudication queue; the remaining disagreement families are deferred.",
            "- No accepted-set membership or paper source is changed.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    request = {
        "schema_version": "stage7-backside-population-adjudication-request/v1",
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
        "schema_version": "stage7-backside-population-adjudication-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
        "subjects": len(selected),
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
