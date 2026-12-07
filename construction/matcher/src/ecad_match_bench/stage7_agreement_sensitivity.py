"""Freeze back-side adjudication and compute pre-adjudication agreement sensitivities."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.stage7_paper_agreement import (
    BOOTSTRAP_SEED,
    REVIEW_FILES,
    STRICT_GOOD,
    _agreement_results,
    _bootstrap_indices,
    _endpoint_label,
    _load_review_spec,
)

VERSION = "stage7-paper-agreement-sensitivity/v1"
ADJUDICATION_TASK_ID = "stage7_paper_backside_population_adjudication_v1"
EXPECTED_ADJUDICATION_SUBJECTS = 84
EXPECTED_TOTAL_SUBJECTS = 600
EXPECTED_COHORT_COUNTS = {
    "front_only": 400,
    "exclude_backside_population_disagreements": 516,
    "back_without_population_disagreements": 116,
}
BOOTSTRAP_REPLICATES = 10_000


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_adjudication(
    decisions_root: Path, expected_subjects: set[str], allowed_labels: set[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    for name in REVIEW_FILES:
        if not (decisions_root / name).is_file():
            raise FileNotFoundError(decisions_root / name)
    events = []
    seen_ids = set()
    with (decisions_root / "decisions.jsonl").open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank adjudication decision at line {line_number}")
            row = json.loads(line)
            decision_id = str(row["decision_id"])
            if decision_id in seen_ids:
                raise ValueError(f"duplicate adjudication decision ID: {decision_id}")
            seen_ids.add(decision_id)
            if row.get("schema_version") != "review-decision/v1":
                raise ValueError("unexpected adjudication decision schema")
            if row.get("task_id") != ADJUDICATION_TASK_ID:
                raise ValueError("unexpected adjudication task")
            if str(row["label"]) not in allowed_labels:
                raise ValueError(f"unknown adjudication label: {row['label']}")
            if row.get("conflict_status") == "open":
                raise ValueError("adjudication contains an open conflict")
            events.append(row)
    by_subject: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_subject[str(event["subject_id"])].append(event)
    if set(by_subject) != expected_subjects:
        raise ValueError("adjudication decision subject closure failed")
    final = {}
    for subject_id, history in by_subject.items():
        by_revision: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        for event in history:
            revision = int(event["revision"])
            if int(event["base_revision"]) != revision - 1:
                raise ValueError(f"invalid adjudication base revision: {subject_id}")
            by_revision[revision].append(event)
        revisions = sorted(by_revision)
        if revisions != list(range(1, max(revisions) + 1)) or any(
            len(branch) != 1 for branch in by_revision.values()
        ):
            raise ValueError(f"invalid adjudication revision history: {subject_id}")
        final[subject_id] = by_revision[max(revisions)][0]

    parquet = pq.read_table(decisions_root / "decisions.parquet").to_pylist()
    def projection(row: dict[str, Any]) -> tuple[str, str, str, int]:
        return (
            str(row["decision_id"]),
            str(row["subject_id"]),
            str(row["label"]),
            int(row["revision"]),
        )
    if len(parquet) != len(events) or {projection(row) for row in parquet} != {
        projection(row) for row in events
    }:
        raise ValueError("adjudication Parquet differs from JSONL authority")
    session = json.loads((decisions_root / "session.json").read_text(encoding="utf-8"))
    status = json.loads((decisions_root / "status.json").read_text(encoding="utf-8"))
    if set(map(str, session.get("subjects", []))) != expected_subjects:
        raise ValueError("adjudication session subject closure failed")
    if session.get("task_id") != ADJUDICATION_TASK_ID or status.get("task_id") != ADJUDICATION_TASK_ID:
        raise ValueError("adjudication session/status task mismatch")
    if int(status.get("labeled", -1)) != len(expected_subjects) or int(
        status.get("unresolved", -1)
    ) != 0:
        raise ValueError("adjudication is not complete")
    counts = Counter(str(row["label"]) for row in final.values())
    if {str(key): int(value) for key, value in status.get("by_label", {}).items()} != dict(
        counts
    ):
        raise ValueError("adjudication status counts differ from JSONL replay")
    return final, {
        "decision_events": len(events),
        "final_subjects": len(final),
        "revised_subjects": sum(len(history) > 1 for history in by_subject.values()),
        "maximum_revision": max(int(row["revision"]) for row in events),
        "final_label_counts": dict(sorted(counts.items())),
        "status_updated_at": status.get("updated_at"),
    }


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete agreement sensitivity output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed agreement sensitivity has another fingerprint")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"agreement sensitivity checksum mismatch: {path}")
    return success


def run(
    *,
    joined_decisions_path: Path,
    agreement_summary_path: Path,
    backside_context_path: Path,
    backside_success_path: Path,
    review_spec_path: Path,
    adjudication_decisions_root: Path,
    output_dir: Path,
    code_revision: str,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    if bootstrap_replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    input_paths = {
        "joined_decisions": joined_decisions_path,
        "agreement_summary": agreement_summary_path,
        "backside_context": backside_context_path,
        "backside_success": backside_success_path,
        "review_spec": review_spec_path,
    }
    for name in REVIEW_FILES:
        input_paths[f"adjudication/{name}"] = adjudication_decisions_root / name
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    config = {
        "cohorts": EXPECTED_COHORT_COUNTS,
        "interpretation": "post_hoc_sensitivity_not_replacement_for_preregistered_full_sample_agreement",
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": f"{BOOTSTRAP_SEED}/sensitivity/v1",
            "method": "resample subjects within source-format/side cells present in each cohort",
            "interval": "percentile_95",
        },
        "code_revision": code_revision,
    }
    fingerprint_payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    raw_categories = _load_review_spec(review_spec_path)
    joined = pq.read_table(joined_decisions_path).to_pylist()
    joined.sort(key=lambda row: str(row["review_id"]))
    if len(joined) != EXPECTED_TOTAL_SUBJECTS or len(
        {str(row["review_id"]) for row in joined}
    ) != EXPECTED_TOTAL_SUBJECTS:
        raise ValueError(
            f"sensitivity analysis expects {EXPECTED_TOTAL_SUBJECTS} unique joined decisions"
        )
    context = pq.read_table(backside_context_path).to_pylist()
    excluded_ids = {str(row["review_id"]) for row in context}
    if len(context) != EXPECTED_ADJUDICATION_SUBJECTS or len(excluded_ids) != len(context):
        raise ValueError("back-side adjudication context does not contain 84 unique subjects")
    joined_by_id = {str(row["review_id"]): row for row in joined}
    if not excluded_ids.issubset(joined_by_id):
        raise ValueError("back-side adjudication context is outside the agreement cohort")
    for review_id in excluded_ids:
        row = joined_by_id[review_id]
        labels = {str(row[f"reviewer_{index}_label"]) for index in (1, 2, 3)}
        if str(row["side"]) != "B" or labels == {STRICT_GOOD} or not labels.issubset(
            {STRICT_GOOD, "correct_identity_bare_or_unpopulated"}
        ):
            raise ValueError("back-side exclusion cohort semantics do not match its contract")

    final_adjudication, adjudication_summary = _read_adjudication(
        adjudication_decisions_root, excluded_ids, set(raw_categories)
    )
    adjudication_rows = [
        {
            "review_id": review_id,
            "decision_id": str(final_adjudication[review_id]["decision_id"]),
            "label": str(final_adjudication[review_id]["label"]),
            "revision": int(final_adjudication[review_id]["revision"]),
        }
        for review_id in sorted(final_adjudication)
    ]

    cohort_rows = {
        "front_only": [row for row in joined if str(row["side"]) == "F"],
        "exclude_backside_population_disagreements": [
            row for row in joined if str(row["review_id"]) not in excluded_ids
        ],
        "back_without_population_disagreements": [
            row
            for row in joined
            if str(row["side"]) == "B" and str(row["review_id"]) not in excluded_ids
        ],
    }
    for name, expected in EXPECTED_COHORT_COUNTS.items():
        if len(cohort_rows[name]) != expected:
            raise ValueError(f"sensitivity cohort {name} has {len(cohort_rows[name])}, expected {expected}")

    aliases = ("reviewer_1", "reviewer_2", "reviewer_3")
    metric_rows = []
    cohort_summaries = {}
    membership_rows = []
    for row in joined:
        review_id = str(row["review_id"])
        membership_rows.append(
            {
                "review_id": review_id,
                "source_format": str(row["source_format"]),
                "side": str(row["side"]),
                "backside_population_disagreement": review_id in excluded_ids,
                **{
                    f"in_{name}": review_id in {str(item["review_id"]) for item in rows}
                    for name, rows in cohort_rows.items()
                },
            }
        )

    for cohort_name, rows in cohort_rows.items():
        raw_labels = {
            alias: [str(row[f"{alias}_label"]) for row in rows] for alias in aliases
        }
        binary_categories = ("strict_good", "conservative_failure")
        binary_labels = {
            alias: [_endpoint_label(label) for label in raw_labels[alias]] for alias in aliases
        }
        strata: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            strata[(str(row["source_format"]), str(row["side"]))].append(index)
        bootstrap = _bootstrap_indices(
            dict(strata),
            replicates=bootstrap_replicates,
            seed=f"{BOOTSTRAP_SEED}/sensitivity/v1/{cohort_name}",
        )
        schemes = {
            "raw_ontology": (raw_categories, raw_labels),
            "primary_endpoint_binary": (binary_categories, binary_labels),
        }
        rows_metrics, summary = _agreement_results(
            aliases=aliases, schemes=schemes, bootstrap_indices=bootstrap
        )
        for metric in rows_metrics:
            metric_rows.append({"cohort": cohort_name, **metric})
        strict_marginals = {
            alias: {
                "strict_good": sum(label == "strict_good" for label in binary_labels[alias]),
                "total": len(rows),
                "rate": sum(label == "strict_good" for label in binary_labels[alias])
                / len(rows),
            }
            for alias in aliases
        }
        cohort_summaries[cohort_name] = {
            "subjects": len(rows),
            "by_source_format_side": dict(
                sorted(
                    Counter(
                        f"{row['source_format']}:{row['side']}" for row in rows
                    ).items()
                )
            ),
            "strict_good_marginals": strict_marginals,
            "agreement": summary,
        }

    prior = json.loads(agreement_summary_path.read_text(encoding="utf-8"))
    full_binary = prior["agreement"]["primary_endpoint_binary"]["multi_rater"]
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    snapshot = stage / "raw_adjudication"
    snapshot.mkdir()
    snapshot_outputs = []
    for name in REVIEW_FILES:
        destination = snapshot / name
        shutil.copyfile(adjudication_decisions_root / name, destination)
        snapshot_outputs.append(destination.relative_to(stage).as_posix())
    pq.write_table(
        pa.Table.from_pylist(metric_rows), stage / "sensitivity_metrics.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(membership_rows), stage / "cohort_membership.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(adjudication_rows),
        stage / "backside_adjudication_final.parquet",
        compression="zstd",
    )
    focused_all_strict_good = adjudication_summary["final_label_counts"] == {
        STRICT_GOOD: EXPECTED_ADJUDICATION_SUBJECTS
    }
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "adjudication": adjudication_summary,
        "cohorts": cohort_summaries,
        "full_600_reference": {
            "subjects": EXPECTED_TOTAL_SUBJECTS,
            "mean_pairwise_observed_agreement": full_binary[
                "mean_pairwise_observed_agreement"
            ],
            "fleiss_kappa": full_binary["fleiss_kappa"],
            "gwet_ac1": full_binary["gwet_ac1"],
            "krippendorff_alpha_nominal": full_binary[
                "krippendorff_alpha_nominal"
            ],
            "unanimous_fraction": full_binary["unanimous_fraction"],
        },
        "interpretation": {
            "adjudication_result": (
                "all focused back-side population disputes adjudicated strict good"
                if focused_all_strict_good
                else "focused adjudication contains multiple final labels"
            ),
            "sensitivity_status": "post_hoc_diagnostic",
            "primary_agreement_status": "retain full 600 pre-adjudication results",
            "final_precision_status": "blocked on adjudication of remaining disagreement families",
            "paper_files_modified": False,
        },
        "inputs": inputs,
        "config": config,
    }
    _write_json(stage / "summary.json", summary)

    report_rows = []
    for name, values in cohort_summaries.items():
        multi = values["agreement"]["primary_endpoint_binary"]["multi_rater"]
        report_rows.append(
            f"| {name} | {values['subjects']} | "
            f"{multi['mean_pairwise_observed_agreement']:.3f} | "
            f"{multi['fleiss_kappa']:.3f} | {multi['gwet_ac1']:.3f} | "
            f"{multi['krippendorff_alpha_nominal']:.3f} | "
            f"{multi['unanimous_fraction']:.3f} |"
        )
    report = "\n".join(
        [
            "# Stage 7 agreement sensitivity after focused back-side adjudication",
            "",
            (
                f"The adjudicator completed all {EXPECTED_ADJUDICATION_SUBJECTS} focused "
                "back-side population disputes and labeled all of them as correct populated "
                "physical-board instances under the "
                "clarified whole-board rule."
                if focused_all_strict_good
                else f"The adjudicator completed all {EXPECTED_ADJUDICATION_SUBJECTS} focused "
                "back-side population disputes; "
                "final label counts are retained in summary.json."
            ),
            "",
            "| Cohort | N | Mean pairwise agreement | Fleiss kappa | Gwet AC1 | Krippendorff alpha | Unanimous |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *report_rows,
            "",
            "These are post-hoc sensitivity analyses. They diagnose the population-rule calibration problem but do not replace the preregistered full-600 pre-adjudication agreement. Final precision uses adjudicated labels and remains pending for the other disagreement families.",
            "",
            "No paper source or accepted-set membership was changed.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    request = {
        "schema_version": "stage7-paper-agreement-sensitivity-request/v1",
        **fingerprint_payload,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    output_names = [
        "sensitivity_metrics.parquet",
        "cohort_membership.parquet",
        "backside_adjudication_final.parquet",
        "summary.json",
        "report.md",
        "request.json",
        *snapshot_outputs,
    ]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": "stage7-paper-agreement-sensitivity-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
        "adjudicated_subjects": len(adjudication_rows),
        "cohorts": {name: len(rows) for name, rows in cohort_rows.items()},
        "bootstrap_replicates": bootstrap_replicates,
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
    parser.add_argument("--agreement-summary", type=Path, required=True)
    parser.add_argument("--backside-context", type=Path, required=True)
    parser.add_argument("--backside-success", type=Path, required=True)
    parser.add_argument("--review-spec", type=Path, required=True)
    parser.add_argument("--adjudication-decisions-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                joined_decisions_path=args.joined_decisions,
                agreement_summary_path=args.agreement_summary,
                backside_context_path=args.backside_context,
                backside_success_path=args.backside_success,
                review_spec_path=args.review_spec,
                adjudication_decisions_root=args.adjudication_decisions_root,
                output_dir=args.output_dir,
                code_revision=args.code_revision,
                bootstrap_replicates=args.bootstrap_replicates,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
