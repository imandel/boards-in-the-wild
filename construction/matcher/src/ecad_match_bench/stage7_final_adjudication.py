"""Freeze completed adjudication and estimate final Stage 7 policy precision."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from ecad_corpus.review.decisions import DecisionLog
from ecad_corpus.review.session import UNDO_LABEL

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.stage7_paper_agreement import _wilson_interval

VERSION = "stage7-paper-final-adjudication/v1"
STRICT_GOOD = "correct_populated_board_instance"
FOCUSED_TASK_ID = "stage7_paper_backside_population_adjudication_v1"
REMAINING_TASK_ID = "stage7_paper_remaining_adjudication_v1"
EXPECTED_SUBJECTS = 600
EXPECTED_RAW_DISAGREEMENTS = 132
EXPECTED_FOCUSED_SUBJECTS = 84
EXPECTED_REMAINING_SUBJECTS = 48
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = "stage7-paper-final-adjudication-v1/stratified-bootstrap/v1"
REVIEW_FILES = ("decisions.jsonl", "decisions.parquet", "session.json", "status.json")

IDENTITY_NONPRIMARY = frozenset(
    {
        "correct_identity_bare_or_unpopulated",
        "correct_identity_render_or_ecad_image",
        "correct_registration_population_unclear",
    }
)
IDENTITY_OR_REGISTRATION_FAILURE = frozenset(
    {
        "wrong_side",
        "wrong_board_or_revision",
        "bad_homography",
        "no_visible_candidate_board",
    }
)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(value for value in values if math.isfinite(value))
    if not ordered:
        raise ValueError("cannot compute a percentile from no finite values")
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _error_family(label: str) -> str:
    if label == STRICT_GOOD:
        return "strict_good"
    if label in IDENTITY_NONPRIMARY:
        return "correct_identity_nonprimary"
    if label in IDENTITY_OR_REGISTRATION_FAILURE:
        return "identity_side_or_registration_failure"
    if label == "unclear":
        return "unclear"
    raise ValueError(f"unknown final label: {label}")


def _load_authority(
    root: Path, *, expected_task_id: str, expected_subjects: int
) -> tuple[dict[str, str], dict[str, Any]]:
    session = json.loads((root / "session.json").read_text(encoding="utf-8"))
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    if session.get("task_id") != expected_task_id or status.get("task_id") != expected_task_id:
        raise ValueError(f"adjudication task mismatch under {root}")
    subjects = [str(value) for value in session.get("subjects", [])]
    if len(subjects) != expected_subjects or len(set(subjects)) != expected_subjects:
        raise ValueError(f"expected {expected_subjects} unique adjudication subjects under {root}")
    replay = DecisionLog(root / "decisions.jsonl").replay()
    if replay.unresolved_conflicts:
        raise ValueError(f"adjudication authority has open conflicts under {root}")
    current = {
        subject_id: record
        for (task_id, subject_id), record in replay.current.items()
        if task_id == expected_task_id
    }
    if set(current) != set(subjects):
        raise ValueError(f"adjudication authority is incomplete under {root}")
    if any(record.label == UNDO_LABEL for record in current.values()):
        raise ValueError(f"adjudication authority retains unresolved undo labels under {root}")
    if status.get("labeled") != expected_subjects or status.get("unresolved") != 0:
        raise ValueError(f"adjudication status is not complete under {root}")
    projection = pq.read_table(root / "decisions.parquet").to_pylist()
    projected = {
        (str(row["decision_id"]), str(row["subject_id"]), str(row["label"]), int(row["revision"]))
        for row in projection
    }
    replayed = {
        (record.decision_id, record.subject_id, record.label, record.revision)
        for record in replay.records
    }
    if projected != replayed:
        raise ValueError(f"adjudication Parquet projection differs from JSONL under {root}")
    labels = {subject_id: record.label for subject_id, record in current.items()}
    summary = {
        "subjects": len(labels),
        "events": len(replay.records),
        "final_label_counts": dict(sorted(Counter(labels.values()).items())),
        "unresolved_conflicts": 0,
        "jsonl_sha256": sha256_file(root / "decisions.jsonl"),
        "parquet_sha256": sha256_file(root / "decisions.parquet"),
    }
    return labels, summary


def _aggregation_definitions(strata: set[tuple[str, str]]) -> list[tuple[str, str, set[tuple[str, str]]]]:
    definitions = [("overall", "all", set(strata))]
    for source_format in sorted({key[0] for key in strata}):
        definitions.append(
            (
                "source_format",
                source_format,
                {key for key in strata if key[0] == source_format},
            )
        )
    for side in sorted({key[1] for key in strata}):
        definitions.append(("side", side, {key for key in strata if key[1] == side}))
    for source_format, side in sorted(strata):
        definitions.append(("format_side", f"{source_format}:{side}", {(source_format, side)}))
    return definitions


def _precision_metrics(
    rows: list[dict[str, Any]],
    frame_sizes: dict[tuple[str, str], int],
    *,
    replicates: int,
) -> list[dict[str, Any]]:
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    sampled: defaultdict[tuple[str, str], list[bool]] = defaultdict(list)
    for row in rows:
        sampled[(str(row["source_format"]), str(row["side"]))].append(
            bool(row["strict_good"])
        )
    if set(sampled) != set(frame_sizes):
        raise ValueError("sample and sampling frame do not contain the same format-side strata")
    definitions = _aggregation_definitions(set(frame_sizes))
    values: dict[tuple[str, str], list[float]] = {
        (aggregation, group): [] for aggregation, group, _ in definitions
    }
    rng = random.Random(int(hashlib.sha256(BOOTSTRAP_SEED.encode()).hexdigest(), 16))
    for _ in range(replicates):
        stratum_rates = {
            stratum: sum(rng.choices(labels, k=len(labels))) / len(labels)
            for stratum, labels in sorted(sampled.items())
        }
        for aggregation, group, relevant in definitions:
            population = sum(frame_sizes[stratum] for stratum in relevant)
            estimate = (
                sum(frame_sizes[stratum] * stratum_rates[stratum] for stratum in relevant)
                / population
            )
            values[(aggregation, group)].append(estimate)

    metric_rows = []
    for aggregation, group, relevant in definitions:
        labels = [
            value
            for stratum in sorted(relevant)
            for value in sampled[stratum]
        ]
        successes = sum(labels)
        total = len(labels)
        lower, upper = _wilson_interval(successes, total)
        frame_size = sum(frame_sizes[stratum] for stratum in relevant)
        weighted_rate = (
            sum(
                frame_sizes[stratum] * sum(sampled[stratum]) / len(sampled[stratum])
                for stratum in relevant
            )
            / frame_size
        )
        metric_rows.append(
            {
                "aggregation": aggregation,
                "group": group,
                "sample_strict_good": successes,
                "sample_total": total,
                "sample_rate": successes / total,
                "sample_wilson_95_lower": lower,
                "sample_wilson_95_upper": upper,
                "sampling_frame_size": frame_size,
                "design_weighted_rate": weighted_rate,
                "design_weighted_bootstrap_95_lower": _percentile(
                    values[(aggregation, group)], 0.025
                ),
                "design_weighted_bootstrap_95_upper": _percentile(
                    values[(aggregation, group)], 0.975
                ),
                "bootstrap_replicates": replicates,
                "estimated_strict_good_in_sampling_frame": weighted_rate * frame_size,
            }
        )
    return metric_rows


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete final-adjudication output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed final-adjudication output has another fingerprint")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"final-adjudication checksum mismatch: {path}")
    return success


def run(
    *,
    joined_decisions_path: Path,
    agreement_success_path: Path,
    sampling_frame_path: Path,
    evaluation_success_path: Path,
    focused_context_path: Path,
    focused_decisions_root: Path,
    remaining_context_path: Path,
    remaining_decisions_root: Path,
    retry_receipt_path: Path,
    review_spec_path: Path,
    output_dir: Path,
    code_revision: str,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "joined_decisions": joined_decisions_path,
        "agreement_success": agreement_success_path,
        "sampling_frame": sampling_frame_path,
        "evaluation_success": evaluation_success_path,
        "focused_context": focused_context_path,
        "remaining_context": remaining_context_path,
        "retry_receipt": retry_receipt_path,
        "review_spec": review_spec_path,
    }
    for name in REVIEW_FILES:
        input_paths[f"focused_adjudication/{name}"] = focused_decisions_root / name
        input_paths[f"remaining_adjudication/{name}"] = remaining_decisions_root / name
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    config = {
        "final_label_rule": "unanimous_raw_label_else_separate_blinded_adjudication/v1",
        "strict_good_label": STRICT_GOOD,
        "unclear_counts_as_failure": True,
        "sampling_target": "frozen_leakage-clean_visual-group-representative_frame/v1",
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": BOOTSTRAP_SEED,
            "method": "resample with replacement within frozen format-side strata",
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

    spec = json.loads(review_spec_path.read_text(encoding="utf-8"))
    declared_labels = {str(row["value"]) for row in spec["labels"]}
    joined = pq.read_table(joined_decisions_path).to_pylist()
    joined.sort(key=lambda row: str(row["review_id"]))
    if len(joined) != EXPECTED_SUBJECTS or len(
        {str(row["review_id"]) for row in joined}
    ) != EXPECTED_SUBJECTS:
        raise ValueError(f"expected {EXPECTED_SUBJECTS} unique joined review subjects")
    raw_disagreements = {
        str(row["review_id"]) for row in joined if not bool(row["raw_unanimous"])
    }
    if len(raw_disagreements) != EXPECTED_RAW_DISAGREEMENTS:
        raise ValueError(
            f"expected {EXPECTED_RAW_DISAGREEMENTS} raw disagreements, got {len(raw_disagreements)}"
        )
    focused_ids = {
        str(row["review_id"]) for row in pq.read_table(focused_context_path).to_pylist()
    }
    remaining_ids = {
        str(row["review_id"]) for row in pq.read_table(remaining_context_path).to_pylist()
    }
    if len(focused_ids) != EXPECTED_FOCUSED_SUBJECTS:
        raise ValueError("focused adjudication context has unexpected size")
    if len(remaining_ids) != EXPECTED_REMAINING_SUBJECTS:
        raise ValueError("remaining adjudication context has unexpected size")
    if focused_ids & remaining_ids or focused_ids | remaining_ids != raw_disagreements:
        raise ValueError("the two adjudication cohorts do not partition raw disagreements")

    focused_labels, focused_summary = _load_authority(
        focused_decisions_root,
        expected_task_id=FOCUSED_TASK_ID,
        expected_subjects=EXPECTED_FOCUSED_SUBJECTS,
    )
    remaining_labels, remaining_summary = _load_authority(
        remaining_decisions_root,
        expected_task_id=REMAINING_TASK_ID,
        expected_subjects=EXPECTED_REMAINING_SUBJECTS,
    )
    if set(focused_labels) != focused_ids or set(remaining_labels) != remaining_ids:
        raise ValueError("adjudication authorities do not match their frozen cohort contexts")
    retry_receipt = json.loads(retry_receipt_path.read_text(encoding="utf-8"))
    if retry_receipt["retry_authority"]["uri"] != (
        "ecad-corpus://reviews/stage7_paper_remaining_adjudication_retry_v1/decisions"
    ):
        raise ValueError("retry receipt does not select the expected fresh authority")

    final_rows = []
    for row in joined:
        review_id = str(row["review_id"])
        raw_labels = [str(row[f"reviewer_{index}_label"]) for index in (1, 2, 3)]
        if bool(row["raw_unanimous"]):
            if len(set(raw_labels)) != 1:
                raise ValueError(f"raw-unanimous row has differing labels: {review_id}")
            final_label = raw_labels[0]
            adjudication_source = "not_required_raw_unanimous"
        elif review_id in focused_labels:
            final_label = focused_labels[review_id]
            adjudication_source = "focused_backside_population_adjudication"
        else:
            final_label = remaining_labels[review_id]
            adjudication_source = "remaining_disagreement_retry_adjudication"
        if final_label not in declared_labels:
            raise ValueError(f"final label is outside the frozen ontology: {final_label}")
        final_rows.append(
            {
                "review_id": review_id,
                "pair_id": str(row["pair_id"]),
                "normalized_subject_id": str(row["normalized_subject_id"]),
                "source_format": str(row["source_format"]),
                "side": str(row["side"]),
                "reviewer_1_label": raw_labels[0],
                "reviewer_2_label": raw_labels[1],
                "reviewer_3_label": raw_labels[2],
                "raw_unanimous": bool(row["raw_unanimous"]),
                "adjudication_source": adjudication_source,
                "final_label": final_label,
                "final_error_family": _error_family(final_label),
                "strict_good": final_label == STRICT_GOOD,
            }
        )

    frame = pq.read_table(sampling_frame_path).to_pylist()
    frame_sizes = Counter((str(row["source_format"]), str(row["side"])) for row in frame)
    if sum(frame_sizes.values()) != len(frame):
        raise ValueError("sampling-frame stratum counts are inconsistent")
    metric_rows = _precision_metrics(
        final_rows, dict(frame_sizes), replicates=bootstrap_replicates
    )
    metric_summary = {
        f"{row['aggregation']}:{row['group']}": {
            key: value
            for key, value in row.items()
            if key not in {"aggregation", "group"}
        }
        for row in metric_rows
    }
    final_label_counts = dict(sorted(Counter(row["final_label"] for row in final_rows).items()))
    final_family_counts = dict(
        sorted(Counter(row["final_error_family"] for row in final_rows).items())
    )
    overall = metric_summary["overall:all"]

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(final_rows), stage / "final_adjudicated_labels.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(metric_rows), stage / "precision_metrics.parquet", compression="zstd"
    )
    for authority_name, authority_root in (
        ("focused_adjudication_raw", focused_decisions_root),
        ("remaining_adjudication_raw", remaining_decisions_root),
    ):
        destination = stage / authority_name
        destination.mkdir()
        for name in REVIEW_FILES:
            shutil.copy2(authority_root / name, destination / name)
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "subjects": len(final_rows),
        "raw_unanimous_subjects": sum(bool(row["raw_unanimous"]) for row in final_rows),
        "adjudicated_subjects": sum(not bool(row["raw_unanimous"]) for row in final_rows),
        "final_label_counts": final_label_counts,
        "final_error_family_counts": final_family_counts,
        "precision": metric_summary,
        "focused_adjudication": focused_summary,
        "remaining_adjudication": remaining_summary,
        "interpretation": {
            "precision_target": (
                f"frozen {len(frame):,}-item leakage-clean visual-group-representative sampling frame"
            ),
            "balanced_sample_rate": overall["sample_rate"],
            "sampling_frame_design_weighted_rate": overall["design_weighted_rate"],
            "accepted_set_membership_changed": False,
            "retrieval_recall_estimated": False,
            "paper_files_modified": False,
        },
        "inputs": inputs,
        "config": config,
    }
    _write_json(stage / "summary.json", summary)
    report_lines = [
        "# Final adjudicated Stage 7 policy precision",
        "",
        f"All {len(final_rows)} sampled relations now have final labels: raw-unanimous labels for "
        f"{summary['raw_unanimous_subjects']} and separate blinded adjudication for "
        f"{summary['adjudicated_subjects']} disagreements.",
        "",
        "| Scope | Sample good/N | Sample rate (Wilson 95%) | Frame-weighted rate (bootstrap 95%) |",
        "|---|---:|---:|---:|",
    ]
    for row in metric_rows:
        if row["aggregation"] not in {"overall", "source_format", "side"}:
            continue
        scope = "overall" if row["aggregation"] == "overall" else str(row["group"])
        report_lines.append(
            f"| {scope} | {row['sample_strict_good']}/{row['sample_total']} | "
            f"{row['sample_rate']:.3f} ({row['sample_wilson_95_lower']:.3f}–"
            f"{row['sample_wilson_95_upper']:.3f}) | {row['design_weighted_rate']:.3f} "
            f"({row['design_weighted_bootstrap_95_lower']:.3f}–"
            f"{row['design_weighted_bootstrap_95_upper']:.3f}) |"
        )
    report_lines.extend(
        [
            "",
            f"The frame-weighted estimate targets the frozen {len(frame):,}-item leakage-clean "
            "visual-group representative frame. It does not estimate retrieval recall and does not alter the "
            "4,319-relation accepted set.",
            "",
            "No paper source was modified.",
            "",
        ]
    )
    (stage / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
    request = {
        "schema_version": "stage7-paper-final-adjudication-request/v1",
        **fingerprint_payload,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    output_names = [
        "final_adjudicated_labels.parquet",
        "precision_metrics.parquet",
        "summary.json",
        "report.md",
        "request.json",
    ] + [
        f"{authority}/{name}"
        for authority in ("focused_adjudication_raw", "remaining_adjudication_raw")
        for name in REVIEW_FILES
    ]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": "stage7-paper-final-adjudication-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
        "subjects": len(final_rows),
        "sample_strict_good": overall["sample_strict_good"],
        "sample_total": overall["sample_total"],
        "sample_rate": overall["sample_rate"],
        "design_weighted_rate": overall["design_weighted_rate"],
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
    parser.add_argument("--sampling-frame", type=Path, required=True)
    parser.add_argument("--evaluation-success", type=Path, required=True)
    parser.add_argument("--focused-context", type=Path, required=True)
    parser.add_argument("--focused-decisions-root", type=Path, required=True)
    parser.add_argument("--remaining-context", type=Path, required=True)
    parser.add_argument("--remaining-decisions-root", type=Path, required=True)
    parser.add_argument("--retry-receipt", type=Path, required=True)
    parser.add_argument("--review-spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                joined_decisions_path=args.joined_decisions,
                agreement_success_path=args.agreement_success,
                sampling_frame_path=args.sampling_frame,
                evaluation_success_path=args.evaluation_success,
                focused_context_path=args.focused_context,
                focused_decisions_root=args.focused_decisions_root,
                remaining_context_path=args.remaining_context,
                remaining_decisions_root=args.remaining_decisions_root,
                retry_receipt_path=args.retry_receipt,
                review_spec_path=args.review_spec,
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
