"""Finalize the Stage 6 promotion gate from a complete relation review."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "stage6-production-evaluation-decision/v1"
_IDENTITY_VALID = {
    "correct_populated_board_instance",
    "correct_identity_bare_or_unpopulated",
    "correct_identity_render_or_ecad_image",
    "correct_registration_population_unclear",
}
_POPULATED_VALID = {"correct_populated_board_instance"}
_STAGE7_INELIGIBLE = {
    "correct_identity_bare_or_unpopulated",
    "correct_identity_render_or_ecad_image",
}
_IDENTITY_INVALID = {
    "wrong_side",
    "wrong_board_or_revision",
    "bad_homography",
    "no_visible_candidate_board",
}
_UNRESOLVED = {"unclear"}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _request_fingerprint(inputs: dict[str, str], config: dict[str, Any]) -> str:
    payload = json.dumps(
        {"implementation": VERSION, "inputs": inputs, "config": config},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    request_path = output_dir / "request.json"
    if not success_path.is_file() or not request_path.is_file():
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError(f"completed decision has a different request fingerprint: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success.get("outputs", {}).items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"completed decision checksum mismatch: {path}")
    return success


def _latest_decisions(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(path).to_pylist():
        subject = str(row["subject_id"])
        if subject not in latest or int(row["revision"]) > int(latest[subject]["revision"]):
            latest[subject] = row
    return latest


def _wilson_lower(successes: int, total: int, z: float = 1.959963984540054) -> float | None:
    if total == 0:
        return None
    proportion = successes / total
    denominator = 1 + z * z / total
    center = proportion + z * z / (2 * total)
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
    return (center - radius) / denominator


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter(str(row["review_label"]) for row in rows)
    identity_valid = sum(row["registration_identity_valid"] for row in rows)
    identity_invalid = sum(row["registration_identity_invalid"] for row in rows)
    unresolved = sum(row["review_unresolved"] for row in rows)
    adjudicated = identity_valid + identity_invalid
    populated = sum(row["populated_instance_valid"] for row in rows)
    ineligible = sum(row["stage7_ineligible_media"] for row in rows)
    return {
        "rows": len(rows),
        "label_counts": dict(sorted(labels.items())),
        "registration_identity_valid": identity_valid,
        "registration_identity_invalid": identity_invalid,
        "unresolved": unresolved,
        "identity_precision_adjudicated": identity_valid / adjudicated if adjudicated else None,
        "identity_valid_rate_conservative": identity_valid / len(rows) if rows else None,
        "identity_invalid_rate": identity_invalid / len(rows) if rows else None,
        "identity_precision_wilson_95_lower": _wilson_lower(identity_valid, adjudicated),
        "populated_instance_valid": populated,
        "populated_instance_rate": populated / len(rows) if rows else None,
        "stage7_ineligible_correct_identity": ineligible,
        "stage7_ineligible_rate": ineligible / len(rows) if rows else None,
    }


def _format_pct(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.1%}"


def _group_metrics(
    rows: list[dict[str, Any]], key: str
) -> dict[str, dict[str, Any]]:
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {name: _metrics(groups[name]) for name in sorted(groups)}


def run(
    *,
    evaluation_dir: Path,
    review_media_dir: Path,
    final_selections_path: Path,
    decisions_path: Path,
    output_dir: Path,
    minimum_primary_identity_precision: float = 0.90,
    maximum_primary_identity_invalid_rate: float = 0.05,
) -> dict[str, Any]:
    paths = {
        "evaluation_success": evaluation_dir / "success.json",
        "evaluation_summary": evaluation_dir / "summary.json",
        "review_rows": review_media_dir / "review_rows.parquet",
        "review_media_success": review_media_dir / "success.json",
        "final_selections": final_selections_path,
        "decisions": decisions_path,
    }
    inputs = {name: sha256_file(path) for name, path in paths.items()}
    config = {
        "minimum_primary_identity_precision": minimum_primary_identity_precision,
        "maximum_primary_identity_invalid_rate": maximum_primary_identity_invalid_rate,
    }
    fingerprint = _request_fingerprint(inputs, config)
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    review_rows = pq.read_table(paths["review_rows"]).to_pylist()
    review_index = {str(row["review_id"]): row for row in review_rows}
    if len(review_index) != len(review_rows):
        raise ValueError("review rows contain duplicate review IDs")
    decisions = _latest_decisions(decisions_path)
    missing = sorted(set(review_index) - set(decisions))
    extra = sorted(set(decisions) - set(review_index))
    if missing or extra:
        raise ValueError(
            f"review is not closed: missing={len(missing)} extra={len(extra)}"
        )
    selections = {
        str(row["pair_id"]): row for row in pq.read_table(final_selections_path).to_pylist()
    }

    joined = []
    for review_id in sorted(review_index):
        review = review_index[review_id]
        decision = decisions[review_id]
        if str(decision.get("conflict_status", "none")) != "none":
            raise ValueError(f"unresolved decision conflict: {review_id}")
        label = str(decision["label"])
        known = _IDENTITY_VALID | _IDENTITY_INVALID | _UNRESOLVED
        if label not in known:
            raise ValueError(f"unknown Stage 6 review label: {label}")
        selection = selections.get(str(review["pair_id"]))
        if selection is None:
            raise ValueError(f"review pair missing from final selections: {review['pair_id']}")
        joined.append(
            {
                **review,
                "review_label": label,
                "decision_id": str(decision["decision_id"]),
                "decision_revision": int(decision["revision"]),
                "decision_comment": str(decision.get("comment") or ""),
                "source_format": str(selection["source_format"]),
                "registration_identity_valid": label in _IDENTITY_VALID,
                "registration_identity_invalid": label in _IDENTITY_INVALID,
                "review_unresolved": label in _UNRESOLVED,
                "populated_instance_valid": label in _POPULATED_VALID,
                "stage7_ineligible_media": label in _STAGE7_INELIGIBLE,
            }
        )

    accepted = [row for row in joined if row["selection_status"] == "accepted"]
    accepted_primary = [row for row in accepted if row["predicted_route"] == "PRIMARY"]
    accepted_fallback = [row for row in accepted if row["predicted_route"] == "FALLBACK"]
    nonaccepted = [row for row in joined if row["selection_status"] != "accepted"]
    primary_metrics = _metrics(accepted_primary)
    fallback_metrics = _metrics(accepted_fallback)
    promotion_checks = {
        "review_complete": len(joined) == len(review_rows),
        "primary_identity_precision_adjudicated": (
            primary_metrics["identity_precision_adjudicated"] is not None
            and primary_metrics["identity_precision_adjudicated"]
            >= minimum_primary_identity_precision
        ),
        "primary_identity_invalid_rate": (
            primary_metrics["identity_invalid_rate"] is not None
            and primary_metrics["identity_invalid_rate"]
            <= maximum_primary_identity_invalid_rate
        ),
    }
    recommendation = (
        "promote_stage6_v1_to_stage7_pilot"
        if all(promotion_checks.values())
        else "tune_stage6_v2_before_stage7_pilot"
    )
    legacy_negative_rows = [
        row for row in joined if row["review_stratum"] == "known_negative_exact_selected"
    ]
    summary = {
        "schema_version": VERSION,
        "decision": recommendation,
        "scope": (
            "Promotes or withholds Stage 6 v1 as a candidate generator for a bounded Stage 7 "
            "pilot; it does not finalize a release or assert corpus-wide prevalence."
        ),
        "review_rows": len(joined),
        "overall_risk_stratified": _metrics(joined),
        "accepted_registration": _metrics(accepted),
        "accepted_primary": primary_metrics,
        "accepted_fallback": fallback_metrics,
        "nonaccepted_review_strata": _metrics(nonaccepted),
        "by_review_stratum": _group_metrics(joined, "review_stratum"),
        "by_source_format": _group_metrics(joined, "source_format"),
        "accepted_primary_by_source_format": _group_metrics(
            accepted_primary, "source_format"
        ),
        "accepted_fallback_by_source_format": _group_metrics(
            accepted_fallback, "source_format"
        ),
        "promotion_checks": promotion_checks,
        "promotion_thresholds": config,
        "legacy_negative_exact_selected": {
            "rows": len(legacy_negative_rows),
            "review_label_counts": dict(
                sorted(Counter(row["review_label"] for row in legacy_negative_rows).items())
            ),
            "interpretation": (
                "These current exact selections were all re-reviewed; disagreement with the "
                "historical negative label is calibration-label noise, not automatically a "
                "current false accept."
            ),
        },
        "renderer_boundary": (
            "Review labels score final relations, not render fidelity. Renderer improvements "
            "must use separately fingerprinted render benchmarks and must not rewrite Stage 6 v1."
        ),
        "release_finalization_allowed": False,
        "stage7_pilot_allowed": recommendation == "promote_stage6_v1_to_stage7_pilot",
        "inputs": inputs,
        "request_fingerprint": fingerprint,
    }

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(joined), stage / "adjudicated_rows.parquet", compression="zstd")
    request = {
        "schema_version": "stage6-production-evaluation-decision-request/v1",
        "implementation": VERSION,
        "inputs": inputs,
        "config": config,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    _write_json(stage / "summary.json", summary)
    primary = summary["accepted_primary"]
    eagle = summary["accepted_primary_by_source_format"].get("eagle", {})
    report = "\n".join(
        [
            "# Stage 6 production evaluation decision",
            "",
            f"**Decision: `{recommendation}`.**",
            "",
            f"- Completed relation decisions: {len(joined):,}/{len(review_rows):,}.",
            f"- Reviewed accepted PRIMARY: {primary['rows']:,}.",
            f"- PRIMARY identity precision (adjudicated): {_format_pct(primary['identity_precision_adjudicated'])}.",
            f"- PRIMARY conservative identity-valid rate: {_format_pct(primary['identity_valid_rate_conservative'])}.",
            f"- PRIMARY populated-instance-valid rate: {_format_pct(primary['populated_instance_rate'])}.",
            f"- Eagle PRIMARY populated-instance-valid: {eagle.get('populated_instance_valid', 0):,}/{eagle.get('rows', 0):,}.",
            f"- FALLBACK identity precision (adjudicated): {_format_pct(fallback_metrics['identity_precision_adjudicated'])}.",
            "",
            "This authorizes a bounded Stage 7 pilot, not release finalization. The review sample is risk-stratified and is not a corpus prevalence estimate. Eagle renderer experiments remain separately fingerprinted v2 work.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    outputs = {
        name: sha256_file(stage / name)
        for name in ("adjudicated_rows.parquet", "request.json", "summary.json", "report.md")
    }
    success = {
        "schema_version": "stage6-production-evaluation-decision-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--review-media-dir", type=Path, required=True)
    parser.add_argument("--final-selections", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-primary-identity-precision", type=float, default=0.90)
    parser.add_argument("--maximum-primary-identity-invalid-rate", type=float, default=0.05)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                evaluation_dir=args.evaluation_dir,
                review_media_dir=args.review_media_dir,
                final_selections_path=args.final_selections,
                decisions_path=args.decisions,
                output_dir=args.output_dir,
                minimum_primary_identity_precision=args.minimum_primary_identity_precision,
                maximum_primary_identity_invalid_rate=args.maximum_primary_identity_invalid_rate,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
