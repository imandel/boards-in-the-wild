"""Freeze the 4,697-relation accepted-mapping v2 set."""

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

VERSION = "stage7-accepted-mappings/v2"
POLICY_ID = "paper-accepted-mappings/v2"
BASE_POLICY_ID = "primary-single-populated-delta002-singleton/v1"
EXPANSION_POLICY_ID = "reviewed-multiboard-populated-instance-expansion/v1"
PROMOTED_LABEL = "correct_populated_board_instance"


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def final_decisions(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        subject_id = str(row["subject_id"])
        revision = int(row["revision"])
        previous = result.get(subject_id)
        if previous is None or revision > int(previous["revision"]):
            result[subject_id] = row
        elif revision == int(previous["revision"]) and str(row["decision_id"]) != str(
            previous["decision_id"]
        ):
            raise ValueError(f"duplicate final revision for {subject_id}")
    for subject_id, row in result.items():
        if str(row["conflict_status"]) != "none":
            raise ValueError(f"open final decision conflict for {subject_id}")
    return result


def compose_rows(
    *,
    base_members: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    crosswalk: list[dict[str, Any]],
    multiboard_candidates: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    design_metrics: list[dict[str, Any]],
    expected_base: int,
    expected_promoted: int,
    expected_nonpromoted: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    candidate_by_relation = {str(row["relation_id"]): row for row in candidates}
    crosswalk_by_relation = {str(row["relation_id"]): row for row in crosswalk}
    multiboard_by_review = {str(row["review_id"]): row for row in multiboard_candidates}
    metric_by_object = {str(row["normalized_object_id"]): row for row in design_metrics}
    if len(candidate_by_relation) != len(candidates):
        raise ValueError("candidate relation IDs are not unique")
    if len(crosswalk_by_relation) != len(crosswalk):
        raise ValueError("crosswalk relation IDs are not unique")
    if len(multiboard_by_review) != len(multiboard_candidates):
        raise ValueError("multiboard review IDs are not unique")
    if len(metric_by_object) != len(design_metrics):
        raise ValueError("design metric object IDs are not unique")
    if len(base_members) != expected_base:
        raise ValueError(f"base accepted count mismatch: {len(base_members)}")

    base_ids = {str(row["relation_id"]) for row in base_members}
    if len(base_ids) != len(base_members):
        raise ValueError("base accepted relation IDs are not unique")
    missing_base = base_ids - set(candidate_by_relation)
    if missing_base:
        raise ValueError(f"base accepted relations missing from candidates: {len(missing_base)}")

    finals = final_decisions(decisions)
    if set(finals) != set(multiboard_by_review):
        raise ValueError("final decisions do not close over the multiboard cohort")
    promoted_reviews = {
        review_id for review_id, row in finals.items() if str(row["label"]) == PROMOTED_LABEL
    }
    if len(promoted_reviews) != expected_promoted:
        raise ValueError(f"promoted multiboard count mismatch: {len(promoted_reviews)}")
    if len(finals) - len(promoted_reviews) != expected_nonpromoted:
        raise ValueError("nonpromoted multiboard count mismatch")

    promoted_ids = {
        str(multiboard_by_review[review_id]["relation_id"])
        for review_id in promoted_reviews
    }
    if base_ids & promoted_ids:
        raise ValueError("base and expansion accepted relations overlap")
    missing_expansion = promoted_ids - set(candidate_by_relation)
    if missing_expansion:
        raise ValueError(
            f"expansion accepted relations missing from candidates: {len(missing_expansion)}"
        )

    base_member_by_relation = {
        str(row["relation_id"]): row for row in base_members
    }
    review_by_relation = {
        str(row["relation_id"]): review_id
        for review_id, row in multiboard_by_review.items()
    }

    def enriched(
        relation_id: str,
        *,
        cohort: str,
        acceptance_policy_id: str | None,
        review_id: str | None,
        decision: dict[str, Any] | None,
        accepted: bool,
    ) -> dict[str, Any]:
        candidate = dict(candidate_by_relation[relation_id])
        relation_crosswalk = crosswalk_by_relation.get(relation_id)
        if relation_crosswalk is None:
            raise ValueError(f"missing relation crosswalk for {relation_id}")
        object_id = str(candidate["normalized_object_id"])
        metric = metric_by_object.get(object_id)
        if metric is None:
            raise ValueError(f"missing design metric for {object_id}")
        result = {
            **candidate,
            "stage7_instance_cluster_id": str(
                relation_crosswalk["stage7_instance_cluster_id"]
            ),
            "board_polygon_json": str(relation_crosswalk["candidate_polygon_json"]),
            "source_format_raw": str(relation_crosswalk["source_format"]),
            "source_format": str(metric["source_format"]),
            "source_group": str(metric["source_group"]),
            "accepted_set_policy_id": POLICY_ID if accepted else None,
            "acceptance_cohort": cohort,
            "acceptance_policy_id": acceptance_policy_id,
            "direct_review_id": review_id,
            "direct_decision_id": (
                str(decision["decision_id"]) if decision is not None else None
            ),
            "direct_decision_label": (
                str(decision["label"]) if decision is not None else None
            ),
            "accepted_mapping": accepted,
        }
        return result

    accepted_rows: list[dict[str, Any]] = []
    for relation_id in sorted(base_ids):
        base = base_member_by_relation[relation_id]
        if str(base["paper_policy_id"]) != BASE_POLICY_ID:
            raise ValueError("unexpected base policy ID")
        accepted_rows.append(
            enriched(
                relation_id,
                cohort="base_policy_v1",
                acceptance_policy_id=BASE_POLICY_ID,
                review_id=None,
                decision=None,
                accepted=True,
            )
        )
    for relation_id in sorted(promoted_ids):
        review_id = review_by_relation[relation_id]
        accepted_rows.append(
            enriched(
                relation_id,
                cohort="direct_multiboard_review_v1",
                acceptance_policy_id=EXPANSION_POLICY_ID,
                review_id=review_id,
                decision=finals[review_id],
                accepted=True,
            )
        )
    accepted_rows.sort(key=lambda row: str(row["relation_id"]))

    nonpromoted_rows: list[dict[str, Any]] = []
    for review_id in sorted(set(finals) - promoted_reviews):
        relation_id = str(multiboard_by_review[review_id]["relation_id"])
        nonpromoted_rows.append(
            enriched(
                relation_id,
                cohort="direct_multiboard_review_v1",
                acceptance_policy_id=None,
                review_id=review_id,
                decision=finals[review_id],
                accepted=False,
            )
        )
    nonpromoted_rows.sort(key=lambda row: str(row["relation_id"]))

    if len(accepted_rows) != expected_base + expected_promoted:
        raise ValueError("accepted set does not close over base plus expansion")
    if len({str(row["pair_id"]) for row in accepted_rows}) != len(accepted_rows):
        raise ValueError("accepted pair IDs are not unique")
    if len({str(row["stage7_instance_cluster_id"]) for row in accepted_rows}) != len(
        accepted_rows
    ):
        raise ValueError("accepted spatial cluster IDs are not unique")

    counts = {
        "accepted_mappings": len(accepted_rows),
        "base_policy_mappings": expected_base,
        "direct_review_promotions": expected_promoted,
        "reviewed_nonpromoted_mappings": len(nonpromoted_rows),
        "accepted_photo_locations": len(
            {str(row["photo_file_location_id"]) for row in accepted_rows}
        ),
        "accepted_normalized_objects": len(
            {str(row["normalized_object_id"]) for row in accepted_rows}
        ),
        "accepted_spatial_clusters": len(
            {str(row["stage7_instance_cluster_id"]) for row in accepted_rows}
        ),
        "accepted_source_groups": len(
            {str(row["source_group"]) for row in accepted_rows}
        ),
        "accepted_formats": dict(
            sorted(Counter(str(row["source_format"]) for row in accepted_rows).items())
        ),
        "direct_review_label_counts": dict(
            sorted(Counter(str(row["label"]) for row in finals.values()).items())
        ),
    }
    return accepted_rows, nonpromoted_rows, counts


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request = json.loads((output_dir / "request.json").read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed accepted-mapping output has another fingerprint")
    success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    for relative, expected in success["outputs"].items():
        path = output_dir / relative
        if not path.is_file() or _sha256_file(path) != expected:
            raise ValueError(f"accepted-mapping checksum mismatch: {path}")
    return success


def build(
    *,
    base_members_path: Path,
    candidates_path: Path,
    crosswalk_path: Path,
    multiboard_candidates_path: Path,
    decisions_path: Path,
    design_metrics_path: Path,
    base_receipt_path: Path,
    multiboard_cohort_receipt_path: Path,
    multiboard_completion_receipt_path: Path,
    output_dir: Path,
    expected_base: int,
    expected_promoted: int,
    expected_nonpromoted: int,
    code_revision: str,
) -> dict[str, Any]:
    if not code_revision or any(
        character not in "0123456789abcdef" for character in code_revision
    ):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "base_members": base_members_path,
        "candidates": candidates_path,
        "crosswalk": crosswalk_path,
        "multiboard_candidates": multiboard_candidates_path,
        "decisions": decisions_path,
        "design_metrics": design_metrics_path,
        "base_receipt": base_receipt_path,
        "multiboard_cohort_receipt": multiboard_cohort_receipt_path,
        "multiboard_completion_receipt": multiboard_completion_receipt_path,
    }
    inputs = {name: _sha256_file(path) for name, path in input_paths.items()}
    config = {
        "policy_id": POLICY_ID,
        "base_policy_id": BASE_POLICY_ID,
        "expansion_policy_id": EXPANSION_POLICY_ID,
        "promoted_label": PROMOTED_LABEL,
        "expected_base": expected_base,
        "expected_promoted": expected_promoted,
        "expected_nonpromoted": expected_nonpromoted,
        "code_revision": code_revision,
    }
    payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    base_receipt = json.loads(base_receipt_path.read_text(encoding="utf-8"))
    if int(base_receipt["accepted_relations"]) != expected_base:
        raise ValueError("base receipt accepted count mismatch")
    if (
        base_receipt["artifact_checksums"]["accepted_relations.parquet"]
        != inputs["base_members"]
    ):
        raise ValueError("base receipt does not bind the supplied accepted members")
    if (
        base_receipt["artifact_checksums"]["design_metrics.parquet"]
        != inputs["design_metrics"]
    ):
        raise ValueError("base receipt does not bind the supplied design metrics")

    cohort_receipt = json.loads(
        multiboard_cohort_receipt_path.read_text(encoding="utf-8")
    )
    if int(cohort_receipt["review_rows"]) != expected_promoted + expected_nonpromoted:
        raise ValueError("multiboard cohort receipt row count mismatch")
    if (
        cohort_receipt["outputs"]["evaluation_candidates.parquet"]
        != inputs["multiboard_candidates"]
    ):
        raise ValueError("cohort receipt does not bind the supplied multiboard candidates")

    completion = json.loads(multiboard_completion_receipt_path.read_text(encoding="utf-8"))
    completion = json.loads(multiboard_completion_receipt_path.read_text(encoding="utf-8"))
    if int(completion["final_subject_count"]) != expected_promoted + expected_nonpromoted:
        raise ValueError("completion receipt subject count mismatch")
    if int(completion["unresolved_subject_count"]) != 0 or int(
        completion["open_conflict_count"]
    ) != 0:
        raise ValueError("multiboard completion receipt is not conflict-free and complete")
    if (
        completion["decision_authority_checksums"]["decisions.parquet"]
        != inputs["decisions"]
    ):
        raise ValueError("completion receipt does not bind the supplied decisions")
    if int(completion["final_label_counts"][PROMOTED_LABEL]) != expected_promoted:
        raise ValueError("completion receipt promoted-label count mismatch")

    accepted_rows, nonpromoted_rows, counts = compose_rows(
        base_members=pq.read_table(base_members_path).to_pylist(),
        candidates=pq.read_table(candidates_path).to_pylist(),
        crosswalk=pq.read_table(crosswalk_path).to_pylist(),
        multiboard_candidates=pq.read_table(multiboard_candidates_path).to_pylist(),
        decisions=pq.read_table(decisions_path).to_pylist(),
        design_metrics=pq.read_table(design_metrics_path).to_pylist(),
        expected_base=expected_base,
        expected_promoted=expected_promoted,
        expected_nonpromoted=expected_nonpromoted,
    )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(accepted_rows),
        stage / "accepted_mappings.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(nonpromoted_rows),
        stage / "reviewed_nonpromoted_mappings.parquet",
        compression="zstd",
    )
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "accepted_set_policy_id": POLICY_ID,
        "counts": counts,
        "inputs": inputs,
        "config": config,
        "supersedes_membership_artifact": (
            "corpus_characterization_accepted_relations_v2/accepted_relations.parquet"
        ),
        "base_set_preserved_immutable": True,
        "reviewed_failures_preserved": True,
    }
    _write_json(stage / "summary.json", summary)
    _write_json(
        stage / "request.json",
        {
            "schema_version": f"{VERSION}-request",
            **payload,
            "request_fingerprint": fingerprint,
        },
    )
    output_names = [
        "accepted_mappings.parquet",
        "reviewed_nonpromoted_mappings.parquet",
        "summary.json",
        "request.json",
    ]
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "accepted_set_policy_id": POLICY_ID,
        "accepted_mappings": len(accepted_rows),
        "outputs": {name: _sha256_file(stage / name) for name in output_names},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-members", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--crosswalk", type=Path, required=True)
    parser.add_argument("--multiboard-candidates", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--design-metrics", type=Path, required=True)
    parser.add_argument("--base-receipt", type=Path, required=True)
    parser.add_argument("--multiboard-cohort-receipt", type=Path, required=True)
    parser.add_argument("--multiboard-completion-receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-base", type=int, default=4319)
    parser.add_argument("--expected-promoted", type=int, default=378)
    parser.add_argument("--expected-nonpromoted", type=int, default=32)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                base_members_path=args.base_members,
                candidates_path=args.candidates,
                crosswalk_path=args.crosswalk,
                multiboard_candidates_path=args.multiboard_candidates,
                decisions_path=args.decisions,
                design_metrics_path=args.design_metrics,
                base_receipt_path=args.base_receipt,
                multiboard_cohort_receipt_path=args.multiboard_cohort_receipt,
                multiboard_completion_receipt_path=args.multiboard_completion_receipt,
                output_dir=args.output_dir,
                expected_base=args.expected_base,
                expected_promoted=args.expected_promoted,
                expected_nonpromoted=args.expected_nonpromoted,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
