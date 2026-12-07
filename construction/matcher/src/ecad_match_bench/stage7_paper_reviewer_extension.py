"""Freeze an additional blinded reviewer assignment for a completed evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "stage7-paper-reviewer-extension/v1"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verify(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    request_path = output_dir / "request.json"
    if not success_path.is_file() or not request_path.is_file():
        raise FileExistsError(f"incomplete reviewer extension exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed reviewer extension has another fingerprint")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"reviewer extension checksum mismatch: {path}")
    return success


def run(
    *,
    evaluation_candidates_path: Path,
    evaluation_success_path: Path,
    reviewer1_assignment_path: Path,
    reviewer2_assignment_path: Path,
    reviewer_id: str,
    output_dir: Path,
    code_revision: str,
) -> dict[str, Any]:
    if not reviewer_id or any(character in reviewer_id for character in "\r\n\0"):
        raise ValueError("reviewer ID must be a nonempty single-line string")
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "evaluation_candidates": evaluation_candidates_path,
        "evaluation_success": evaluation_success_path,
        "reviewer1_assignment": reviewer1_assignment_path,
        "reviewer2_assignment": reviewer2_assignment_path,
    }
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    config = {
        "reviewer_id": reviewer_id,
        "order_seed": f"stage7-paper-evaluation-v1/{reviewer_id}/blinded-order/v1",
        "code_revision": code_revision,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            {"implementation": VERSION, "inputs": inputs, "config": config},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify(output_dir, fingerprint)

    candidates = pq.read_table(
        evaluation_candidates_path, columns=["review_id", "overview_uri"]
    ).to_pylist()
    reviewer1 = pq.read_table(reviewer1_assignment_path).to_pylist()
    reviewer2 = pq.read_table(reviewer2_assignment_path).to_pylist()
    subject_ids = {str(row["review_id"]) for row in candidates}
    if len(subject_ids) != len(candidates):
        raise ValueError("evaluation candidates contain duplicate review IDs")
    if subject_ids != {str(row["review_id"]) for row in reviewer1}:
        raise ValueError("reviewer 1 assignment subject closure failed")
    if subject_ids != {str(row["review_id"]) for row in reviewer2}:
        raise ValueError("reviewer 2 assignment subject closure failed")
    ordered = sorted(
        candidates,
        key=lambda row: hashlib.sha256(
            f"{config['order_seed']}\0{row['review_id']}".encode()
        ).hexdigest(),
    )
    assignment = [
        {
            "review_id": str(row["review_id"]),
            "overview_uri": str(row["overview_uri"]),
            "review_status": "unresolved",
            "review_order": index,
        }
        for index, row in enumerate(ordered, 1)
    ]
    sequence = [row["review_id"] for row in assignment]
    if sequence == [row["review_id"] for row in sorted(reviewer1, key=lambda row: row["review_order"])]:
        raise ValueError("additional reviewer order duplicates reviewer 1")
    if sequence == [row["review_id"] for row in sorted(reviewer2, key=lambda row: row["review_order"])]:
        raise ValueError("additional reviewer order duplicates reviewer 2")

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    assignment_path = stage / "reviewer_assignment.parquet"
    pq.write_table(pa.Table.from_pylist(assignment), assignment_path, compression="zstd")
    request = {
        "schema_version": "stage7-paper-reviewer-extension-request/v1",
        "implementation": VERSION,
        "inputs": inputs,
        "config": config,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "reviewer_id": reviewer_id,
        "subjects": len(assignment),
        "fully_overlaps_original_evaluation": True,
        "independent_deterministic_order": True,
        "predictions_and_prior_decisions_in_assignment": False,
        "media_namespace": "stage7_paper_evaluation_v1",
    }
    _write_json(stage / "summary.json", summary)
    outputs = {
        name: sha256_file(stage / name)
        for name in ("reviewer_assignment.parquet", "request.json", "summary.json")
    }
    success = {
        "schema_version": "stage7-paper-reviewer-extension-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-candidates", type=Path, required=True)
    parser.add_argument("--evaluation-success", type=Path, required=True)
    parser.add_argument("--reviewer1-assignment", type=Path, required=True)
    parser.add_argument("--reviewer2-assignment", type=Path, required=True)
    parser.add_argument("--reviewer-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                evaluation_candidates_path=args.evaluation_candidates,
                evaluation_success_path=args.evaluation_success,
                reviewer1_assignment_path=args.reviewer1_assignment,
                reviewer2_assignment_path=args.reviewer2_assignment,
                reviewer_id=args.reviewer_id,
                output_dir=args.output_dir,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
