"""Freeze the blinded repeat assignment for the registration-landmark benchmark."""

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

VERSION = "stage7-registration-landmark-repeat/v1"
TASK_ID = "stage7_registration_landmark_repeat_v1"
SPEC_ID = "stage7-registration-landmark-repeat-v1"
ORDER_SEED = "stage7-registration-landmark-repeat-v1/blinded-order"
EXPECTED_SUBJECTS = 16
EXPECTED_PER_STRATUM = 2


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _repeat_subject_id(primary_subject_id: str) -> str:
    digest = hashlib.sha256(f"{VERSION}\0{primary_subject_id}".encode()).hexdigest()[:24]
    return f"landmark_repeat_{digest}"


def _order_key(primary_subject_id: str) -> str:
    return hashlib.sha256(f"{ORDER_SEED}\0{primary_subject_id}".encode()).hexdigest()


def _review_spec() -> dict[str, Any]:
    return {
        "schema_version": "review-spec/v1",
        "spec_id": SPEC_ID,
        "task": {
            "id": TASK_ID,
            "title": "Blinded render-to-photo landmark correspondences",
            "subject_type": "registration_landmark_relation_repeat",
        },
        "subject": {"id_field": "subject_id"},
        "media": [
            {"key": "cad", "uri_field": "cad_uri", "kind": "image", "role": "reference"},
            {"key": "photo", "uri_field": "photo_uri", "kind": "image", "role": "target"},
        ],
        "layout": {"mode": "point_correspondence"},
        "metadata": [],
        "labels": [
            {"value": "in_progress", "title": "Point annotation in progress"},
            {
                "value": "complete",
                "title": "At least four valid point pairs",
                "hotkey": "c",
            },
            {"value": "unusable", "title": "Cannot annotate reliably", "hotkey": "x"},
        ],
        "decision": {
            "revision_required": True,
            "comment": {"enabled": True, "required": False},
            "conflict": {"enabled": True},
        },
        "ordering": {"sort": [{"field": "review_order", "direction": "asc"}]},
    }


def _guidelines() -> str:
    return """# Registration landmark annotation

For each relation, click one precise landmark in the **CAD render**, then click the same physical
landmark in the **raw photograph**. Add 6–8 pairs when possible; four non-collinear pairs are the
minimum. Distribute points across the board and toward its perimeter.

Prefer mounting-hole centers, fiducial centers, exposed pad or through-hole centers, sharp outline
vertices, and distinctive flat silkscreen intersections. Avoid component-body corners, wires,
labels, shadows, and elevated features whose apparent location changes through parallax. Do not
guess: mark a relation unusable when four reliable, spatially distributed pairs are unavailable.

The predicted homography, projected outline, matcher scores, source, format, prior labels, prior
landmarks, and repeat identity are hidden. Drag either pane to pan, use the wheel to zoom, `z` to
undo the latest pair, `c` to complete, and `x` for unusable.
"""


def build_rows(
    primary_assignment: list[dict[str, Any]],
    repeat_subset: list[dict[str, Any]],
    coordinator_context: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    assignment_by_subject = {str(row["subject_id"]): row for row in primary_assignment}
    context_by_subject = {str(row["subject_id"]): row for row in coordinator_context}
    if len(assignment_by_subject) != len(primary_assignment):
        raise ValueError("primary landmark assignment repeats subject IDs")
    if len(context_by_subject) != len(coordinator_context):
        raise ValueError("primary landmark context repeats subject IDs")
    strata = Counter((str(row["source_format"]), str(row["side"])) for row in repeat_subset)
    if len(repeat_subset) != EXPECTED_SUBJECTS:
        raise ValueError(f"expected {EXPECTED_SUBJECTS} repeat subjects")
    if set(strata.values()) != {EXPECTED_PER_STRATUM} or len(strata) != 8:
        raise ValueError(f"repeat subset is not two per format-side stratum: {strata}")

    crosswalk = []
    assignments = []
    for reserved in repeat_subset:
        primary_subject_id = str(reserved["subject_id"])
        primary = assignment_by_subject.get(primary_subject_id)
        context = context_by_subject.get(primary_subject_id)
        if primary is None or context is None:
            raise ValueError(f"repeat subject lacks primary assignment/context: {primary_subject_id}")
        if not bool(context["repeat_subset"]):
            raise ValueError(f"repeat subject was not pre-reserved: {primary_subject_id}")
        repeat_subject_id = _repeat_subject_id(primary_subject_id)
        assignments.append(
            {
                "subject_id": repeat_subject_id,
                "cad_uri": str(primary["cad_uri"]),
                "photo_uri": str(primary["photo_uri"]),
                "review_order": 0,
            }
        )
        crosswalk.append(
            {
                "repeat_subject_id": repeat_subject_id,
                "primary_subject_id": primary_subject_id,
                "review_id": str(reserved["review_id"]),
                "relation_id": str(context["relation_id"]),
                "pair_id": str(context["pair_id"]),
                "source_format": str(reserved["source_format"]),
                "side": str(reserved["side"]),
            }
        )
    assignments.sort(
        key=lambda row: _order_key(
            next(
                item["primary_subject_id"]
                for item in crosswalk
                if item["repeat_subject_id"] == row["subject_id"]
            )
        )
    )
    for index, row in enumerate(assignments, 1):
        row["review_order"] = index
    crosswalk.sort(key=lambda row: str(row["repeat_subject_id"]))
    if len({row["subject_id"] for row in assignments}) != EXPECTED_SUBJECTS:
        raise ValueError("repeat subject IDs are not unique")
    return assignments, crosswalk


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request = json.loads((output_dir / "request.json").read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed landmark repeat assignment has another fingerprint")
    success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    for relative, digest in success["outputs"].items():
        path = output_dir / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"landmark repeat output checksum mismatch: {path}")
    return success


def run(
    *,
    primary_dir: Path,
    completion_dir: Path,
    output_dir: Path,
    code_revision: str,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "primary_assignment": primary_dir / "review_assignment.parquet",
        "repeat_subset": primary_dir / "repeat_subset.parquet",
        "coordinator_context": primary_dir / "coordinator_context.parquet",
        "primary_success": primary_dir / "success.json",
        "completion_summary": completion_dir / "summary.json",
        "completion_success": completion_dir / "success.json",
    }
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    completion = json.loads(input_paths["completion_summary"].read_text(encoding="utf-8"))
    if int(completion["final_subject_count"]) != 80 or int(completion["unresolved_subject_count"]):
        raise ValueError("primary landmark annotation is not complete")
    assignment, crosswalk = build_rows(
        pq.read_table(input_paths["primary_assignment"]).to_pylist(),
        pq.read_table(input_paths["repeat_subset"]).to_pylist(),
        pq.read_table(input_paths["coordinator_context"]).to_pylist(),
    )
    primary_success = json.loads(input_paths["primary_success"].read_text(encoding="utf-8"))
    for row in assignment:
        for field in ("cad_uri", "photo_uri"):
            prefix = "media://registration-landmarks/"
            uri = str(row[field])
            if not uri.startswith(prefix):
                raise ValueError(f"unexpected landmark media URI: {uri}")
            relative = uri.removeprefix(prefix)
            expected = primary_success["outputs"].get(relative)
            path = primary_dir / relative
            if not expected or not path.is_file() or sha256_file(path) != expected:
                raise ValueError(f"landmark repeat media is not checksum-bound: {path}")
    config = {
        "order_seed": ORDER_SEED,
        "subjects": EXPECTED_SUBJECTS,
        "per_format_side_stratum": EXPECTED_PER_STRATUM,
        "prior_labels_visible": False,
        "prior_landmarks_visible": False,
        "repeat_identity_visible": False,
        "media_reused_by_checksum": True,
        "code_revision": code_revision,
    }
    payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(assignment), stage / "review_assignment.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(crosswalk), stage / "repeat_crosswalk.parquet", compression="zstd")
    _write_json(stage / "review_spec.json", _review_spec())
    (stage / "review_guidelines.md").write_text(_guidelines(), encoding="utf-8")
    _write_json(
        stage / "summary.json",
        {
            "schema_version": VERSION,
            "request_fingerprint": fingerprint,
            "subjects": len(assignment),
            "by_format_side": dict(
                sorted(Counter(f"{r['source_format']}:{r['side']}" for r in crosswalk).items())
            ),
            "primary_annotation_completed_at": completion["completed_at"],
            "primary_annotation_decision_checksums": completion["decision_authority_checksums"],
            "config": config,
            "inputs": inputs,
        },
    )
    _write_json(
        stage / "request.json",
        {"schema_version": f"{VERSION}-request", **payload, "request_fingerprint": fingerprint},
    )
    output_names = [
        "review_assignment.parquet",
        "repeat_crosswalk.parquet",
        "review_spec.json",
        "review_guidelines.md",
        "summary.json",
        "request.json",
    ]
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "outputs": {name: sha256_file(stage / name) for name in output_names},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-dir", type=Path, required=True)
    parser.add_argument("--completion-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                primary_dir=args.primary_dir,
                completion_dir=args.completion_dir,
                output_dir=args.output_dir,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
