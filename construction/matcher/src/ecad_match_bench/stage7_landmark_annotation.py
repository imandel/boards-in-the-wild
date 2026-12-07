"""Freeze a blinded landmark-correspondence annotation benchmark and its media."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import stat
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "stage7-registration-landmark-annotation/v1"
TASK_ID = "stage7_registration_landmark_annotation_v1"
SPEC_ID = "stage7-registration-landmark-annotation-v1"
SEED = "stage7-registration-landmark-annotation-v1/primary-sample"
REPEAT_SEED = "stage7-registration-landmark-annotation-v1/repeat-subset"
STRICT_GOOD = "correct_populated_board_instance"
QUOTA_PER_STRATUM = 10
REPEAT_PER_STRATUM = 2
EXPECTED_STRATA = 8
EXPECTED_SUBJECTS = 80
PHOTO_FRAME = "matcher_cv2_imread_unchanged_png/v1"
CAD_FRAME = "registration_render_pixels/v1"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _subject_id(review_id: str) -> str:
    digest = hashlib.sha256(f"{VERSION}\0{review_id}".encode()).hexdigest()[:24]
    return f"landmark_annotation_{digest}"


def _order_key(seed: str, review_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{review_id}".encode()).hexdigest()


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"unsupported image shape: {image.shape}")


def _decode_unchanged(content: bytes, *, role: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"{role}_decode_failed")
    return _as_bgr(image)


def _encode_png(image: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise ValueError("png_encode_failed")
    return encoded.tobytes()


def _relative_path_bytes(row: dict[str, Any]) -> bytes:
    encoded = str(row.get("path_bytes_b64") or "")
    if encoded:
        try:
            return base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError("invalid catalog path_bytes_b64") from exc
    return os.fsencode(str(row["relative_path"]))


def _manifested_source_path(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    logical_root = str(row["logical_root_id"])
    root = roots.get(logical_root)
    if root is None:
        raise ValueError(f"no runtime root configured for {logical_root}")
    root_bytes = os.path.abspath(os.fsencode(root))
    relative = _relative_path_bytes(row)
    if os.path.isabs(relative) or any(part == b".." for part in relative.split(b"/")):
        raise ValueError("catalog relative path is not lexically contained")
    candidate = os.path.abspath(os.path.join(root_bytes, relative))
    if os.path.commonpath((root_bytes, candidate)) != root_bytes:
        raise ValueError("catalog relative path escapes its logical root")
    observed = os.lstat(candidate)
    if not stat.S_ISREG(observed.st_mode):
        raise ValueError("manifested source is not a regular file")
    if observed.st_size != int(row["catalog_size_bytes"]):
        raise ValueError("manifested source size drift")
    if observed.st_mtime_ns != int(row["catalog_mtime_ns"]):
        raise ValueError("manifested source mtime drift")
    return Path(os.fsdecode(candidate))


def _review_spec() -> dict[str, Any]:
    return {
        "schema_version": "review-spec/v1",
        "spec_id": SPEC_ID,
        "task": {
            "id": TASK_ID,
            "title": "Blinded render-to-photo landmark correspondences",
            "subject_type": "registration_landmark_relation",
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
            {"value": "complete", "title": "At least four valid point pairs", "hotkey": "c"},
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

The photograph is a lossless PNG materialization of the matcher OpenCV decode frame. The predicted
homography, projected outline, matcher scores, source, format, and prior review labels are hidden.
Every completed pair is saved immediately to an append-only server authority. Drag either pane to
pan, use the wheel to zoom, `z` to undo the latest pair, `c` to complete, and `x` for unusable.
"""


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete landmark-annotation output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed landmark-annotation output has another fingerprint")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"landmark-annotation checksum mismatch: {path}")
    return success


def run(
    *,
    final_labels_path: Path,
    final_success_path: Path,
    evaluation_candidates_path: Path,
    evaluation_success_path: Path,
    legacy_roots: dict[str, Path],
    output_dir: Path,
    code_revision: str,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "final_labels": final_labels_path,
        "final_success": final_success_path,
        "evaluation_candidates": evaluation_candidates_path,
        "evaluation_success": evaluation_success_path,
    }
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    config = {
        "selection": "strict-good adjudicated relations from frozen leakage-clean evaluation/v1",
        "quota_per_format_side": QUOTA_PER_STRATUM,
        "expected_strata": EXPECTED_STRATA,
        "expected_subjects": EXPECTED_SUBJECTS,
        "seed": SEED,
        "repeat_subset_per_stratum": REPEAT_PER_STRATUM,
        "repeat_seed": REPEAT_SEED,
        "photo_coordinate_frame": PHOTO_FRAME,
        "cad_coordinate_frame": CAD_FRAME,
        "predicted_homography_visible": False,
        "code_revision": code_revision,
    }
    fingerprint_payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    final_rows = pq.read_table(final_labels_path).to_pylist()
    candidates = pq.read_table(evaluation_candidates_path).to_pylist()
    candidate_by_review = {str(row["review_id"]): row for row in candidates}
    if len(candidate_by_review) != len(candidates):
        raise ValueError("evaluation candidates repeat review IDs")
    eligible: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for final in final_rows:
        if str(final["final_label"]) != STRICT_GOOD:
            continue
        review_id = str(final["review_id"])
        candidate = candidate_by_review.get(review_id)
        if candidate is None:
            raise ValueError(f"strict-good relation lacks evaluation candidate: {review_id}")
        if str(candidate["source_format"]) != str(final["source_format"]):
            raise ValueError("format differs between final labels and evaluation candidates")
        if str(candidate["side"]) != str(final["side"]):
            raise ValueError("side differs between final labels and evaluation candidates")
        eligible[(str(final["source_format"]), str(final["side"]))].append(candidate)
    if len(eligible) != EXPECTED_STRATA:
        raise ValueError(f"expected {EXPECTED_STRATA} eligible format-side strata, got {len(eligible)}")

    selected = []
    repeat_ids = set()
    for stratum, rows in sorted(eligible.items()):
        ordered = sorted(rows, key=lambda row: _order_key(SEED, str(row["review_id"])))
        if len(ordered) < QUOTA_PER_STRATUM:
            raise ValueError(f"stratum {stratum} has fewer than {QUOTA_PER_STRATUM} relations")
        chosen = ordered[:QUOTA_PER_STRATUM]
        selected.extend(chosen)
        repeat_ordered = sorted(
            chosen, key=lambda row: _order_key(REPEAT_SEED, str(row["review_id"]))
        )
        repeat_ids.update(str(row["review_id"]) for row in repeat_ordered[:REPEAT_PER_STRATUM])
    if len(selected) != EXPECTED_SUBJECTS:
        raise ValueError(f"expected {EXPECTED_SUBJECTS} selected relations, got {len(selected)}")
    if len({str(row["review_id"]) for row in selected}) != len(selected):
        raise ValueError("landmark annotation selection repeats review IDs")

    ordered_selected = sorted(
        selected, key=lambda row: _order_key(f"{SEED}/review-order", str(row["review_id"]))
    )
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    assets = stage / "assets"
    assets.mkdir(parents=True)
    assignments = []
    contexts = []
    source_manifest = []
    repeat_rows = []
    asset_outputs = []
    for order, row in enumerate(ordered_selected, 1):
        review_id = str(row["review_id"])
        subject_id = _subject_id(review_id)
        source_path = _manifested_source_path(row, legacy_roots)
        photo_content = source_path.read_bytes()
        photo_content_sha256 = _digest_bytes(photo_content)
        photo = _decode_unchanged(photo_content, role="photo")
        expected_shape = (int(row["photo_height"]), int(row["photo_width"]))
        if photo.shape[:2] != expected_shape:
            raise ValueError(
                f"photo decode shape differs from frozen matcher frame for {review_id}: "
                f"{photo.shape[:2]} != {expected_shape}"
            )
        photo_png = _encode_png(photo)
        photo_name = f"{subject_id}__photo.png"
        (assets / photo_name).write_bytes(photo_png)

        render_path = Path(str(row["render_path"]))
        observed_render = os.lstat(render_path)
        if not stat.S_ISREG(observed_render.st_mode):
            raise ValueError(f"render is not regular for {review_id}")
        render_content = render_path.read_bytes()
        if _digest_bytes(render_content) != str(row["render_sha256"]):
            raise ValueError(f"render checksum mismatch for {review_id}")
        render = _decode_unchanged(render_content, role="render")
        render_png = _encode_png(render)
        cad_name = f"{subject_id}__cad.png"
        (assets / cad_name).write_bytes(render_png)
        asset_outputs.extend([f"assets/{cad_name}", f"assets/{photo_name}"])

        assignments.append(
            {
                "subject_id": subject_id,
                "cad_uri": f"media://registration-landmarks/assets/{cad_name}",
                "photo_uri": f"media://registration-landmarks/assets/{photo_name}",
                "review_order": order,
            }
        )
        contexts.append(
            {
                "subject_id": subject_id,
                "review_id": review_id,
                "relation_id": str(row["relation_id"]),
                "pair_id": str(row["pair_id"]),
                "normalized_subject_id": str(row["normalized_subject_id"]),
                "source_format": str(row["source_format"]),
                "side": str(row["side"]),
                "logical_root_id": str(row["logical_root_id"]),
                "photo_file_location_id": str(row["photo_file_location_id"]),
                "photo_content_sha256": photo_content_sha256,
                "photo_frame_png_sha256": _digest_bytes(photo_png),
                "photo_width": photo.shape[1],
                "photo_height": photo.shape[0],
                "render_sha256": str(row["render_sha256"]),
                "cad_frame_png_sha256": _digest_bytes(render_png),
                "cad_width": render.shape[1],
                "cad_height": render.shape[0],
                "predicted_q75_homography_json": str(row["q75_homography_json"]),
                "predicted_homography_visible_to_annotator": False,
                "repeat_subset": review_id in repeat_ids,
            }
        )
        source_manifest.append(
            {
                "subject_id": subject_id,
                "source_snapshot_id": str(row["source_snapshot_id"]),
                "photo_file_location_id": str(row["photo_file_location_id"]),
                "logical_root_id": str(row["logical_root_id"]),
                "relative_path": str(row["relative_path"]),
                "path_bytes_b64": str(row.get("path_bytes_b64") or ""),
                "catalog_size_bytes": int(row["catalog_size_bytes"]),
                "catalog_mtime_ns": int(row["catalog_mtime_ns"]),
                "content_sha256": photo_content_sha256,
                "purpose": "registration_landmark_annotation_v1",
                "output_namespace": output_dir.name,
                "preflight_status": "lexically_contained_regular_catalog_stat_match",
            }
        )
        if review_id in repeat_ids:
            repeat_rows.append(
                {
                    "subject_id": subject_id,
                    "review_id": review_id,
                    "source_format": str(row["source_format"]),
                    "side": str(row["side"]),
                    "secondary_status": "reserved_not_in_primary_assignment",
                }
            )

    pq.write_table(
        pa.Table.from_pylist(assignments), stage / "review_assignment.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(sorted(contexts, key=lambda row: row["subject_id"])),
        stage / "coordinator_context.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(sorted(source_manifest, key=lambda row: row["subject_id"])),
        stage / "source_manifest.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(sorted(repeat_rows, key=lambda row: row["subject_id"])),
        stage / "repeat_subset.parquet",
        compression="zstd",
    )
    _write_json(stage / "review_spec.json", _review_spec())
    (stage / "review_guidelines.md").write_text(_guidelines(), encoding="utf-8")
    by_stratum = Counter(f"{row['source_format']}:{row['side']}" for row in contexts)
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "subjects": len(assignments),
        "by_format_side": dict(sorted(by_stratum.items())),
        "repeat_subset_subjects": len(repeat_rows),
        "strict_good_source_pool": sum(len(rows) for rows in eligible.values()),
        "photo_coordinate_frame": PHOTO_FRAME,
        "cad_coordinate_frame": CAD_FRAME,
        "predicted_homography_visible": False,
        "source_files_content_hashed": len(source_manifest),
        "source_writes": False,
        "paper_files_modified": False,
        "inputs": inputs,
        "config": config,
    }
    _write_json(stage / "summary.json", summary)
    report = "\n".join(
        [
            "# Stage 7 registration landmark annotation v1",
            "",
            f"- Primary relations: {len(assignments)} ({QUOTA_PER_STRATUM} per format-side stratum).",
            f"- Reserved repeatability subset: {len(repeat_rows)} ({REPEAT_PER_STRATUM} per stratum).",
            "- Source pool: final-adjudicated strict-good relations from the frozen 600-relation evaluation.",
            "- Annotator media: exact registration render and lossless matcher-frame photo PNG.",
            "- Predicted homographies, overlays, scores, routes, format, source, and prior labels are hidden.",
            "- Source reads were exact, manifest-bound, lexically contained, stat-checked, and content-hashed.",
            "- No paper source or accepted-set membership was changed.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    request = {
        "schema_version": "stage7-registration-landmark-annotation-request/v1",
        **fingerprint_payload,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    output_names = [
        "review_assignment.parquet",
        "coordinator_context.parquet",
        "source_manifest.parquet",
        "repeat_subset.parquet",
        "review_spec.json",
        "review_guidelines.md",
        "summary.json",
        "report.md",
        "request.json",
        *sorted(asset_outputs),
    ]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": "stage7-registration-landmark-annotation-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
        "subjects": len(assignments),
        "repeat_subset_subjects": len(repeat_rows),
        "paper_files_modified": False,
    }
    _write_json(stage / "success.json", success)
    for path in stage.rglob("*"):
        os.chmod(path, 0o770 if path.is_dir() else 0o660)
    os.chmod(stage, 0o770)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def _parse_roots(values: list[str]) -> dict[str, Path]:
    roots = {}
    for value in values:
        if "=" not in value:
            raise ValueError("legacy roots are LOGICAL_ROOT=/absolute/path")
        name, path = value.split("=", 1)
        if not name or not os.path.isabs(path):
            raise ValueError("legacy roots require a name and absolute path")
        roots[name] = Path(path)
    return roots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-labels", type=Path, required=True)
    parser.add_argument("--final-success", type=Path, required=True)
    parser.add_argument("--evaluation-candidates", type=Path, required=True)
    parser.add_argument("--evaluation-success", type=Path, required=True)
    parser.add_argument("--legacy-root", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                final_labels_path=args.final_labels,
                final_success_path=args.final_success,
                evaluation_candidates_path=args.evaluation_candidates,
                evaluation_success_path=args.evaluation_success,
                legacy_roots=_parse_roots(args.legacy_root),
                output_dir=args.output_dir,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
