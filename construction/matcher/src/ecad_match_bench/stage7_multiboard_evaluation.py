"""Freeze all otherwise-qualified multi-board Stage 7 relations for blinded review."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.stage7_paper_evaluation import (
    _blinded_overview,
    _hash_order,
    _stable_id,
    _write_json,
)
from ecad_match_bench.stage7_pilot import (
    _as_bgr,
    _derive_geometry,
    _exact_source_path,
    _matrix_json,
    _polygon_json,
)

VERSION = "stage7-multiboard-candidate-evaluation/v1"
TASK_ID = "stage7_multiboard_candidate_evaluation_v1"
SPEC_ID = "stage7-multiboard-candidate-evaluation-v1"
SEED = "stage7-multiboard-candidate-evaluation-v1/blinded-order"
EXPECTED_RELATIONS = 410
EXPECTED_PHOTOS = 384
ELIGIBLE_LABELS = {
    "multiple_populated_matchable",
    "mixed_populated_and_nonprimary",
}


def _select_candidates(
    candidates: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    crosswalk: list[dict[str, Any]],
    dispositions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cluster_by_id = {str(row["stage7_instance_cluster_id"]): row for row in clusters}
    cluster_by_pair = {
        str(row["pair_id"]): str(row["stage7_instance_cluster_id"]) for row in crosswalk
    }
    disposition_by_pair = {str(row["pair_id"]): row for row in dispositions}
    if len(cluster_by_pair) != len(crosswalk):
        raise ValueError("relation crosswalk contains duplicate pair IDs")
    selected = []
    for candidate in candidates:
        pair_id = str(candidate["pair_id"])
        label = str(candidate["predicted_label"])
        if label not in ELIGIBLE_LABELS:
            continue
        cluster_id = cluster_by_pair.get(pair_id)
        cluster = cluster_by_id.get(cluster_id or "")
        disposition = disposition_by_pair.get(pair_id)
        if cluster is None or disposition is None:
            raise ValueError(f"candidate lacks cluster or disposition: {pair_id}")
        if str(candidate["predicted_route"]) != "PRIMARY":
            continue
        if float(candidate["loma_roma_corner_delta"]) > 0.02:
            continue
        if int(cluster["relation_count"]) != 1:
            continue
        selected.append(
            {
                **candidate,
                "stage7_instance_cluster_id": cluster_id,
                "source_format": str(disposition["source_format"]),
                "content_media_sha256_768_hint": str(
                    cluster.get("content_media_sha256_768_hint") or ""
                ),
                "path_bytes_b64": str(cluster.get("path_bytes_b64") or ""),
            }
        )
    selected.sort(key=lambda row: str(row["pair_id"]))
    if len({str(row["pair_id"]) for row in selected}) != len(selected):
        raise ValueError("selected multi-board cohort repeats pair IDs")
    return selected


def _review_spec() -> dict[str, Any]:
    labels = [
        ("correct_populated_board_instance", "Correct populated board instance", "g"),
        ("correct_identity_bare_or_unpopulated", "Correct identity, but bare/unpopulated", "b"),
        ("correct_identity_render_or_ecad_image", "Correct identity, but render/ECAD media", "r"),
        ("correct_registration_population_unclear", "Correct registration; population unclear", "p"),
        ("wrong_side", "Wrong board side", "s"),
        ("wrong_board_or_revision", "Wrong board or revision", "w"),
        ("bad_homography", "Unusable homography", "h"),
        ("no_visible_candidate_board", "No usable candidate board in outlined region", "n"),
        ("unclear", "Cannot determine reliably", "x"),
    ]
    return {
        "schema_version": "review-spec/v1",
        "spec_id": SPEC_ID,
        "task": {
            "id": TASK_ID,
            "title": "Blinded multi-board candidate evaluation",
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
            {"value": value, "title": title, "hotkey": hotkey}
            for value, title, hotkey in labels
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
    return """# Multi-board candidate evaluation guidelines

Each item tests one CAD-side correspondence to the outlined board region in a photograph that a
whole-image model labeled as containing multiple populated boards or a mixture of populated and
non-primary content. Scores, routes, source, format, and prior decisions are hidden.

The panes show the CAD reference, the candidate in full-photo context, a crop of the projected
region, and the registration overlay. Judge only the outlined physical instance. Other boards in
the photograph are not a failure when the outlined region unambiguously identifies one populated
instance.

Use `g` only when board/revision, side, homography, population, and instance separation are all
valid. Use `w` or `s` before `h` when identity or side is wrong. Use `b`, `r`, or `p` when identity
and registration are correct but population/media semantics fail. Use `n` when no usable matching
board occupies the outlined region and `x` when evidence remains insufficient.

Keyboard: `g/b/r/p/s/w/h/n/x` selects a label, `Enter` saves, `j/k` navigates, and `c` comments.
Decisions are append-only and may be revised.
"""


def _preflight_sources(
    rows: list[dict[str, Any]], source_roots: dict[str, Path], workers: int
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    if workers < 1:
        raise ValueError("hash workers must be positive")
    row_by_location: dict[str, dict[str, Any]] = {}
    for row in rows:
        location = str(row["photo_file_location_id"])
        previous = row_by_location.setdefault(location, row)
        fields = (
            "source_snapshot_id",
            "logical_root_id",
            "relative_path",
            "catalog_size_bytes",
            "catalog_mtime_ns",
        )
        if any(previous[field] != row[field] for field in fields):
            raise ValueError(f"conflicting catalog evidence for photo: {location}")
    paths = {
        location: _exact_source_path(row, source_roots)
        for location, row in row_by_location.items()
    }

    def one(item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
        location, row = item
        path = paths[location]
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"multi-board photo is not regular: {location}")
        if observed.st_size != int(row["catalog_size_bytes"]):
            raise ValueError(f"multi-board photo size drift: {location}")
        if observed.st_mtime_ns != int(row["catalog_mtime_ns"]):
            raise ValueError(f"multi-board photo mtime drift: {location}")
        return {
            "source_snapshot_id": str(row["source_snapshot_id"]),
            "photo_file_location_id": location,
            "logical_root_id": str(row["logical_root_id"]),
            "relative_path": str(row["relative_path"]),
            "path_bytes_b64": str(row.get("path_bytes_b64") or ""),
            "catalog_size_bytes": int(row["catalog_size_bytes"]),
            "catalog_mtime_ns": int(row["catalog_mtime_ns"]),
            "content_sha256": sha256_file(path),
            "purpose": TASK_ID,
            "preflight_status": "catalog_stat_match_and_content_hashed",
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        evidence = list(executor.map(one, sorted(row_by_location.items())))
    return paths, evidence


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request = json.loads((output_dir / "request.json").read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed multi-board evaluation has another fingerprint")
    success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    for relative, digest in success["outputs"].items():
        path = output_dir / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"multi-board output checksum mismatch: {path}")
    for row in pq.read_table(output_dir / "media_manifest.parquet").to_pylist():
        path = output_dir / str(row["relative_path"])
        if not path.is_file() or sha256_file(path) != str(row["sha256"]):
            raise ValueError(f"multi-board media checksum mismatch: {path}")
    return success


def run(
    *,
    stage7_candidates_path: Path,
    candidate_clusters_path: Path,
    relation_crosswalk_path: Path,
    relation_dispositions_path: Path,
    freeze_plan_success_path: Path,
    source_roots: dict[str, Path],
    output_dir: Path,
    code_revision: str,
    hash_workers: int = 8,
    expected_relations: int | None = EXPECTED_RELATIONS,
    expected_photos: int | None = EXPECTED_PHOTOS,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "stage7_candidates": stage7_candidates_path,
        "candidate_clusters": candidate_clusters_path,
        "relation_crosswalk": relation_crosswalk_path,
        "relation_dispositions": relation_dispositions_path,
        "freeze_plan_success": freeze_plan_success_path,
    }
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    selected = _select_candidates(
        pq.read_table(stage7_candidates_path).to_pylist(),
        pq.read_table(candidate_clusters_path).to_pylist(),
        pq.read_table(relation_crosswalk_path).to_pylist(),
        pq.read_table(relation_dispositions_path).to_pylist(),
    )
    photo_count = len({str(row["photo_file_location_id"]) for row in selected})
    if expected_relations is not None and len(selected) != expected_relations:
        raise ValueError(
            f"expected {expected_relations} multi-board relations, observed {len(selected)}"
        )
    if expected_photos is not None and photo_count != expected_photos:
        raise ValueError(f"expected {expected_photos} multi-board photos, observed {photo_count}")
    source_paths, source_evidence = _preflight_sources(selected, source_roots, hash_workers)
    source_content_fingerprint = hashlib.sha256(
        json.dumps(
            [(row["photo_file_location_id"], row["content_sha256"]) for row in source_evidence],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    config = {
        "seed": SEED,
        "selection": {
            "window_status": "primary_accepted",
            "maximum_loma_roma_corner_delta": 0.02,
            "predicted_labels": sorted(ELIGIBLE_LABELS),
            "spatial_cluster_relation_count": 1,
        },
        "blinding": "scores_routes_formats_labels_prior_decisions_hidden/v1",
        "review_scope": "complete marginal expansion cohort; no sampling or visual deduplication",
        "source_root_ids": sorted(source_roots),
        "photo_coordinate_frame": "matcher_cv2_raw_decode_no_exif_transpose/v1",
        "code_revision": code_revision,
    }
    payload = {
        "implementation": VERSION,
        "inputs": inputs,
        "config": config,
        "source_content_fingerprint": source_content_fingerprint,
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        if not (output_dir / "request.json").is_file() or not (output_dir / "success.json").is_file():
            raise FileExistsError(f"incomplete multi-board evaluation exists: {output_dir}")
        return _verify_completed(output_dir, fingerprint)

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media_dir = stage / "media"
    media_dir.mkdir(parents=True)
    rows = []
    media_manifest = []
    for candidate in selected:
        pair_id = str(candidate["pair_id"])
        review_id = _stable_id("stage7_multiboard_eval", VERSION, pair_id)
        photo = cv2.imread(
            str(source_paths[str(candidate["photo_file_location_id"])]), cv2.IMREAD_UNCHANGED
        )
        if photo is None:
            raise ValueError(f"could not decode multi-board photo: {pair_id}")
        render_path = Path(str(candidate["render_path"]))
        observed = os.lstat(render_path)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"multi-board render is not regular: {pair_id}")
        if sha256_file(render_path) != str(candidate["render_sha256"]):
            raise ValueError(f"multi-board render checksum mismatch: {pair_id}")
        render = cv2.imread(str(render_path), cv2.IMREAD_UNCHANGED)
        if render is None:
            raise ValueError(f"could not decode multi-board render: {pair_id}")
        photo_bgr = _as_bgr(photo)
        render_bgr = _as_bgr(render)
        geometry = _derive_geometry(candidate, photo_bgr, render_bgr)
        overview = _blinded_overview(photo_bgr, render_bgr, geometry)
        relative = Path("media") / f"{review_id}.jpg"
        destination = stage / relative
        if not cv2.imwrite(str(destination), overview, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"could not write multi-board media: {destination}")
        digest = sha256_file(destination)
        media_manifest.append(
            {
                "review_id": review_id,
                "pair_id": pair_id,
                "relative_path": str(relative),
                "sha256": digest,
                "size_bytes": destination.stat().st_size,
            }
        )
        crop_x1, crop_y1, crop_x2, crop_y2 = geometry["crop_bbox"]
        rows.append(
            {
                **candidate,
                "review_id": review_id,
                "expansion_policy_id": "primary-multiboard-delta002-singleton/v1",
                "board_polygon_json": _polygon_json(geometry["clipped"]),
                "unclipped_projected_polygon_json": _polygon_json(geometry["projected"]),
                "visible_polygon_fraction": geometry["visible_fraction"],
                "photo_width": photo_bgr.shape[1],
                "photo_height": photo_bgr.shape[0],
                "crop_x": crop_x1,
                "crop_y": crop_y1,
                "crop_width": crop_x2 - crop_x1,
                "crop_height": crop_y2 - crop_y1,
                "rectified_crop_to_photo_homography_json": _matrix_json(
                    geometry["rectified_crop_to_photo"]
                ),
                "overview_uri": f"media://stage7-multiboard-eval/{relative.as_posix()}",
                "overview_sha256": digest,
            }
        )
    rows.sort(key=lambda row: str(row["review_id"]))
    media_manifest.sort(key=lambda row: str(row["review_id"]))
    ordered = sorted(
        rows,
        key=lambda row: _hash_order(SEED, "complete-cohort-order", str(row["review_id"])),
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
    pq.write_table(pa.Table.from_pylist(rows), stage / "evaluation_candidates.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(assignment), stage / "review_assignment.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(source_evidence), stage / "source_preflight.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(media_manifest), stage / "media_manifest.parquet", compression="zstd")
    _write_json(stage / "review_spec.json", _review_spec())
    (stage / "review_guidelines.md").write_text(_guidelines(), encoding="utf-8")
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "candidate_relations_considered": len(pq.read_table(stage7_candidates_path)),
        "selected_relations": len(rows),
        "selected_photo_locations": photo_count,
        "selected_by_predicted_label": dict(
            sorted(Counter(str(row["predicted_label"]) for row in rows).items())
        ),
        "selected_by_format": dict(sorted(Counter(str(row["source_format"]) for row in rows).items())),
        "selected_by_side": dict(sorted(Counter(str(row["side"]) for row in rows).items())),
        "selection_is_complete_not_sampled": True,
        "accepted_set_membership_changed": False,
        "model_outputs_hidden_from_reviewer": True,
        "source_writes": False,
        "legacy_directories_enumerated": False,
        "inputs": inputs,
        "config": config,
    }
    _write_json(stage / "summary.json", summary)
    _write_json(
        stage / "request.json",
        {"schema_version": f"{VERSION}-request", **payload, "request_fingerprint": fingerprint},
    )
    (stage / "report.md").write_text(
        "\n".join(
            [
                "# Stage 7 multi-board candidate evaluation v1",
                "",
                f"- Complete marginal expansion cohort: {len(rows):,} relations / {photo_count:,} photos.",
                "- Every relation already passes the 2% matcher-consensus and singleton-cluster gates.",
                "- Whole-photo multi-board/mixed predictions and all model scores are hidden in review.",
                "- Review does not change the frozen 4,319-relation accepted set.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    output_names = [
        "evaluation_candidates.parquet",
        "review_assignment.parquet",
        "source_preflight.parquet",
        "media_manifest.parquet",
        "review_spec.json",
        "review_guidelines.md",
        "summary.json",
        "request.json",
        "report.md",
    ]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "source_content_fingerprint": source_content_fingerprint,
        "outputs": outputs,
        "media_files": len(media_manifest),
        "review_rows": len(assignment),
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def _root(value: str) -> tuple[str, Path]:
    root_id, separator, path = value.partition("=")
    if not separator or not root_id or not path:
        raise argparse.ArgumentTypeError("source root must be LOGICAL_ROOT_ID=PATH")
    return root_id, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage7-candidates", type=Path, required=True)
    parser.add_argument("--candidate-clusters", type=Path, required=True)
    parser.add_argument("--relation-crosswalk", type=Path, required=True)
    parser.add_argument("--relation-dispositions", type=Path, required=True)
    parser.add_argument("--freeze-plan-success", type=Path, required=True)
    parser.add_argument("--source-root", action="append", type=_root, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--hash-workers", type=int, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                stage7_candidates_path=args.stage7_candidates,
                candidate_clusters_path=args.candidate_clusters,
                relation_crosswalk_path=args.relation_crosswalk,
                relation_dispositions_path=args.relation_dispositions,
                freeze_plan_success_path=args.freeze_plan_success,
                source_roots=dict(args.source_root),
                output_dir=args.output_dir,
                code_revision=args.code_revision,
                hash_workers=args.hash_workers,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
