"""Plan a conservative, instance-deduplicated Stage 7 pre-COCO freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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

VERSION = "stage7-pre-coco-freeze-planner/v1"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _stable_id(prefix: str, version: str, *parts: str) -> str:
    value = version + "\0" + "\0".join(parts)
    return f"{prefix}_{hashlib.sha256(value.encode()).hexdigest()[:24]}"


def _fingerprint(inputs: dict[str, str], config: dict[str, Any]) -> str:
    value = json.dumps(
        {"implementation": VERSION, "inputs": inputs, "config": config},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(value.encode()).hexdigest()


def _polygon_json(points: np.ndarray) -> str:
    return json.dumps([[float(x), float(y)] for x, y in points], separators=(",", ":"))


def _polygon_area(points: np.ndarray) -> float:
    return abs(float(cv2.contourArea(points.astype(np.float32))))


def _intersection_over_min(first: np.ndarray, second: np.ndarray) -> float:
    first_area = _polygon_area(first)
    second_area = _polygon_area(second)
    if min(first_area, second_area) <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(
        first.astype(np.float32), second.astype(np.float32)
    )
    return float(intersection) / min(first_area, second_area)


def _projected_content_polygon(row: dict[str, Any]) -> np.ndarray:
    metadata_path = Path(str(row["render_meta_path"]))
    observed = os.lstat(metadata_path)
    if not stat.S_ISREG(observed.st_mode):
        raise ValueError(f"render metadata is not regular: {row['pair_id']}")
    if sha256_file(metadata_path) != str(row["render_meta_sha256"]):
        raise ValueError(f"render metadata checksum mismatch: {row['pair_id']}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    pad = metadata.get("pad_xy")
    resized = metadata.get("resized_size")
    canvas = int(metadata.get("canvas_size") or 0)
    if (
        not isinstance(pad, list)
        or len(pad) != 2
        or not isinstance(resized, list)
        or len(resized) != 2
    ):
        if canvas <= 0:
            raise ValueError(f"render metadata has no content frame: {row['pair_id']}")
        x1 = y1 = 0.0
        x2 = y2 = float(canvas)
    else:
        x1, y1 = float(pad[0]), float(pad[1])
        x2, y2 = x1 + float(resized[0]), y1 + float(resized[1])
    source = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
    homography = np.asarray(json.loads(str(row["q75_homography_json"])), dtype=np.float64)
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError(f"invalid q75 homography: {row['pair_id']}")
    determinant = float(np.linalg.det(homography))
    if not math.isfinite(determinant) or abs(determinant) <= 1e-12:
        raise ValueError(f"singular q75 homography: {row['pair_id']}")
    projected = cv2.perspectiveTransform(source.reshape(1, -1, 2), homography)[0]
    if not np.isfinite(projected).all() or _polygon_area(projected) < 16:
        raise ValueError(f"invalid projected content polygon: {row['pair_id']}")
    return projected


def _cluster_location_rows(
    rows: list[dict[str, Any]], threshold: float
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    overlap_rows = []
    for first in range(len(rows)):
        for second in range(first + 1, len(rows)):
            overlap = _intersection_over_min(rows[first]["_polygon"], rows[second]["_polygon"])
            overlap_rows.append(
                {
                    "first_pair_id": str(rows[first]["pair_id"]),
                    "second_pair_id": str(rows[second]["pair_id"]),
                    "intersection_over_min_area": overlap,
                    "cluster_edge": overlap >= threshold,
                }
            )
            if overlap >= threshold:
                union(first, second)
    grouped: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[find(index)].append(row)
    clusters = [
        sorted(values, key=lambda row: str(row["pair_id"]))
        for _, values in sorted(
            grouped.items(), key=lambda item: min(str(row["pair_id"]) for row in item[1])
        )
    ]
    return clusters, overlap_rows


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete Stage 7 freeze plan exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError(f"existing Stage 7 freeze plan has another request: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success.get("outputs", {}).items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Stage 7 freeze-plan checksum mismatch: {path}")
    return success


def run(
    *,
    stage7_candidates_path: Path,
    pair_manifest_path: Path,
    stage6_adjudicated_path: Path,
    stage7_pilot_dir: Path,
    output_dir: Path,
    spatial_overlap_threshold: float = 0.8,
) -> dict[str, Any]:
    paths = {
        "stage7_candidates": stage7_candidates_path,
        "pair_manifest": pair_manifest_path,
        "stage6_adjudicated": stage6_adjudicated_path,
        "stage7_pilot_success": stage7_pilot_dir / "success.json",
        "stage7_pilot_outcomes": stage7_pilot_dir / "relation_outcomes.parquet",
        "stage7_pilot_candidates": stage7_pilot_dir / "board_instance_candidates.parquet",
        "stage7_pilot_accepted_instances": stage7_pilot_dir / "accepted_board_instances.parquet",
        "stage7_pilot_accepted_relations": stage7_pilot_dir / "accepted_relations.parquet",
        "stage7_pilot_reopen_requests": stage7_pilot_dir / "reopen_requests.parquet",
    }
    inputs = {name: sha256_file(path) for name, path in paths.items()}
    config = {
        "spatial_overlap_metric": "intersection_over_min_area",
        "spatial_overlap_threshold": spatial_overlap_threshold,
        "candidate_polygon": "q75_projected_render_metadata_content_box/v1",
        "high_quality_policy": (
            "one human-accepted relation, no unresolved or unreviewed competing relation in "
            "the full Stage 7 exact-photo spatial cluster"
        ),
    }
    request_fingerprint = _fingerprint(inputs, config)
    if output_dir.exists():
        return _verify_completed(output_dir, request_fingerprint)

    candidates = pq.read_table(stage7_candidates_path).to_pylist()
    candidate_index = {str(row["pair_id"]): row for row in candidates}
    if len(candidate_index) != len(candidates):
        raise ValueError("Stage 7 candidates contain duplicate pair IDs")
    pair_ids = sorted(candidate_index)
    pair_rows = pq.read_table(
        pair_manifest_path,
        filters=[("pair_id", "in", pair_ids)],
        columns=[
            "pair_id",
            "path_bytes_b64",
            "content_media_sha256_768",
            "source_format",
        ],
    ).to_pylist()
    pair_index = {str(row["pair_id"]): row for row in pair_rows}
    if set(pair_index) != set(candidate_index):
        raise ValueError(
            f"Stage 7/pair-manifest mismatch: {len(candidate_index)} / {len(pair_index)}"
        )

    reviewed = {
        str(row["pair_id"]): row
        for row in pq.read_table(paths["stage7_pilot_outcomes"]).to_pylist()
    }
    accepted_relation_index = {
        str(row["pair_id"]): row
        for row in pq.read_table(paths["stage7_pilot_accepted_relations"]).to_pylist()
    }
    accepted_instance_index = {
        str(row["board_instance_id"]): row
        for row in pq.read_table(paths["stage7_pilot_accepted_instances"]).to_pylist()
    }
    if not set(reviewed).issubset(candidate_index):
        raise ValueError("reviewed Stage 7 pairs are outside the full handoff")

    enriched = []
    geometry_failures = []
    for row in sorted(candidates, key=lambda value: str(value["pair_id"])):
        pair_id = str(row["pair_id"])
        try:
            polygon = _projected_content_polygon(row)
        except (json.JSONDecodeError, OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            geometry_failures.append(
                {
                    "pair_id": pair_id,
                    "normalized_subject_id": str(row["normalized_subject_id"]),
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                }
            )
            continue
        pair = pair_index[pair_id]
        enriched.append(
            {
                **row,
                "path_bytes_b64": str(pair.get("path_bytes_b64") or ""),
                "content_media_sha256_768": str(pair.get("content_media_sha256_768") or ""),
                "source_format": str(pair["source_format"]),
                "_polygon": polygon,
            }
        )
    if geometry_failures:
        raise ValueError(f"Stage 7 candidate geometry failures: {len(geometry_failures)}")

    by_location: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in enriched:
        by_location[str(row["photo_file_location_id"])].append(row)
    cluster_rows = []
    crosswalk = []
    overlap_rows = []
    relation_cluster: dict[str, str] = {}
    for location, location_rows in sorted(by_location.items()):
        clusters, overlaps = _cluster_location_rows(location_rows, spatial_overlap_threshold)
        for overlap in overlaps:
            overlap_rows.append({"photo_file_location_id": location, **overlap})
        for cluster in clusters:
            pair_ids_in_cluster = sorted(str(row["pair_id"]) for row in cluster)
            cluster_id = _stable_id(
                "stage7_instance_cluster",
                "stage7-exact-photo-spatial-cluster/v1",
                location,
                *pair_ids_in_cluster,
            )
            representative = min(
                cluster,
                key=lambda row: (
                    float(row["loma_roma_corner_delta"]),
                    -int(row["q75_inlier_count"]),
                    str(row["pair_id"]),
                ),
            )
            reviewed_rows = [reviewed[pair_id] for pair_id in pair_ids_in_cluster if pair_id in reviewed]
            accepted_pairs = sorted(
                pair_id
                for pair_id in pair_ids_in_cluster
                if reviewed.get(pair_id, {}).get("stage7_status") == "accepted"
            )
            rejected_pairs = sorted(
                pair_id
                for pair_id in pair_ids_in_cluster
                if reviewed.get(pair_id, {}).get("stage7_status")
                in {"rejected", "blocked_geometry_materialization"}
            )
            unresolved_pairs = sorted(
                pair_id
                for pair_id in pair_ids_in_cluster
                if reviewed.get(pair_id, {}).get("stage7_status") == "unresolved"
            )
            unreviewed_pairs = sorted(set(pair_ids_in_cluster) - set(reviewed))
            if len(accepted_pairs) > 1:
                cluster_status = "human_accepted_multi_cad_mapping_conflict"
            elif accepted_pairs and (unresolved_pairs or unreviewed_pairs):
                cluster_status = "human_accepted_with_unresolved_competing_mapping"
            elif len(accepted_pairs) == 1:
                cluster_status = "human_verified_high_quality"
            elif unresolved_pairs:
                cluster_status = "human_unresolved"
            elif reviewed_rows and not unreviewed_pairs:
                cluster_status = "human_rejected"
            else:
                cluster_status = "unreviewed_primary_candidate"
            cluster_rows.append(
                {
                    "stage7_instance_cluster_id": cluster_id,
                    "cluster_status": cluster_status,
                    "photo_file_location_id": location,
                    "source_snapshot_id": str(representative["source_snapshot_id"]),
                    "logical_root_id": str(representative["logical_root_id"]),
                    "relative_path": str(representative["relative_path"]),
                    "path_bytes_b64": str(representative["path_bytes_b64"]),
                    "catalog_size_bytes": int(representative["catalog_size_bytes"]),
                    "catalog_mtime_ns": int(representative["catalog_mtime_ns"]),
                    "content_media_sha256_768_hint": str(
                        representative["content_media_sha256_768"]
                    ),
                    "representative_pair_id": str(representative["pair_id"]),
                    "candidate_polygon_json": _polygon_json(representative["_polygon"]),
                    "pair_ids": pair_ids_in_cluster,
                    "normalized_subject_ids": sorted(
                        str(row["normalized_subject_id"]) for row in cluster
                    ),
                    "normalized_object_ids": sorted(
                        {str(row["normalized_object_id"]) for row in cluster}
                    ),
                    "source_formats": sorted({str(row["source_format"]) for row in cluster}),
                    "relation_count": len(cluster),
                    "reviewed_relation_count": len(reviewed_rows),
                    "accepted_pair_ids": accepted_pairs,
                    "rejected_pair_ids": rejected_pairs,
                    "unresolved_pair_ids": unresolved_pairs,
                    "unreviewed_pair_ids": unreviewed_pairs,
                    "accepted_mapping_count": len(accepted_pairs),
                    "unreviewed_mapping_count": len(unreviewed_pairs),
                }
            )
            for row in cluster:
                pair_id = str(row["pair_id"])
                relation_cluster[pair_id] = cluster_id
                crosswalk.append(
                    {
                        "pair_id": pair_id,
                        "relation_id": str(row["relation_id"]),
                        "stage7_instance_cluster_id": cluster_id,
                        "normalized_subject_id": str(row["normalized_subject_id"]),
                        "normalized_object_id": str(row["normalized_object_id"]),
                        "side": str(row["side"]),
                        "source_format": str(row["source_format"]),
                        "photo_file_location_id": location,
                        "candidate_polygon_json": _polygon_json(row["_polygon"]),
                    }
                )

    cluster_index = {str(row["stage7_instance_cluster_id"]): row for row in cluster_rows}
    dispositions = []
    high_quality_relations = []
    high_quality_instances = []
    conflict_rows = []
    for cluster in cluster_rows:
        if cluster["cluster_status"] in {
            "human_accepted_multi_cad_mapping_conflict",
            "human_accepted_with_unresolved_competing_mapping",
        }:
            conflict_rows.append(cluster)
    for row in crosswalk:
        pair_id = str(row["pair_id"])
        cluster = cluster_index[str(row["stage7_instance_cluster_id"])]
        review = reviewed.get(pair_id)
        if review is None:
            disposition = (
                "competing_mapping_unreviewed"
                if cluster["accepted_mapping_count"]
                else "unreviewed_primary_candidate"
            )
            reason = "no_human_stage7_relation_decision"
        elif review["stage7_status"] == "accepted":
            if cluster["cluster_status"] == "human_verified_high_quality":
                disposition = "human_verified_high_quality"
                reason = "unique_accepted_mapping_in_full_candidate_cluster"
            else:
                disposition = "human_accepted_mapping_conflict"
                reason = cluster["cluster_status"]
        elif review["stage7_status"] == "rejected":
            disposition = "human_rejected"
            reason = str(review["stage7_reason_code"])
        else:
            disposition = "human_unresolved"
            reason = str(review["stage7_reason_code"])
        disposition_row = {
            **row,
            "stage7_disposition": disposition,
            "stage7_reason_code": reason,
            "human_reviewed": review is not None,
            "human_decision_id": str(review["stage6_decision_id"]) if review else "",
        }
        dispositions.append(disposition_row)
        if disposition == "human_verified_high_quality":
            accepted_relation = accepted_relation_index[pair_id]
            candidate_instance = accepted_instance_index[
                str(accepted_relation["board_instance_id"])
            ]
            canonical_instance_id = _stable_id(
                "board_instance",
                "stage7-canonical-exact-photo-region/v1",
                str(row["stage7_instance_cluster_id"]),
            )
            high_quality_relations.append(
                {
                    **accepted_relation,
                    "board_instance_id": canonical_instance_id,
                    "stage7_instance_cluster_id": row["stage7_instance_cluster_id"],
                    "quality_tier": "human_verified_high_quality",
                }
            )
            high_quality_instances.append(
                {
                    **candidate_instance,
                    "candidate_board_instance_id": candidate_instance["board_instance_id"],
                    "board_instance_id": canonical_instance_id,
                    "stage7_instance_cluster_id": row["stage7_instance_cluster_id"],
                    "quality_tier": "human_verified_high_quality",
                }
            )

    cluster_rows.sort(key=lambda row: row["stage7_instance_cluster_id"])
    crosswalk.sort(key=lambda row: row["pair_id"])
    dispositions.sort(key=lambda row: row["pair_id"])
    high_quality_relations.sort(key=lambda row: row["accepted_relation_id"])
    high_quality_instances.sort(key=lambda row: row["board_instance_id"])
    conflict_rows.sort(key=lambda row: row["stage7_instance_cluster_id"])
    overlap_rows.sort(
        key=lambda row: (
            row["photo_file_location_id"],
            row["first_pair_id"],
            row["second_pair_id"],
        )
    )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    tables = {
        "candidate_instance_clusters.parquet": cluster_rows,
        "relation_cluster_crosswalk.parquet": crosswalk,
        "relation_dispositions.parquet": dispositions,
        "high_quality_instances.parquet": high_quality_instances,
        "high_quality_relations.parquet": high_quality_relations,
        "mapping_conflicts.parquet": conflict_rows,
        "within_photo_overlap_evidence.parquet": overlap_rows,
        "geometry_failures.parquet": geometry_failures,
    }
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), stage / name, compression="zstd")
    status_counts = Counter(row["cluster_status"] for row in cluster_rows)
    disposition_counts = Counter(row["stage7_disposition"] for row in dispositions)
    high_quality_by_format = Counter(row["source_format"] for row in dispositions if row["stage7_disposition"] == "human_verified_high_quality")
    high_quality_by_side = Counter(row["side"] for row in dispositions if row["stage7_disposition"] == "human_verified_high_quality")
    summary = {
        "schema_version": VERSION,
        "stage7_candidate_relations": len(candidates),
        "exact_photo_locations": len(by_location),
        "candidate_instance_clusters": len(cluster_rows),
        "cluster_status_counts": dict(sorted(status_counts.items())),
        "relation_disposition_counts": dict(sorted(disposition_counts.items())),
        "human_reviewed_relations": len(reviewed),
        "high_quality_unique_instances": len(high_quality_instances),
        "high_quality_unique_relations": len(high_quality_relations),
        "high_quality_by_format": dict(sorted(high_quality_by_format.items())),
        "high_quality_by_side": dict(sorted(high_quality_by_side.items())),
        "mapping_conflict_clusters": len(conflict_rows),
        "mapping_conflict_accepted_relations": sum(
            int(row["accepted_mapping_count"]) for row in conflict_rows
        ),
        "unreviewed_relation_candidates": disposition_counts["unreviewed_primary_candidate"],
        "competing_unreviewed_mappings": disposition_counts["competing_mapping_unreviewed"],
        "geometry_failures": len(geometry_failures),
        "pre_coco_freeze_ready": True,
        "pre_coco_freeze_scope": (
            "all Stage 7 candidates and dispositions are frozen; only the conservative human-"
            "verified unique-mapping subset is high quality; component projection and COCO are absent"
        ),
        "content_media_hash_warning": (
            "content_media_sha256_768 is retained only as visual-identity evidence and is not "
            "used as raw photo identity or canonical cluster identity"
        ),
        "inputs": inputs,
        "config": config,
        "request_fingerprint": request_fingerprint,
    }
    request = {
        "schema_version": "stage7-pre-coco-freeze-planner-request/v1",
        "implementation": VERSION,
        "inputs": inputs,
        "config": config,
        "request_fingerprint": request_fingerprint,
    }
    _write_json(stage / "request.json", request)
    _write_json(stage / "summary.json", summary)
    report = "\n".join(
        [
            "# Stage 7 pre-COCO freeze plan",
            "",
            f"- Candidate relations: {len(candidates):,}",
            f"- Exact-photo spatial clusters: {len(cluster_rows):,}",
            f"- Human-verified high-quality unique mappings: {len(high_quality_relations):,}",
            f"- Mapping-conflict clusters withheld: {len(conflict_rows):,}",
            "- Component projection and COCO are explicitly outside this freeze.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    output_names = [*tables, "request.json", "summary.json", "report.md"]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": "stage7-pre-coco-freeze-planner-success/v1",
        "request_fingerprint": request_fingerprint,
        "outputs": outputs,
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage7-candidates", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--stage6-adjudicated", type=Path, required=True)
    parser.add_argument("--stage7-pilot-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spatial-overlap-threshold", type=float, default=0.8)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                stage7_candidates_path=args.stage7_candidates,
                pair_manifest_path=args.pair_manifest,
                stage6_adjudicated_path=args.stage6_adjudicated,
                stage7_pilot_dir=args.stage7_pilot_dir,
                output_dir=args.output_dir,
                spatial_overlap_threshold=args.spatial_overlap_threshold,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
