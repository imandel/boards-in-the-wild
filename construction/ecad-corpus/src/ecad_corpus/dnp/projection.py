"""Project DNP footprint geometry through legacy registration evidence.

Legacy relations are weak baseline evidence.  Outputs retain relation provenance and
projection failures; they never assert component absence or presence.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.storage.atomic import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

LEGACY_PROJECTION_IMPLEMENTATION = "dnp-legacy-projection-plan/v1"


def board_mm_to_legacy_render_px(
    x_mm: float, y_mm: float, metadata: dict[str, Any]
) -> tuple[float, float]:
    """Reproduce the documented legacy board-mm to 1200px render transform."""

    crop_x = float(metadata.get("crop_x", 0.0))
    crop_y = float(metadata.get("crop_y", 0.0))
    crop_scale = float(metadata.get("crop_scale", 1.0))
    pad_x = float(metadata.get("pad_xo", 0.0))
    pad_y = float(metadata.get("pad_yo", 0.0))
    native_size = float(metadata.get("width", 1200.0))
    if metadata.get("board_type") == "eagle" or metadata.get("renderer") == "eagle_kicad10":
        px_x = float(metadata.get("px_per_mm_x", 1.0))
        px_y = float(metadata.get("px_per_mm_y", px_x))
        offset_x = float(metadata.get("eagle_offset_x", 0.0))
        offset_y = float(metadata.get("eagle_offset_y", 0.0))
        svg_x = -x_mm + offset_x if metadata.get("back") else x_mm + offset_x
        svg_y = -y_mm + offset_y
        raster_x = (svg_x - float(metadata.get("vb_x_mm", 0.0))) * px_x
        raster_y = (svg_y - float(metadata.get("vb_y_mm", 0.0))) * px_y
    else:
        px_x = float(metadata.get("px_per_mm_svg", 1.0))
        px_y = float(metadata.get("px_per_mm_y_svg", px_x))
        origin_x = float(metadata.get("vb_origin_x_mm", metadata.get("vb_x_mm", 0.0)))
        origin_y = float(metadata.get("vb_origin_y_mm", metadata.get("vb_y_mm", 0.0)))
        coordinate_x = -x_mm if metadata.get("mirror_source_x") else x_mm
        raster_x = (coordinate_x - origin_x) * px_x
        raster_y = (y_mm - origin_y) * px_y
    render_x = (raster_x - crop_x) * crop_scale + pad_x
    render_y = (raster_y - crop_y) * crop_scale + pad_y
    if metadata.get("flip_x") and metadata.get("renderer") != "eagle_kicad10":
        render_x = native_size - render_x
    scale = 1200.0 / native_size if native_size else 1.0
    return render_x * scale, render_y * scale


def transform_homography(point: tuple[float, float], matrix: list[list[float]]) -> tuple[float, float]:
    x, y = point
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if not math.isfinite(denominator) or abs(denominator) < 1e-12:
        raise ValueError("singular_projected_point")
    output_x = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator
    output_y = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator
    if not math.isfinite(output_x) or not math.isfinite(output_y):
        raise ValueError("nonfinite_projected_point")
    return output_x, output_y


def _polygon_area(points: list[tuple[float, float]]) -> float:
    return abs(
        sum(
            points[index][0] * points[(index + 1) % len(points)][1]
            - points[(index + 1) % len(points)][0] * points[index][1]
            for index in range(len(points))
        )
        / 2
    )


def _clip_polygon(
    polygon: list[tuple[float, float]], width: float, height: float
) -> list[tuple[float, float]]:
    def clip(points, inside, intersect):
        output = []
        for current, previous in zip(points, points[-1:] + points[:-1]):
            current_in, previous_in = inside(current), inside(previous)
            if current_in != previous_in:
                output.append(intersect(previous, current))
            if current_in:
                output.append(current)
        return output

    result = polygon
    boundaries = [
        (lambda p: p[0] >= 0, lambda a, b: (0.0, a[1] + (b[1] - a[1]) * (0 - a[0]) / (b[0] - a[0]))),
        (lambda p: p[0] <= width, lambda a, b: (width, a[1] + (b[1] - a[1]) * (width - a[0]) / (b[0] - a[0]))),
        (lambda p: p[1] >= 0, lambda a, b: (a[0] + (b[0] - a[0]) * (0 - a[1]) / (b[1] - a[1]), 0.0)),
        (lambda p: p[1] <= height, lambda a, b: (a[0] + (b[0] - a[0]) * (height - a[1]) / (b[1] - a[1]), height)),
    ]
    for inside, intersect in boundaries:
        if not result:
            break
        result = clip(result, inside, intersect)
    return result


def project_component(
    component: dict[str, Any],
    *,
    render_metadata: dict[str, Any],
    homography: list[list[float]],
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    """Project one pad-bbox quadrilateral and derive reviewability measurements."""

    if not component["geometry_valid"]:
        raise ValueError("component_geometry_invalid")
    corners_mm = [
        (component["bbox_min_x_mm"], component["bbox_min_y_mm"]),
        (component["bbox_max_x_mm"], component["bbox_min_y_mm"]),
        (component["bbox_max_x_mm"], component["bbox_max_y_mm"]),
        (component["bbox_min_x_mm"], component["bbox_max_y_mm"]),
    ]
    render_points = [board_mm_to_legacy_render_px(x, y, render_metadata) for x, y in corners_mm]
    photo_points = [transform_homography(point, homography) for point in render_points]
    area = _polygon_area(photo_points)
    clipped = _clip_polygon(photo_points, float(image_width), float(image_height))
    in_frame = _polygon_area(clipped) / area if area > 1e-9 else 0.0
    lengths = [
        math.dist(photo_points[index], photo_points[(index + 1) % 4]) for index in range(4)
    ]
    xs, ys = [point[0] for point in photo_points], [point[1] for point in photo_points]
    return {
        "projected_polygon_xy": [[x, y] for x, y in photo_points],
        "projected_bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
        "projected_area_px2": area,
        "projected_short_edge_px": min(lengths),
        "projected_long_edge_px": max(lengths),
        "projected_in_frame_fraction": max(0.0, min(1.0, in_frame)),
    }


def legacy_projection_rows(
    *,
    components_path: Path,
    links_path: Path,
    legacy_candidates_path: Path,
    metadata_allow_root: Path,
) -> list[dict[str, Any]]:
    """Compose DNP components with legacy accepted candidate rows and project geometry."""

    components = {
        row["dnp_component_id"]: row for row in pq.read_table(components_path).to_pylist()
    }
    ids_by_subject: dict[tuple[str, str], set[str]] = {}
    for row in pq.read_table(links_path).to_pylist():
        component = components[row["dnp_component_id"]]
        ids_by_subject.setdefault((row["normalized_board_id"], component["side"]), set()).add(
            row["dnp_component_id"]
        )
    output = []
    metadata_cache: dict[str, tuple[dict[str, Any], str]] = {}
    for relation in pq.read_table(legacy_candidates_path).to_pylist():
        key = (relation["normalized_board_id"], relation["side"])
        for component_id in sorted(ids_by_subject.get(key, set())):
            component = components[component_id]
            observation_id = "dnpobs_" + hashlib.sha256(
                f"legacy-v1\0{relation['match_candidate_id']}\0{component_id}".encode()
            ).hexdigest()[:24]
            base = {
                "observation_id": observation_id,
                "registration_source": "legacy_accepted_match_selection_v4",
                "registration_strength": "weak_legacy_evidence",
                "match_candidate_id": relation["match_candidate_id"],
                "dnp_component_id": component_id,
                "normalized_board_id": relation["normalized_board_id"],
                "normalized_sha256": component["normalized_sha256"],
                "side": component["side"],
                "reference": component["reference"],
                "value": component["value"],
                "footprint": component["footprint"],
                "evidence_type": component["evidence_type"],
                "photo_file_id": relation["photo_file_id"],
                "source_photo_path": relation["source_photo_path"],
                "photo_content_sha256": relation["source_photo_sha256"],
                "photo_size_bytes": relation["photo_size_bytes"],
                "image_width": relation["width"],
                "image_height": relation["height"],
                "render_path": relation["render_path_join"],
                "render_meta_path": relation["render_meta_path_join"],
                "legacy_score": relation["score"],
                "cad_population_intent": "dnp",
                "observed_population_state": None,
            }
            try:
                meta_path = str(relation["render_meta_path_join"])
                if meta_path not in metadata_cache:
                    path = Path(os.path.abspath(meta_path))
                    root = Path(os.path.abspath(metadata_allow_root))
                    try:
                        path.relative_to(root)
                    except ValueError as error:
                        raise ValueError("render_metadata_outside_allow_root") from error
                    info = path.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError("render_metadata_not_regular")
                    payload = path.read_bytes()
                    document = json.loads(payload)
                    metadata_cache[meta_path] = (
                        document.get("projection", document),
                        hashlib.sha256(payload).hexdigest(),
                    )
                metadata, metadata_sha = metadata_cache[meta_path]
                matrix = json.loads(relation["H_raw_json"])
                if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
                    raise ValueError("invalid_homography_shape")
                geometry = project_component(
                    component,
                    render_metadata=metadata,
                    homography=matrix,
                    image_width=int(relation["width"]),
                    image_height=int(relation["height"]),
                )
                reviewable = (
                    geometry["projected_short_edge_px"] >= 16
                    and geometry["projected_in_frame_fraction"] >= 0.8
                    and geometry["projected_area_px2"] >= 256
                )
                output.append(
                    {
                        **base,
                        "status": "projected",
                        "reason_code": "reviewable" if reviewable else "insufficient_visibility",
                        "render_meta_sha256": metadata_sha,
                        **geometry,
                        "reviewable": reviewable,
                        "error_type": None,
                        "error_message": None,
                    }
                )
            except Exception as error:
                output.append(
                    {
                        **base,
                        "status": "failure",
                        "reason_code": str(error) if isinstance(error, ValueError) else "projection_error",
                        "render_meta_sha256": None,
                        "projected_polygon_xy": None,
                        "projected_bbox_xyxy": None,
                        "projected_area_px2": None,
                        "projected_short_edge_px": None,
                        "projected_long_edge_px": None,
                        "projected_in_frame_fraction": None,
                        "reviewable": False,
                        "error_type": type(error).__name__,
                        "error_message": str(error)[:1000],
                    }
                )
    return sorted(output, key=lambda row: row["observation_id"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_legacy_projection_plan(
    *,
    components_path: Path,
    links_path: Path,
    legacy_candidates_path: Path,
    metadata_allow_root: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Atomically publish the weak-legacy DNP projection candidate plan."""

    input_hashes = {
        "components_sha256": _sha256(components_path),
        "links_sha256": _sha256(links_path),
        "legacy_candidates_sha256": _sha256(legacy_candidates_path),
    }
    identity = {"implementation": LEGACY_PROJECTION_IMPLEMENTATION, **input_hashes}
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    success_path = output_directory / "success.json"
    if success_path.is_file():
        prior = json.loads(success_path.read_text())
        if prior.get("config_fingerprint") == fingerprint:
            return prior
        raise FileExistsError(f"completed output has different inputs: {output_directory}")
    if output_directory.exists():
        raise FileExistsError(f"refusing incomplete or foreign output: {output_directory}")
    rows = legacy_projection_rows(
        components_path=components_path,
        links_path=links_path,
        legacy_candidates_path=legacy_candidates_path,
        metadata_allow_root=metadata_allow_root,
    )
    staging = create_staging_directory(output_directory)
    try:
        candidates = staging / "projection_candidates.parquet"
        pq.write_table(
            pa.Table.from_pylist(rows),
            candidates,
            compression="zstd",
            use_dictionary=True,
            write_statistics=True,
        )
        counts = Counter(row["status"] for row in rows)
        reasons = Counter(row["reason_code"] for row in rows)
        summary = {
            "implementation": LEGACY_PROJECTION_IMPLEMENTATION,
            "config_fingerprint": fingerprint,
            **input_hashes,
            "observations": len(rows),
            "unique_dnp_components": len({row["dnp_component_id"] for row in rows}),
            "unique_board_sides": len(
                {(row["normalized_board_id"], row["side"]) for row in rows}
            ),
            "unique_photos": len({row["photo_file_id"] for row in rows}),
            "status_counts": dict(sorted(counts.items())),
            "reason_counts": dict(sorted(reasons.items())),
            "reviewable": sum(bool(row["reviewable"]) for row in rows),
            "projection_candidates_sha256": _sha256(candidates),
            "created_at": datetime.now(UTC).isoformat(),
            "warning": (
                "Legacy accepted registrations are weak evidence; projected rows require "
                "wrong-board/revision and wrong-projection review before population labeling."
            ),
        }
        payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        (staging / "summary.json").write_text(payload)
        (staging / "artifact_manifest.json").write_text(payload)
        (staging / "success.json").write_text(payload)
        promote_directory(staging, output_directory)
        return summary
    except BaseException:
        discard_staging_directory(staging)
        raise
