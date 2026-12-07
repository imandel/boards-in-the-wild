"""Guarded derived COCO export from reviewed canonical Stage 8 projections."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.storage.atomic import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .pipeline import _completed, _write_json, sha256_file

VERSION = "stage8-reviewed-visible-coco-export/v1"
IMAGE_AUTHORITY = "exhaustive_visible_board_mounted"


class CocoRefusal(ValueError):
    """Ordinary training COCO would exceed the frozen review authority."""


def _safe_file_name(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise CocoRefusal("frozen file name must be a safe relative POSIX path")
    path = Path(value)
    raw_parts = value.split("/")
    if (
        path.is_absolute()
        or re.match(r"^[A-Za-z]:", value)
        or "://" in value
        or any(part in {"", ".", ".."} for part in raw_parts)
    ):
        raise CocoRefusal("frozen file name must be a safe relative POSIX path")
    return value


def _strict_authority_bool(row: dict[str, Any], field: str) -> bool:
    value = row.get(field)
    if type(value) is not bool:
        raise CocoRefusal(f"authority field must be boolean: {field}")
    return value


def _authority_receipt(row: dict[str, Any]) -> bool:
    value = row.get("frozen_review_receipt_sha256")
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def build_reviewed_coco(
    *,
    projection_attempts: Path,
    components: Path,
    image_authorities: Path,
    component_authorities: Path,
    output_directory: Path,
    public_release: bool = False,
    rights_authorities: Path | None = None,
) -> dict[str, Any]:
    """Export ordinary detector COCO only with complete explicit review authority.

    The exporter never infers categories, visibility, negatives, or body geometry from
    raw candidates. Incomplete inputs must remain in canonical candidate/review tables.
    """
    if public_release:
        raise CocoRefusal(
            "public Stage 8 v1 export is unconditionally blocked until photo and CAD geometry rights are modeled"
        )
    input_paths = {
        "projection_attempts": projection_attempts,
        "components": components,
        "image_authorities": image_authorities,
        "component_authorities": component_authorities,
    }
    if rights_authorities is not None:
        input_paths["rights_authorities"] = rights_authorities
    inputs = {name: sha256_file(path) for name, path in input_paths.items()}
    request = {
        "implementation": VERSION,
        "inputs": inputs,
        "public_release": public_release,
    }
    fingerprint = stable_fingerprint(request, domain="ecad-corpus.stage8.coco/v1")
    if output_directory.exists():
        return _completed(output_directory, fingerprint)

    projections = pq.read_table(projection_attempts).to_pylist()
    component_by_id = {
        str(row["component_id"]): row for row in pq.read_table(components).to_pylist()
    }
    image_rows = pq.read_table(image_authorities).to_pylist()
    authority_rows = pq.read_table(component_authorities).to_pylist()
    image_by_id: dict[str, dict[str, Any]] = {}
    for row in image_rows:
        image_id = str(row.get("photo_file_location_id") or "")
        if not image_id or image_id in image_by_id:
            raise CocoRefusal("image authority IDs must be nonempty and unique")
        if (
            row.get("review_task") != IMAGE_AUTHORITY
            or _strict_authority_bool(row, "exhaustive") is not True
            or _strict_authority_bool(row, "visible_board_mounted_scope") is not True
            or not _authority_receipt(row)
        ):
            raise CocoRefusal(f"image lacks exhaustive_visible_board_mounted authority: {image_id}")
        image_by_id[image_id] = row
    authority_by_projection: dict[str, dict[str, Any]] = {}
    for row in authority_rows:
        _strict_authority_bool(row, "include_annotation")
        projection_id = str(row.get("projection_id") or "")
        if not projection_id or projection_id in authority_by_projection:
            raise CocoRefusal("component authority projection IDs must be nonempty and unique")
        authority_by_projection[projection_id] = row

    candidates_by_image: dict[str, list[dict[str, Any]]] = {}
    for row in projections:
        if row.get("status") == "candidate":
            if row.get("amodal") is not True or row.get("detector_truth") is not False:
                raise CocoRefusal("projection table contains prohibited supervision semantics")
            candidates_by_image.setdefault(str(row["photo_file_location_id"]), []).append(row)
    unknown_images = set(image_by_id) - set(candidates_by_image)
    if unknown_images:
        raise CocoRefusal("image authority references images absent from canonical projections")

    positives = []
    for projection_id, authority in sorted(authority_by_projection.items()):
        if authority.get("include_annotation") is not True:
            continue
        projection = next(
            (row for row in projections if str(row["projection_id"]) == projection_id), None
        )
        if projection is None or projection.get("status") != "candidate":
            raise CocoRefusal(f"positive lacks successful canonical projection: {projection_id}")
        image_id = str(projection["photo_file_location_id"])
        if image_id not in image_by_id:
            raise CocoRefusal(f"positive image lacks exhaustive authority: {projection_id}")
        if (
            _strict_authority_bool(authority, "visible_present") is not True
            or _strict_authority_bool(authority, "component_projection_reviewed") is not True
            or _strict_authority_bool(authority, "body_geometry_authority") is not True
            or not _authority_receipt(authority)
        ):
            raise CocoRefusal(f"positive lacks visibility/projection/body authority: {projection_id}")
        if projection.get("geometry_source") != "fab":
            raise CocoRefusal(f"positive does not preserve Fab geometry provenance: {projection_id}")
        component = component_by_id.get(str(projection["component_id"]))
        if component is None:
            raise CocoRefusal(f"positive component is absent: {projection_id}")
        category_name = authority.get("category_name")
        if not isinstance(category_name, str) or not category_name.strip():
            raise CocoRefusal(f"positive has no explicit category (unknown->U forbidden): {projection_id}")
        positives.append((projection, authority, category_name.strip()))

    if not image_by_id:
        raise CocoRefusal("ordinary training COCO requires at least one exhaustively reviewed image")
    if not positives:
        raise CocoRefusal("ordinary training COCO requires at least one reviewed positive and category")

    category_names = sorted({category for _, _, category in positives})
    category_ids = {name: index + 1 for index, name in enumerate(category_names)}
    sorted_images = sorted(image_by_id)
    image_ids = {value: index + 1 for index, value in enumerate(sorted_images)}
    images = []
    for value in sorted_images:
        candidate = candidates_by_image[value][0]
        images.append(
            {
                "id": image_ids[value],
                "file_name": _safe_file_name(image_by_id[value].get("frozen_file_name") or value),
                "width": int(candidate["photo_width"]),
                "height": int(candidate["photo_height"]),
                "ecad_photo_file_location_id": value,
            }
        )
    annotations = []
    for annotation_id, (projection, _, category_name) in enumerate(
        sorted(positives, key=lambda item: str(item[0]["projection_id"])), 1
    ):
        polygon = json.loads(projection["projected_polygon_json"])
        bbox = json.loads(projection["projected_bbox_xywh_json"])
        annotations.append(
            {
                "id": annotation_id,
                "image_id": image_ids[str(projection["photo_file_location_id"])],
                "category_id": category_ids[category_name],
                "bbox": bbox,
                "area": float(projection["projected_area_px2"]),
                "segmentation": [[coordinate for point in polygon for coordinate in point]],
                "iscrowd": 0,
                "ecad_projection_id": projection["projection_id"],
                "ecad_cad_expected_population": component_by_id[
                    str(projection["component_id"])
                ]["cad_expected_population"],
            }
        )
    coco = {
        "info": {
            "description": "Review-authorized visible board-mounted components",
            "version": VERSION,
            "candidate_source_semantics": "canonical_amodal_candidates_reviewed_to_visible_truth",
        },
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": category_ids[name], "name": name, "supercategory": "component"}
            for name in category_names
        ],
    }
    staging = create_staging_directory(output_directory)
    try:
        (staging / "instances.json").write_text(
            json.dumps(coco, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8"
        )
        success = {
            "schema_version": f"{VERSION}-success",
            "request_fingerprint": fingerprint,
            "images": len(images),
            "annotations": len(annotations),
            "categories": len(category_names),
            "public_release": public_release,
            "outputs": {"instances.json": sha256_file(staging / "instances.json")},
        }
        _write_json(staging / "request.json", {**request, "request_fingerprint": fingerprint})
        _write_json(staging / "success.json", success)
        promote_directory(staging, output_directory)
        return success
    except BaseException:
        discard_staging_directory(staging)
        raise
