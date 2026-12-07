"""Public Stage 8 component labels under the release rights model (decision 0037).

``stage8-public-component-labels/v1`` is derived from one internal nominal COCO export and
emits exactly:

* for every mapping (CC BY 4.0): an image record with **no pixels** (photo content hash and
  catalog identifiers from which a link is resolved), the frame convention, the development
  split, and the board->render, render->photo and board->photo matrices; and per component
  the projected position (CAD origin), box, polygon, category, reference designator and CAD
  DNP flag;
* only for ``open_cad`` mappings of the explicit rights-class table: per-pad geometry (board
  millimetres and photo pixels, electrical pad number, pad type, copper membership) under
  the CAD's own license expressions.

Nothing else is written: no pixels, no component value/footprint strings, no geometry for
reference-only CAD. ``human_authority`` and ``training_authority`` stay false.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.storage.atomic import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .transforms import homography_from_json, project_polygon, transform_point

PUBLIC_LABELS_VERSION = "stage8-public-component-labels/v1"
NOMINAL_SOURCE_VERSIONS = frozenset(
    {
        "stage8-nominal-design-intent-coco/v1-success",
        "stage8-nominal-design-intent-coco/v1.1-success",
    }
)
# The single rights authority is the release per-mapping table (2026-09-29): the
# frozen submission policy plus the release rights decisions ("open if ANY alias CAD location
# is mirrored"). This exporter consumes it by SHA-256 and never derives a class of its own.
RIGHTS_RULE_IDS = frozenset({"boards-in-the-wild.cad-rights-class/v1-any-alias"})
LABEL_LICENSE = {"id": 1, "name": "CC-BY-4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}
IMAGE_FIELDS = (
    "id",
    "file_name",
    "width",
    "height",
    "relation_id",
    "photo_sha256",
    "photo_file_location_id",
    "photo_coordinate_frame",
    "photo_exif_orientation",
    "side",
    "source_format",
    "development_split",
    "leakage_family_id",
    "split_rule_id",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified(root: Path, expected: str, schema: str | frozenset[str], names: tuple[str, ...]) -> dict:
    if _sha256(root / "success.json") != expected:
        raise ValueError(f"public_labels_receipt_checksum_mismatch:{root.name}")
    success = json.loads((root / "success.json").read_text())
    allowed = {schema} if isinstance(schema, str) else schema
    if success.get("schema_version") not in allowed:
        raise ValueError(f"public_labels_receipt_schema_mismatch:{root.name}")
    for name in names:
        if _sha256(root / name) != success["outputs"][name]:
            raise ValueError(f"public_labels_checksum_mismatch:{name}")
    return success


def export_public_labels(
    *,
    nominal_directory: Path,
    nominal_success_sha256: str,
    merge_directory: Path,
    merge_success_sha256: str,
    rights_directory: Path,
    rights_success_sha256: str,
    accepted_mappings: Path,
    accepted_mappings_sha256: str,
    output_directory: Path,
) -> dict[str, Any]:
    _verified(
        nominal_directory,
        nominal_success_sha256,
        NOMINAL_SOURCE_VERSIONS,
        ("nominal_design_intent_coco.json", "transform_bundle.parquet"),
    )
    merge = _verified(
        merge_directory,
        merge_success_sha256,
        frozenset(
            {
                "stage8-canonical-component-merge/v5-success",
                "stage8-canonical-component-merge/v6-success",
            }
        ),
        ("components.parquet", "component_geometries.parquet", "pad_attributes.parquet"),
    )
    if _sha256(rights_directory / "success.json") != rights_success_sha256:
        raise ValueError("public_labels_rights_receipt_checksum_mismatch")
    rights_receipt = json.loads((rights_directory / "success.json").read_text())
    if rights_receipt.get("rule_id") not in RIGHTS_RULE_IDS:
        raise ValueError("public_labels_rights_rule_not_authoritative")
    if _sha256(rights_directory / "rights_classes.parquet") != rights_receipt.get(
        "rights_classes_sha256"
    ):
        raise ValueError("public_labels_rights_table_checksum_mismatch")
    if _sha256(accepted_mappings) != accepted_mappings_sha256:
        raise ValueError("public_labels_accepted_checksum_mismatch")
    request = {
        "implementation": PUBLIC_LABELS_VERSION,
        "nominal_success_sha256": nominal_success_sha256,
        "merge_success_sha256": merge_success_sha256,
        "rights_success_sha256": rights_success_sha256,
        "rights_rule_id": rights_receipt["rule_id"],
        "accepted_mappings_sha256": accepted_mappings_sha256,
        "label_license": LABEL_LICENSE["name"],
        "module_sha256": _sha256(Path(__file__)),
    }
    fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    if output_directory.exists():
        existing = json.loads((output_directory / "success.json").read_text())
        if existing.get("request_fingerprint") != fingerprint:
            raise FileExistsError(f"public labels output has another fingerprint: {output_directory}")
        return {**existing, "no_op": True}

    coco = json.loads((nominal_directory / "nominal_design_intent_coco.json").read_text())
    bundle = {
        row["relation_id"]: row
        for row in pq.read_table(nominal_directory / "transform_bundle.parquet").to_pylist()
    }
    rights = {
        row["relation_id"]: row
        for row in pq.read_table(rights_directory / "rights_classes.parquet").to_pylist()
    }
    catalog = {
        row["relation_id"]: row
        for row in pq.read_table(
            accepted_mappings,
            columns=["relation_id", "logical_root_id", "relative_path", "source_record_ids"],
        ).to_pylist()
    }
    origins = {
        row["component_id"]: (row["x_mm"], row["y_mm"])
        for row in pq.read_table(
            merge_directory / "components.parquet", columns=["component_id", "x_mm", "y_mm"]
        ).to_pylist()
    }
    for relation_id, row in rights.items():
        if row["geometry_rights_class"] not in {"open_cad", "reference_only_cad"}:
            raise ValueError("public_labels_rights_class_invalid")
    images, annotations = [], []
    open_components: dict[str, list[tuple[str, str, str]]] = {}
    for image in coco["images"]:
        relation_id = image["relation_id"]
        klass = rights[relation_id]["geometry_rights_class"]
        record = {field: image[field] for field in IMAGE_FIELDS}
        record["file_name"] = f"link-only:{image['photo_sha256']}"
        row = catalog[relation_id]
        record.update(
            {
                "photo_pixels_published": False,
                "photo_logical_root_id": row["logical_root_id"],
                "photo_relative_path": row["relative_path"],
                "photo_source_record_ids": list(row["source_record_ids"] or []),
                "geometry_rights_class": klass,
                "cad_rights_mixed_alias": bool(rights[relation_id].get("mixed_alias")),
                "cad_rights_rule_id": rights[relation_id]["rights_class_rule_id"],
                "board_to_render_matrix": json.loads(bundle[relation_id]["board_to_render_matrix_json"]),
                "render_to_photo_matrix": json.loads(bundle[relation_id]["render_to_photo_matrix_json"]),
                "board_to_photo_matrix": image["board_to_photo_matrix"],
                "transform_route": image["transform_route"],
                "license": LABEL_LICENSE["id"],
                "human_authority": False,
                "training_authority": False,
            }
        )
        images.append(record)
    image_by_id = {image["id"]: image for image in images}
    for annotation in coco["annotations"]:
        image = image_by_id[annotation["image_id"]]
        attributes = annotation["attributes"]
        matrix = homography_from_json(json.dumps(image["board_to_photo_matrix"]))
        position = transform_point(matrix, origins[attributes["component_id"]])
        annotations.append(
            {
                "id": annotation["id"],
                "image_id": annotation["image_id"],
                "category_id": annotation["category_id"],
                "bbox": annotation["bbox"],
                "segmentation": annotation["segmentation"],
                "area": annotation["area"],
                "iscrowd": 0,
                "position_xy": [round(position[0], 3), round(position[1], 3)],
                "reference": attributes["reference"],
                "cad_dnp": attributes["cad_dnp"],
                "component_id": attributes["component_id"],
                "license": LABEL_LICENSE["id"],
            }
        )
        if image["geometry_rights_class"] == "open_cad":
            open_components.setdefault(attributes["component_id"], []).append(
                (image["relation_id"], attributes["reference"], str(annotation["image_id"]))
            )

    pad_attributes = {
        row["geometry_id"]: row
        for row in pq.read_table(
            merge_directory / "pad_attributes.parquet",
            columns=["geometry_id", "pad_type", "has_copper"],
        ).to_pylist()
    }
    pads = []
    for geometry in pq.read_table(
        merge_directory / "component_geometries.parquet",
        columns=[
            "geometry_id",
            "component_id",
            "geometry_source",
            "polygon_mm_json",
            "geometry_valid",
            "electrical_pad_number",
        ],
    ).to_pylist():
        if geometry["geometry_source"] != "pad" or not geometry["geometry_valid"]:
            continue
        for relation_id, reference, image_id in open_components.get(geometry["component_id"], []):
            image = image_by_id[int(image_id)]
            polygon = [tuple(point) for point in json.loads(geometry["polygon_mm_json"])]
            try:
                projected = json.loads(
                    project_polygon(
                        polygon,
                        homography_from_json(json.dumps(image["board_to_photo_matrix"])),
                        image_width=image["width"],
                        image_height=image["height"],
                    )["projected_polygon_json"]
                )
            except ValueError:
                projected = None
            attributes = pad_attributes.get(geometry["geometry_id"], {})
            pads.append(
                {
                    "relation_id": relation_id,
                    "image_id": int(image_id),
                    "component_id": geometry["component_id"],
                    "reference": reference,
                    "geometry_id": geometry["geometry_id"],
                    "electrical_pad_number": geometry["electrical_pad_number"],
                    "pad_type": attributes.get("pad_type"),
                    "has_copper": attributes.get("has_copper"),
                    "polygon_board_mm_json": geometry["polygon_mm_json"],
                    "polygon_photo_px_json": None if projected is None else json.dumps(projected),
                    "cad_license_expressions_json": rights[relation_id]["cad_license_expressions_json"],
                }
            )
    classes = Counter(image["geometry_rights_class"] for image in images)
    info = {
        "description": "Boards in the Wild public component labels: nominal CAD design intent "
        "(amodal) projected into photographs; photographs are links only.",
        "version": PUBLIC_LABELS_VERSION,
        "label_license": LABEL_LICENSE["name"],
        "photo_coordinate_frame": coco["info"]["photo_coordinate_frame"],
        "category_policy": coco["info"]["category_policy"],
    }
    public = {
        "info": info,
        "licenses": [LABEL_LICENSE],
        "categories": coco["categories"],
        "images": images,
        "annotations": annotations,
    }
    summary = {
        "schema_version": PUBLIC_LABELS_VERSION,
        "request_fingerprint": fingerprint,
        "images": len(images),
        "annotations": len(annotations),
        "images_by_geometry_rights_class": dict(classes),
        "open_cad_pads": len(pads),
        "photo_pixels_published": 0,
        "fields": {
            "all_mappings_image": sorted(images[0]) if images else [],
            "all_mappings_annotation": sorted(annotations[0]) if annotations else [],
            "open_cad_only_pad": sorted(pads[0]) if pads else [],
        },
        "merge_schema": merge["schema_version"],
    }
    staging = create_staging_directory(output_directory)
    try:
        (staging / "public_component_labels.json").write_text(
            json.dumps(public, separators=(",", ":"), sort_keys=True) + "\n"
        )
        for split in ("development_train", "development_validation", "development_test"):
            keep = {image["id"] for image in images if image["development_split"] == split}
            subset = {
                **public,
                "info": {**info, "development_split": split},
                "images": [image for image in images if image["id"] in keep],
                "annotations": [a for a in annotations if a["image_id"] in keep],
            }
            (staging / f"public_component_labels.{split}.json").write_text(
                json.dumps(subset, separators=(",", ":"), sort_keys=True) + "\n"
            )
        pq.write_table(pa.Table.from_pylist(pads), staging / "open_cad_pads.parquet")
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        (staging / "request.json").write_text(
            json.dumps({**request, "request_fingerprint": fingerprint}, indent=2, sort_keys=True) + "\n"
        )
        outputs = {path.name: _sha256(path) for path in sorted(staging.iterdir())}
        result = {
            "schema_version": f"{PUBLIC_LABELS_VERSION}-success",
            "request_fingerprint": fingerprint,
            "images": len(images),
            "annotations": len(annotations),
            "open_cad_pads": len(pads),
            "photo_pixels_published": 0,
            "public_release_rights_model": "decision 0037",
            "outputs": outputs,
        }
        (staging / "success.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_directory)
        return result
    except BaseException:
        discard_staging_directory(staging)
        raise
