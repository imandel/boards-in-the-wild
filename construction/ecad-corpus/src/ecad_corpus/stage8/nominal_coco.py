"""Nominal design-intent COCO export from a merged canonical Stage 8 namespace.

This is **not** the fail-closed training exporter in ``coco.py``; that exporter's refusals
stay intact. A nominal annotation means exactly: *the amodal instance region CAD says a
component occupies, carried into the photograph through the accepted Stage-7 homography*.
Visibility, occupancy and population are unknown; CAD DNP intent is carried as an
attribute. Every image and annotation has ``human_authority=false`` and
``training_authority=false``. Public release is refused: photo and CAD-derived geometry
rights are not modeled.

Coordinates are in the matcher photo frame recorded by the plan
(``matcher_cv2_imread_color_exif_applied/v1``): the photo as ``cv2.imread(path,
IMREAD_COLOR)`` decodes it, EXIF orientation applied. Width and height are that frame's.

Instance region: the existing F7 extent selector's ``body_plus_pad_land_envelope_candidate``
(convex hull of the component's connected Fab body and its pad lands; pad lands alone when
no Fab body is provable; pad lands for mated receptacles). Categories follow the FPIC
designator schema, decided by copper geometry first (see ``categorize``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.sources.fpic import FPIC_CLASSES
from ecad_corpus.storage.atomic import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from . import extent_selector
from .extent_selector import select_extents
from .transforms import homography_from_json, project_polygon

# v1.1 (2026-09-29) adds an optional, checksum-bound published-set filter (e.g. v3-safe). Without
# it the output is exactly v1's; with it, mappings outside the set are listed as unprojected.
NOMINAL_COCO_VERSION = "stage8-nominal-design-intent-coco/v1.1"
CATEGORY_POLICY_VERSION = "stage8-fpic-copper-geometry-category-policy/v1"
MATCHER_PHOTO_FRAME = "matcher_cv2_imread_color_exif_applied/v1"
EXTENSION_CATEGORIES = ("board_hardware", "unresolved_component")
CATEGORIES = (*FPIC_CLASSES, *EXTENSION_CATEGORIES)
_PREFIX = re.compile(r"^([A-Za-z]+)")

# Terminal-count ranges within which a designator prefix is geometrically admissible.
# A prefix outside its range is evidence against itself, and the component falls back to
# ``unresolved_component``; it is never forced into the named class.
_ADMISSIBLE_TERMINALS: dict[str, tuple[int, int]] = {
    "R": (2, 2), "C": (2, 2), "L": (2, 2), "FB": (2, 2), "F": (2, 2),
    "D": (2, 8), "CR": (2, 8), "LED": (2, 8),
    "Q": (3, 64), "QA": (4, 10_000),
    "U": (3, 10_000), "IC": (3, 10_000), "T": (3, 10_000),
    "RA": (4, 10_000), "RN": (4, 10_000), "CRA": (4, 10_000),
    "J": (2, 10_000), "P": (2, 10_000), "JP": (2, 10_000), "SW": (2, 10_000),
    "BTN": (2, 10_000), "S": (2, 10_000), "M": (2, 10_000), "V": (2, 10_000),
    "TP": (1, 1),
}
assert set(_ADMISSIBLE_TERMINALS) == set(FPIC_CLASSES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copper_terminals(pads: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Return (copper pad count, distinct copper terminals, non-copper pad count).

    Terminals are distinct nonempty electrical pad numbers among copper pads; unnumbered
    copper pads each count as one terminal. A thermal pad sharing a number is one terminal.
    """
    copper = [pad for pad in pads if pad["has_copper"]]
    numbered = {pad["electrical_pad_number"] for pad in copper if pad["electrical_pad_number"]}
    unnumbered = sum(1 for pad in copper if not pad["electrical_pad_number"])
    return len(copper), len(numbered) + unnumbered, len(pads) - len(copper)


def geometry_class(terminals: int) -> str:
    if terminals <= 0:
        return "no_copper"
    if terminals == 1:
        return "single_terminal"
    if terminals == 2:
        return "two_terminal"
    if terminals == 3:
        return "three_terminal"
    return "multi_terminal"


def categorize(reference: str, terminals: int) -> tuple[str | None, str]:
    """Return (category or None when excluded, category source).

    Geometry decides first: no copper terminal is not a component (excluded); a single
    copper terminal is board hardware (FPIC ``TP`` only when the designator also says TP).
    Otherwise the designator prefix is evidence that may choose an FPIC class only when
    the terminal count is admissible for it.
    """
    if terminals <= 0:
        return None, "geometry_no_copper_terminal"
    match = _PREFIX.match(reference or "")
    prefix = match[1].upper() if match else ""
    if prefix in _ADMISSIBLE_TERMINALS:
        low, high = _ADMISSIBLE_TERMINALS[prefix]
        if low <= terminals <= high:
            return prefix, "designator_evidence_geometry_admissible"
        if terminals == 1:
            return "board_hardware", "geometry_single_terminal_designator_inadmissible"
        return "unresolved_component", "designator_geometry_inadmissible"
    if terminals == 1:
        return "board_hardware", "geometry_single_terminal"
    if not prefix:
        return "unresolved_component", "no_designator"
    return "unresolved_component", "designator_not_fpic_class"


def _flatten(points: list[list[float]]) -> list[float]:
    return [round(value, 3) for point in points for value in point]


def _module_identity() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {
        name: sha256_file(here / name)
        for name in ("nominal_coco.py", "extent_selector.py", "transforms.py")
    }


SPLIT_CONTRACTS = {
    # v2 tables: the family-hash rule itself; additive tables: its v3 extension.
    "stage8-paper-development-split/v1-success": "stage8-development-split/v1",
    "stage8-paper-development-split/v2-success": "stage8-development-split-extension/v1",
    # v1.1 byte closure (photo SHA-256 added to the family closure), v2 or additive tables.
    "stage8-paper-development-split/v3-success": "stage8-development-split/v1.1-byte-closure",
    # same rule; the producer also accepts tables that drop prior relations (v3 is not additive)
    "stage8-paper-development-split/v4-success": "stage8-development-split/v1.1-byte-closure",
}


def _load_split(split_directory: Path | None, split_success_sha256: str | None) -> dict[str, dict]:
    """Relation -> (family, split) from the frozen family-hash development split."""
    if split_directory is None:
        return {}
    if split_success_sha256 is None or sha256_file(split_directory / "success.json") != (
        split_success_sha256
    ):
        raise ValueError("nominal_coco_split_receipt_checksum_mismatch")
    success = json.loads((split_directory / "success.json").read_text())
    if SPLIT_CONTRACTS.get(success.get("schema_version")) != success.get("split_rule_id"):
        raise ValueError("nominal_coco_split_contract_mismatch")
    table = split_directory / "development_split.parquet"
    if sha256_file(table) != success["outputs"]["development_split.parquet"]:
        raise ValueError("nominal_coco_split_table_checksum_mismatch")
    return {row["relation_id"]: row for row in pq.read_table(table).to_pylist()}


def export_nominal_coco(
    *,
    merge_directory: Path,
    output_directory: Path,
    public_release: bool = False,
    split_directory: Path | None = None,
    split_success_sha256: str | None = None,
    subset_table: Path | None = None,
    subset_table_sha256: str | None = None,
    subset_name: str | None = None,
) -> dict[str, Any]:
    """Write the nominal COCO export for every transformed mapping of one merged product."""
    if public_release:
        raise ValueError("nominal_coco_public_release_refused_rights_not_modeled")
    splits = _load_split(split_directory, split_success_sha256)
    subset: set[str] | None = None
    if (subset_table is None) != (subset_table_sha256 is None) or (
        (subset_table is None) != (subset_name is None)
    ):
        raise ValueError("nominal_coco_subset_arguments_must_be_supplied_together")
    if subset_table is not None:
        if sha256_file(subset_table) != subset_table_sha256:
            raise ValueError("nominal_coco_subset_checksum_mismatch")
        subset = {
            row["relation_id"]
            for row in pq.read_table(subset_table, columns=["relation_id"]).to_pylist()
        }
    success = json.loads((merge_directory / "success.json").read_text())
    if not str(success.get("schema_version", "")).startswith("stage8-canonical-component-merge/"):
        raise ValueError("nominal_coco_requires_canonical_merge")
    needed = (
        "work_items.parquet",
        "transforms.parquet",
        "components.parquet",
        "component_geometries.parquet",
        "pad_attributes.parquet",
        "occupancy_states.parquet",
        "planning_abstentions.parquet",
    )
    for name in needed:
        digest = success.get("outputs", {}).get(name)
        if digest is None:
            raise ValueError(f"nominal_coco_merge_missing_{name}")
        if sha256_file(merge_directory / name) != digest:
            raise ValueError(f"nominal_coco_merge_checksum_mismatch_{name}")
    request = {
        "implementation": NOMINAL_COCO_VERSION,
        "category_policy": CATEGORY_POLICY_VERSION,
        "extent_selector": extent_selector.VERSION,
        "module_sha256": _module_identity(),
        "merge_success_sha256": sha256_file(merge_directory / "success.json"),
        "photo_coordinate_frame": MATCHER_PHOTO_FRAME,
        "public_release": False,
        "split_success_sha256": split_success_sha256,
        "split_rule_id": next(iter(splits.values()))["split_rule_id"] if splits else None,
        "subset_name": subset_name,
        "subset_table_sha256": subset_table_sha256,
    }
    fingerprint = hashlib.sha256(
        json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_directory.exists():
        existing = json.loads((output_directory / "success.json").read_text())
        if existing.get("request_fingerprint") != fingerprint:
            raise FileExistsError(f"nominal COCO output has another fingerprint: {output_directory}")
        for name, digest in existing["outputs"].items():
            if sha256_file(output_directory / name) != digest:
                raise ValueError(f"nominal COCO output checksum mismatch: {name}")
        return {**existing, "no_op": True}

    work = {row["relation_id"]: row for row in pq.read_table(merge_directory / "work_items.parquet").to_pylist()}
    transforms = {
        row["relation_id"]: row
        for row in pq.read_table(merge_directory / "transforms.parquet").to_pylist()
    }
    components = {
        row["component_id"]: row
        for row in pq.read_table(merge_directory / "components.parquet").to_pylist()
    }
    copper = {
        row["geometry_id"]: bool(row["has_copper"])
        for row in pq.read_table(
            merge_directory / "pad_attributes.parquet", columns=["geometry_id", "has_copper"]
        ).to_pylist()
    }
    geometries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pq.read_table(
        merge_directory / "component_geometries.parquet",
        columns=[
            "geometry_id",
            "component_id",
            "geometry_source",
            "source_primitive",
            "polygon_mm_json",
            "geometry_valid",
            "electrical_pad_number",
        ],
    ).to_pylist():
        geometries[row["component_id"]].append(row)
    occupancy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pq.read_table(
        merge_directory / "occupancy_states.parquet",
        columns=["relation_id", "component_id", "cad_expected_population"],
    ).to_pylist():
        occupancy[row["relation_id"]].append(row)
    abstentions = pq.read_table(merge_directory / "planning_abstentions.parquet").to_pylist()

    images: list[dict[str, Any]] = []
    bundle: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    unprojected: list[dict[str, Any]] = [
        {
            "relation_id": row["relation_id"],
            "stage": "planning",
            "reason_code": row["reason_code"],
            "protected_role": row.get("protected_role"),
        }
        for row in abstentions
    ]
    image_id = 0
    annotation_id = 0
    for relation_id in sorted(work):
        item = work[relation_id]
        if subset is not None and relation_id not in subset:
            unprojected.append(
                {
                    "relation_id": relation_id,
                    "stage": "published_set",
                    "reason_code": f"not_in_{subset_name}",
                    "protected_role": item.get("protected_role"),
                }
            )
            continue
        transform = transforms.get(relation_id)
        if transform is None or transform["status"] != "succeeded":
            unprojected.append(
                {
                    "relation_id": relation_id,
                    "stage": "transform",
                    "reason_code": transform["reason_code"] if transform else "missing_transform",
                    "protected_role": item.get("protected_role"),
                }
            )
            continue
        if item["photo_coordinate_frame"] != MATCHER_PHOTO_FRAME:
            raise ValueError("nominal_coco_photo_frame_mismatch")
        matrix = homography_from_json(transform["board_to_photo_matrix_json"])
        width, height = int(item["photo_width"]), int(item["photo_height"])
        image_id += 1
        split_row = splits.get(relation_id)
        if splits and split_row is None:
            raise ValueError("nominal_coco_relation_missing_from_split")
        details = json.loads(transform["transform_details_json"] or "{}")
        route = (
            "marker:" + str(details.get("marker_fallback_trigger"))
            if transform["reason_code"] == "validated_marker_derived_boardfit_transform"
            else transform["reason_code"]
        )
        images.append(
            {
                "id": image_id,
                "file_name": f"{item['photo_sha256']}",
                "width": width,
                "height": height,
                "relation_id": relation_id,
                "photo_sha256": item["photo_sha256"],
                "photo_file_location_id": item["photo_file_location_id"],
                "photo_coordinate_frame": item["photo_coordinate_frame"],
                "photo_exif_orientation": item["photo_exif_orientation"],
                "normalized_sha256": item["normalized_sha256"],
                "side": item["side"],
                "source_format": item["source_format"],
                "source_group": item["source_group"],
                "protected_role": item["protected_role"],
                "development_split": None if split_row is None else split_row["development_split"],
                "leakage_family_id": None if split_row is None else split_row["leakage_family_id"],
                "split_rule_id": None if split_row is None else split_row["split_rule_id"],
                "transform_route": route,
                "board_to_photo_matrix": json.loads(transform["board_to_photo_matrix_json"]),
                "human_authority": False,
                "training_authority": False,
            }
        )
        # Per-mapping transform bundle: board millimetres (KiCad SVG board frame, see
        # geometry.GEOMETRY_COORDINATE_CONVENTION) -> Stage-7 render -> matcher photo frame,
        # so consumers can carry pads, nets, vias, tracks or silkscreen themselves.
        bundle.append(
            {
                "relation_id": relation_id,
                "image_id": image_id,
                "normalized_sha256": item["normalized_sha256"],
                "side": item["side"],
                "photo_sha256": item["photo_sha256"],
                "photo_coordinate_frame": item["photo_coordinate_frame"],
                "photo_width": width,
                "photo_height": height,
                "transform_route": route,
                "board_bbox_json": transform["board_bbox_json"],
                "board_to_render_matrix_json": transform["board_to_render_matrix_json"],
                "render_to_photo_matrix_json": transform["render_to_photo_matrix_json"],
                "board_to_photo_matrix_json": transform["board_to_photo_matrix_json"],
            }
        )
        for occupancy_row in sorted(occupancy.get(relation_id, []), key=lambda r: r["component_id"]):
            component = components[occupancy_row["component_id"]]
            rows = geometries.get(component["component_id"], [])
            pads = [
                {**row, "has_copper": copper.get(row["geometry_id"], False)}
                for row in rows
                if row["geometry_source"] == "pad"
            ]
            copper_pads, terminals, noncopper = copper_terminals(pads)
            category, category_source = categorize(component["reference"], terminals)
            base = {
                "relation_id": relation_id,
                "development_split": None if split_row is None else split_row["development_split"],
                "component_id": component["component_id"],
                "reference": component["reference"],
                "protected_role": item["protected_role"],
                "source_format": item["source_format"],
                "side": item["side"],
                "terminals": terminals,
                "geometry_class": geometry_class(terminals),
                "category_source": category_source,
                "cad_expected_population": occupancy_row["cad_expected_population"],
            }
            if category is None:
                exclusions.append({**base, "reason_code": category_source})
                continue
            _, instance = select_extents(component, rows)
            if instance.status != "candidate" or instance.polygon_mm_json is None:
                exclusions.append(
                    {**base, "reason_code": f"extent_refused:{instance.refusal_reason}"}
                )
                continue
            polygon = [tuple(point) for point in json.loads(instance.polygon_mm_json)]
            try:
                projected = project_polygon(polygon, matrix, image_width=width, image_height=height)
            except ValueError as error:
                exclusions.append({**base, "reason_code": f"projection:{error}"})
                continue
            points = json.loads(projected["projected_polygon_json"])
            bbox = json.loads(projected["projected_bbox_xywh_json"])
            annotation_id += 1
            dnp = occupancy_row["cad_expected_population"] == "expected_absent_dnp"
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": CATEGORIES.index(category) + 1,
                    "segmentation": [_flatten(points)],
                    "bbox": [round(value, 3) for value in bbox],
                    "area": round(float(projected["projected_area_px2"]), 3),
                    "iscrowd": 0,
                    "attributes": {
                        "relation_id": relation_id,
                        "component_id": component["component_id"],
                        "reference": component["reference"],
                        "value": component["value"],
                        "footprint": component["footprint"],
                        "cad_expected_population": occupancy_row["cad_expected_population"],
                        "cad_dnp": dnp,
                        "copper_pads": copper_pads,
                        "terminals": terminals,
                        "noncopper_pads": noncopper,
                        "geometry_class": geometry_class(terminals),
                        "category_source": category_source,
                        "extent_source": instance.selector_source,
                        "amodal": True,
                        "visibility": "unknown",
                        "occupancy": "unknown",
                        "human_authority": False,
                        "training_authority": False,
                    },
                }
            )
            annotation_rows.append(
                {
                    **base,
                    "annotation_id": annotation_id,
                    "image_id": image_id,
                    "category": category,
                    "extent_source": instance.selector_source,
                    "area_px2": float(projected["projected_area_px2"]),
                    "bbox_x": float(bbox[0]),
                    "bbox_y": float(bbox[1]),
                    "bbox_w": float(bbox[2]),
                    "bbox_h": float(bbox[3]),
                    "segmentation_json": json.dumps(points, separators=(",", ":")),
                }
            )

    per_image = Counter(row["image_id"] for row in annotation_rows)
    counts = sorted(per_image.get(image["id"], 0) for image in images)

    def quantile(q: float) -> int:
        return counts[min(len(counts) - 1, int(q * (len(counts) - 1)))] if counts else 0

    summary = {
        "schema_version": NOMINAL_COCO_VERSION,
        "request_fingerprint": fingerprint,
        "mappings_in_merge_plan": len(work) + len(abstentions),
        "subset_name": subset_name,
        "subset_relations": None if subset is None else len(subset),
        "coco_images": len(images),
        "coco_images_with_ge1_annotation": sum(1 for image in images if per_image.get(image["id"])),
        "projected_components": len(annotations),
        "projected_components_expected_present": sum(
            1 for a in annotations if not a["attributes"]["cad_dnp"]
        ),
        "projected_components_cad_dnp": sum(1 for a in annotations if a["attributes"]["cad_dnp"]),
        "side_components_considered": len(annotations) + len(exclusions),
        "excluded_components_by_reason": dict(
            Counter(row["reason_code"] for row in exclusions).most_common()
        ),
        "unprojected_mappings_by_stage_reason": dict(
            Counter(f"{row['stage']}:{row['reason_code']}" for row in unprojected).most_common()
        ),
        "annotations_per_image": {
            "min": quantile(0.0),
            "p10": quantile(0.1),
            "p50": quantile(0.5),
            "p90": quantile(0.9),
            "max": quantile(1.0),
            "mean": (sum(counts) / len(counts)) if counts else 0.0,
        },
        "annotations_by_category": dict(
            Counter(row["category"] for row in annotation_rows).most_common()
        ),
        "annotations_by_category_source": dict(
            Counter(row["category_source"] for row in annotation_rows).most_common()
        ),
        "annotations_by_extent_source": dict(
            Counter(row["extent_source"] for row in annotation_rows).most_common()
        ),
        "images_by_protected_role": dict(Counter(image["protected_role"] for image in images)),
        "images_by_development_split": dict(
            Counter(str(image["development_split"]) for image in images)
        ),
        "annotations_by_development_split": dict(
            Counter(str(row["development_split"]) for row in annotation_rows)
        ),
        "annotations_by_protected_role": dict(
            Counter(row["protected_role"] for row in annotation_rows)
        ),
        "human_authority": False,
        "training_authority": False,
        "public_release": False,
    }
    coco = {
        "info": {
            "description": "Nominal design-intent component regions (amodal, CAD-projected); "
            "visibility and occupancy unknown; not human-verified; not for public release.",
            "version": NOMINAL_COCO_VERSION,
            "category_policy": CATEGORY_POLICY_VERSION,
            "photo_coordinate_frame": MATCHER_PHOTO_FRAME,
        },
        "licenses": [],
        "categories": [
            {
                "id": index + 1,
                "name": name,
                "supercategory": "fpic_designator_class"
                if name in FPIC_CLASSES
                else "extension",
            }
            for index, name in enumerate(CATEGORIES)
        ],
        "images": images,
        "annotations": annotations,
    }
    staging = create_staging_directory(output_directory)
    try:
        (staging / "nominal_design_intent_coco.json").write_text(
            json.dumps(coco, separators=(",", ":"), sort_keys=True) + "\n"
        )
        if splits:
            for split in ("development_train", "development_validation", "development_test"):
                keep = {image["id"] for image in images if image["development_split"] == split}
                subset = {
                    **coco,
                    "info": {
                        **coco["info"],
                        "development_split": split,
                        "split_rule_id": request["split_rule_id"],
                    },
                    "images": [image for image in images if image["id"] in keep],
                    "annotations": [a for a in annotations if a["image_id"] in keep],
                }
                (staging / f"nominal_design_intent_coco.{split}.json").write_text(
                    json.dumps(subset, separators=(",", ":"), sort_keys=True) + "\n"
                )
        for name, rows in (
            ("annotations", annotation_rows),
            ("exclusions", exclusions),
            ("unprojected_mappings", unprojected),
            ("transform_bundle", bundle),
        ):
            pq.write_table(pa.Table.from_pylist(rows), staging / f"{name}.parquet")
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        (staging / "request.json").write_text(
            json.dumps({**request, "request_fingerprint": fingerprint}, indent=2, sort_keys=True)
            + "\n"
        )
        outputs = {path.name: sha256_file(path) for path in sorted(staging.iterdir())}
        result = {
            "schema_version": f"{NOMINAL_COCO_VERSION}-success",
            "request_fingerprint": fingerprint,
            "coco_images": summary["coco_images"],
            "projected_components": summary["projected_components"],
            "human_authority": False,
            "training_authority": False,
            "public_release": False,
            "outputs": outputs,
        }
        (staging / "success.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_directory)
        return result
    except BaseException:
        discard_staging_directory(staging)
        raise


if not math.isfinite(1.0):  # pragma: no cover - keeps the math import honest for linters
    raise AssertionError
