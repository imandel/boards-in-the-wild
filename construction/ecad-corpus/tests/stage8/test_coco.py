from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecad_corpus.stage8.coco import CocoRefusal, build_reviewed_coco
from ecad_corpus.stage8.contracts import write_table

RECEIPT = "ab" * 32


def parquet(path: Path, rows: list[dict[str, object]]) -> None:
    pq.write_table(pa.Table.from_pylist(rows), path)


def canonical_inputs(tmp_path: Path) -> tuple[Path, Path]:
    projections = tmp_path / "projections.parquet"
    components = tmp_path / "components.parquet"
    write_table(projections, "projection_attempts", [{
        "projection_id": "projection1", "relation_id": "relation1",
        "stage7_instance_cluster_id": "cluster1", "component_id": "component1",
        "geometry_id": "geometry1", "geometry_source": "fab",
        "body_geometry_authority": False, "side": "F",
        "photo_file_location_id": "photo1", "photo_sha256": "12" * 32,
        "photo_width": 100, "photo_height": 80, "status": "candidate",
        "reason_code": "amodal_occupancy_unknown",
        "projected_polygon_json": "[[10,10],[20,10],[20,20],[10,20]]",
        "projected_bbox_xywh_json": "[10,10,10,10]", "projected_area_px2": 100.0,
        "projected_in_frame_fraction": 1.0, "amodal": True,
        "observed_occupancy": "unknown", "detector_truth": False,
        "annotation_eligible": False, "error_type": None, "error_message": None,
    }])
    write_table(components, "components", [{
        "component_id": "component1", "normalized_sha256": "34" * 32,
        "source_component_key": "R1", "source_format": "KiCad", "reference": "R1",
        "value": "10k", "footprint": "R0603", "side": "F", "x_mm": 1.0,
        "y_mm": 2.0, "rotation_deg": 0.0, "cad_expected_population": "expected_present",
        "population_evidence_type": "kicad_no_explicit_dnp", "population_evidence_value": None,
        "category_name": None, "category_status": "unmapped_no_fallback",
    }])
    return projections, components


def image_authority(path: Path, *, exhaustive: bool = True) -> None:
    parquet(path, [{
        "photo_file_location_id": "photo1",
        "review_task": "exhaustive_visible_board_mounted",
        "exhaustive": exhaustive, "visible_board_mounted_scope": True,
        "frozen_review_receipt_sha256": RECEIPT, "frozen_file_name": "photo1.jpg",
    }])


def component_authority(path: Path, *, body: bool = True, category: str = "resistor") -> None:
    parquet(path, [{
        "projection_id": "projection1", "include_annotation": True,
        "visible_present": True, "component_projection_reviewed": True,
        "body_geometry_authority": body, "category_name": category,
        "frozen_review_receipt_sha256": RECEIPT,
    }])


def test_coco_refuses_incomplete_authority_and_is_deterministic(tmp_path: Path) -> None:
    projections, components = canonical_inputs(tmp_path)
    images = tmp_path / "images.parquet"
    authorities = tmp_path / "authorities.parquet"
    image_authority(images, exhaustive=False)
    component_authority(authorities)
    with pytest.raises(CocoRefusal, match="exhaustive_visible_board_mounted"):
        build_reviewed_coco(
            projection_attempts=projections, components=components,
            image_authorities=images, component_authorities=authorities,
            output_directory=tmp_path / "refused",
        )
    image_authority(images, exhaustive=True)
    component_authority(authorities, body=False)
    with pytest.raises(CocoRefusal, match="body authority"):
        build_reviewed_coco(
            projection_attempts=projections, components=components,
            image_authorities=images, component_authorities=authorities,
            output_directory=tmp_path / "refused2",
        )
    component_authority(authorities)
    output = tmp_path / "coco"
    result = build_reviewed_coco(
        projection_attempts=projections, components=components,
        image_authorities=images, component_authorities=authorities,
        output_directory=output,
    )
    assert result["images"] == result["annotations"] == result["categories"] == 1
    document = json.loads((output / "instances.json").read_text())
    assert document["categories"] == [{"id": 1, "name": "resistor", "supercategory": "component"}]
    assert document["annotations"][0]["bbox"] == [10, 10, 10, 10]
    assert document["annotations"][0]["ecad_cad_expected_population"] == "expected_present"
    assert build_reviewed_coco(
        projection_attempts=projections, components=components,
        image_authorities=images, component_authorities=authorities,
        output_directory=output,
    )["no_op"] is True


def test_coco_refuses_unknown_category_and_public_without_rights(tmp_path: Path) -> None:
    projections, components = canonical_inputs(tmp_path)
    images = tmp_path / "images.parquet"
    authorities = tmp_path / "authorities.parquet"
    image_authority(images)
    component_authority(authorities, category="")
    with pytest.raises(CocoRefusal, match="unknown->U forbidden"):
        build_reviewed_coco(
            projection_attempts=projections, components=components,
            image_authorities=images, component_authorities=authorities,
            output_directory=tmp_path / "unknown",
        )
    component_authority(authorities)
    with pytest.raises(CocoRefusal, match="unconditionally blocked"):
        build_reviewed_coco(
            projection_attempts=projections, components=components,
            image_authorities=images, component_authorities=authorities,
            output_directory=tmp_path / "public", public_release=True,
        )


def test_coco_allows_reviewed_visible_dnp_but_refuses_empty_and_unsafe_name(tmp_path: Path) -> None:
    projections, components = canonical_inputs(tmp_path)
    component_rows = pq.read_table(components).to_pylist()
    component_rows[0]["cad_expected_population"] = "expected_absent_dnp"
    write_table(components, "components", component_rows)
    images = tmp_path / "images.parquet"
    authorities = tmp_path / "authorities.parquet"
    image_authority(images)
    component_authority(authorities)
    output = tmp_path / "dnp"
    build_reviewed_coco(
        projection_attempts=projections, components=components,
        image_authorities=images, component_authorities=authorities,
        output_directory=output,
    )
    annotation = json.loads((output / "instances.json").read_text())["annotations"][0]
    assert annotation["ecad_cad_expected_population"] == "expected_absent_dnp"

    component_authority(authorities)
    rows = pq.read_table(authorities).to_pylist()
    rows[0]["include_annotation"] = False
    parquet(authorities, rows)
    with pytest.raises(CocoRefusal, match="at least one reviewed positive"):
        build_reviewed_coco(
            projection_attempts=projections, components=components,
            image_authorities=images, component_authorities=authorities,
            output_directory=tmp_path / "empty",
        )
    image_authority(images)
    rows = pq.read_table(images).to_pylist()
    rows[0]["frozen_file_name"] = "../escape.jpg"
    parquet(images, rows)
    component_authority(authorities)
    with pytest.raises(CocoRefusal, match="safe relative POSIX"):
        build_reviewed_coco(
            projection_attempts=projections, components=components,
            image_authorities=images, component_authorities=authorities,
            output_directory=tmp_path / "unsafe",
        )
