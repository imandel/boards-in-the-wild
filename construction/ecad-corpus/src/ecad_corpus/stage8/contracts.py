"""Versioned Arrow contracts for the first canonical Stage 8 slice."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .additive_relations import (
    ADDITIVE_ACCEPTED_RELATIONS_SCHEMA as ADDITIVE_ACCEPTED_RELATIONS_SCHEMA,
)

SCHEMA_PREFIX = "ecad-corpus.stage8"


def _schema(name: str, fields: list[tuple[str, pa.DataType]], *, version: int = 1) -> pa.Schema:
    return pa.schema(
        [pa.field(field, kind) for field, kind in fields],
        metadata={
            b"ecad_corpus.table_name": name.encode(),
            b"ecad_corpus.table_schema_version": f"{SCHEMA_PREFIX}.{name}/v{version}".encode(),
        },
    )


SCHEMAS = {
    "work_items": _schema(
        "work_items",
        [
            ("relation_id", pa.string()),
            ("pair_id", pa.string()),
            ("normalized_object_id", pa.string()),
            ("normalized_sha256", pa.string()),
            ("normalized_board_path", pa.string()),
            ("normalized_size_bytes", pa.int64()),
            ("side", pa.string()),
            ("render_policy", pa.string()),
            ("render_metadata_path", pa.string()),
            ("render_metadata_sha256", pa.string()),
            ("render_metadata_size_bytes", pa.int64()),
            ("q75_homography_json", pa.string()),
            ("photo_file_location_id", pa.string()),
            ("photo_sha256", pa.string()),
            ("photo_width", pa.int64()),
            ("photo_height", pa.int64()),
            ("photo_coordinate_frame", pa.string()),
            ("photo_exif_orientation", pa.int64()),
            ("protected_role", pa.string()),
            ("stage7_instance_cluster_id", pa.string()),
            ("source_format", pa.string()),
            ("source_group", pa.string()),
            ("project_group_ids_json", pa.string()),
            ("source_record_ids_json", pa.string()),
            ("cad_file_location_ids_json", pa.string()),
            ("shard_id", pa.int64()),
        ],
        version=2,
    ),
    "planning_abstentions": _schema(
        "planning_abstentions",
        [
            ("relation_id", pa.string()),
            ("reason_code", pa.string()),
            ("sealed_holdout", pa.bool_()),
            ("protected_role", pa.string()),
        ],
        version=2,
    ),
    "family_groups": _schema(
        "family_groups",
        [
            ("relation_id", pa.string()),
            ("family_id", pa.string()),
            ("member_count", pa.int64()),
            ("identity_basis_json", pa.string()),
        ],
    ),
    "pad_attributes": _schema(
        "pad_attributes",
        [
            ("geometry_id", pa.string()),
            ("component_id", pa.string()),
            ("normalized_sha256", pa.string()),
            ("pad_attribute_version", pa.string()),
            ("pad_type", pa.string()),
            ("pad_shape", pa.string()),
            ("layers_json", pa.string()),
            ("copper_layers_json", pa.string()),
            ("has_copper", pa.bool_()),
            ("drill_mm", pa.float64()),
        ],
    ),
    "parse_attempts": _schema(
        "parse_attempts",
        [
            ("attempt_id", pa.string()),
            ("normalized_sha256", pa.string()),
            ("status", pa.string()),
            ("reason_code", pa.string()),
            ("input_sha256", pa.string()),
            ("component_count", pa.int64()),
            ("geometry_count", pa.int64()),
            ("error_type", pa.string()),
            ("error_message", pa.string()),
        ],
    ),
    "components": _schema(
        "components",
        [
            ("component_id", pa.string()),
            ("normalized_sha256", pa.string()),
            ("source_component_key", pa.string()),
            ("source_format", pa.string()),
            ("reference", pa.string()),
            ("value", pa.string()),
            ("footprint", pa.string()),
            ("side", pa.string()),
            ("x_mm", pa.float64()),
            ("y_mm", pa.float64()),
            ("rotation_deg", pa.float64()),
            ("cad_expected_population", pa.string()),
            ("population_evidence_type", pa.string()),
            ("population_evidence_value", pa.string()),
            ("category_name", pa.string()),
            ("category_status", pa.string()),
        ],
    ),
    "component_geometries": _schema(
        "component_geometries",
        [
            ("geometry_id", pa.string()),
            ("component_id", pa.string()),
            ("normalized_sha256", pa.string()),
            ("source_format", pa.string()),
            ("geometry_source", pa.string()),
            ("source_layer", pa.string()),
            ("source_primitive", pa.string()),
            ("source_primitive_index", pa.int64()),
            ("source_primitive_sha256", pa.string()),
            ("electrical_pad_number", pa.string()),
            ("geometry_implementation_version", pa.string()),
            ("coordinate_convention", pa.string()),
            ("polygon_mm_json", pa.string()),
            ("geometry_valid", pa.bool_()),
            ("geometry_reason", pa.string()),
            ("body_geometry_authority", pa.bool_()),
        ],
        version=3,
    ),
    "transforms": _schema(
        "transforms",
        [
            ("transform_id", pa.string()),
            ("relation_id", pa.string()),
            ("status", pa.string()),
            ("reason_code", pa.string()),
            ("normalized_sha256", pa.string()),
            ("render_metadata_sha256", pa.string()),
            ("photo_sha256", pa.string()),
            ("board_bbox_json", pa.string()),
            ("board_to_render_matrix_json", pa.string()),
            ("render_to_photo_matrix_json", pa.string()),
            ("board_to_photo_matrix_json", pa.string()),
            ("transform_details_json", pa.string()),
            ("error_type", pa.string()),
            ("error_message", pa.string()),
        ],
    ),
    "projection_attempts": _schema(
        "projection_attempts",
        [
            ("projection_id", pa.string()),
            ("relation_id", pa.string()),
            ("stage7_instance_cluster_id", pa.string()),
            ("component_id", pa.string()),
            ("geometry_id", pa.string()),
            ("geometry_source", pa.string()),
            ("electrical_pad_number", pa.string()),
            ("body_geometry_authority", pa.bool_()),
            ("side", pa.string()),
            ("photo_file_location_id", pa.string()),
            ("photo_sha256", pa.string()),
            ("photo_width", pa.int64()),
            ("photo_height", pa.int64()),
            ("status", pa.string()),
            ("reason_code", pa.string()),
            ("projected_polygon_json", pa.string()),
            ("projected_bbox_xywh_json", pa.string()),
            ("projected_area_px2", pa.float64()),
            ("projected_in_frame_fraction", pa.float64()),
            ("amodal", pa.bool_()),
            ("observed_occupancy", pa.string()),
            ("detector_truth", pa.bool_()),
            ("annotation_eligible", pa.bool_()),
            ("error_type", pa.string()),
            ("error_message", pa.string()),
        ],
        version=2,
    ),
    "occupancy_states": _schema(
        "occupancy_states",
        [
            ("occupancy_state_id", pa.string()),
            ("relation_id", pa.string()),
            ("component_id", pa.string()),
            ("cad_expected_population", pa.string()),
            ("visually_verified_occupancy", pa.string()),
            ("occupancy_authority", pa.string()),
        ],
    ),
    "annotation_eligibility": _schema(
        "annotation_eligibility",
        [
            ("eligibility_id", pa.string()),
            ("projection_id", pa.string()),
            ("eligible", pa.bool_()),
            ("decision", pa.string()),
            ("reason_code", pa.string()),
            ("requires_exhaustive_image_review", pa.bool_()),
            ("requires_visible_present_review", pa.bool_()),
            ("requires_projection_review", pa.bool_()),
            ("requires_body_geometry", pa.bool_()),
        ],
    ),
    "review_rows": _schema(
        "review_rows",
        [
            ("review_id", pa.string()),
            ("relation_id", pa.string()),
            ("component_id", pa.string()),
            ("projection_ids_json", pa.string()),
            ("task", pa.string()),
            ("current_occupancy", pa.string()),
            ("candidate_semantics", pa.string()),
        ],
    ),
    "failures": _schema(
        "failures",
        [
            ("failure_id", pa.string()),
            ("subject_id", pa.string()),
            ("stage", pa.string()),
            ("reason_code", pa.string()),
            ("error_type", pa.string()),
            ("error_message", pa.string()),
        ],
    ),
}


def write_table(path: Path, table_name: str, rows: list[dict[str, Any]]) -> None:
    """Write one deterministic, metadata-versioned canonical table."""
    schema = SCHEMAS[table_name]
    rows = sorted(rows, key=lambda row: tuple(str(row.get(name) or "") for name in schema.names))
    table = pa.Table.from_pylist(rows, schema=schema)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        pq.write_table(
            table,
            temporary,
            compression="zstd",
            compression_level=3,
            use_dictionary=False,
            write_statistics=False,
            row_group_size=65_536,
            version="2.6",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
