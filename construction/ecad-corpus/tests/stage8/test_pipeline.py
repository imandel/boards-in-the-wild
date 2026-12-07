from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import ecad_corpus.stage8.additive_relations as additive_contract
import ecad_corpus.stage8.pipeline as stage8_pipeline
from ecad_corpus.schema.ids import file_location_id
from ecad_corpus.stage8.additive_relations import (
    ADDITIVE_PRODUCER_ID,
    canonical_family_groups,
    expected_instance_cluster_id,
    expected_normalized_object_id,
    expected_pair_id,
    expected_relation_id,
    relation_identity_sha256,
)
from ecad_corpus.stage8.contracts import ADDITIVE_ACCEPTED_RELATIONS_SCHEMA
from ecad_corpus.stage8.geometry import (
    GEOMETRY_COORDINATE_CONVENTION,
    GEOMETRY_IMPLEMENTATION_VERSION,
)
from ecad_corpus.stage8.marker_transform import (
    KICAD_APPIMAGE_ARTIFACT_CONTRACT,
    KICAD_APPIMAGE_INVOCATION_CONTRACT,
    KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
    MARKER_FALLBACK_CONTRACT,
    PINNED_KICAD_APPIMAGE_SHA256,
    PINNED_KICAD_CLI_VERSION,
    MarkerRuntime,
)
from ecad_corpus.stage8.pipeline import (
    ACCESS_AUTHORITY,
    ADDITIVE_ACCEPTED_POLICY,
    MATCHER_PHOTO_FRAME,
    _read_exact,
    build_stage8_plan,
    family_groups,
    merge_stage8_shards,
    run_stage8_shard,
    sha256_file,
)

BOARD = """(kicad_pcb (version 20240108)
 (gr_rect (start 10 20) (end 110 70) (layer "Edge.Cuts"))
 (footprint "Pkg:IC" (layer "F.Cu") (at 30 35)
  (property "Reference" "U1") (property "Value" "chip")
  (fp_line (start -1 -1) (end 1 -1) (layer "Edge.Cuts"))
  (fp_rect (start -3 -2) (end 3 2) (layer "F.Fab"))
  (fp_rect (start -4 -3) (end 4 3) (layer "F.CrtYd"))
  (pad "1" smd rect (at -2 0) (size 1 1) (layers "F.Cu"))))"""


def write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    pq.write_table(pa.Table.from_pylist(rows), path)


def render_meta(path: Path, *, side: str = "F") -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "unified-registration-render-metadata/v1",
                "render_policy": "mask_silk_edge_boardfit_v1",
                "side": side,
                "svg_viewbox": "0 0 100 50",
                "svg_width": "100mm",
                "svg_height": "50mm",
                "source_raster_size": [100, 50],
                "content_crop_xywh": [0, 0, 100, 50],
                "resize_scale": 1.0,
                "resized_size": [100, 50],
                "pad_xy": [0, 0],
                "canvas_size": 100,
                "flip_x": side == "B",
            }
        )
    )


def relation(
    index: int, sha: str, *, policy: str = "mask_silk_edge_boardfit_v1"
) -> dict[str, object]:
    return {
        "relation_id": f"rel{index}",
        "pair_id": f"pair{index}",
        "normalized_object_id": f"obj{index}",
        "normalized_sha256": sha,
        "side": "F",
        "render_policy": policy,
        "q75_homography_json": "[[1,0,20],[0,1,30],[0,0,1]]",
        "photo_file_location_id": f"photo{index}",
        "stage7_instance_cluster_id": f"cluster{index}",
        "source_format": "Eagle",
        "source_group": "source",
        "project_group_ids": [f"project{index}"],
        "source_record_ids": [f"source{index}"],
        "cad_file_location_ids": [f"cad{index}"],
        "raw_content_sha256s": [hashlib.sha256(f"cad-{index}".encode()).hexdigest()],
        "render_meta_sha256": "22" * 32,
        "accepted_set_policy_id": "paper-accepted-mappings/v2",
        "accepted_mapping": True,
    }


def explicit(
    row: dict[str, object], board: Path, meta: Path, *, sealed: bool = False
) -> dict[str, object]:
    return {
        "relation_id": row["relation_id"],
        "normalized_board_path": str(board),
        "normalized_size_bytes": board.stat().st_size if board.exists() else 1,
        "normalized_sha256": row["normalized_sha256"],
        "render_metadata_path": str(meta),
        "render_metadata_size_bytes": meta.stat().st_size if meta.exists() else 1,
        "render_metadata_sha256": (
            sha256_file(meta) if meta.exists() else str(row["render_meta_sha256"])
        ),
        "photo_sha256": hashlib.sha256(f"photo-{row['relation_id']}".encode()).hexdigest(),
        "photo_width": 200,
        "photo_height": 150,
        "access_authority": ACCESS_AUTHORITY,
        "storage_scope": "project_artifact",
        "sealed_holdout": sealed,
        "render_policy": row["render_policy"],
        "photo_coordinate_frame": MATCHER_PHOTO_FRAME,
        "photo_exif_orientation": 1,
    }


def additive_relation(index: int, board: Path, meta: Path) -> dict[str, object]:
    row = {
        **relation(index, sha256_file(board)),
        "normalized_path_runtime": str(board),
        "source_side": "F",
        "photo_sha256": hashlib.sha256(f"photo-rel{index}".encode()).hexdigest(),
        "photo_path": f"/manifested/adafruit/photo-{index}.jpg",
        "source_snapshot_id": "snapshot",
        "logical_root_id": "legacy_hw",
        "relative_path": f"adafruit/photo-{index}.jpg",
        "path_bytes_b64": None,
        "catalog_size_bytes": 10,
        "catalog_mtime_ns": 20,
        "render_meta_path": str(meta),
        "status": "accepted",
        "authority": False,
        "family_id": "pending",
        "source_group": "adafruit",
        "accepted_set_policy_id": ADDITIVE_ACCEPTED_POLICY,
    }
    row["render_meta_sha256"] = sha256_file(meta)
    row["photo_file_location_id"] = file_location_id(
        row["source_snapshot_id"], row["logical_root_id"], row["relative_path"].encode()
    )
    row["normalized_object_id"] = expected_normalized_object_id(row)
    row["pair_id"] = expected_pair_id(row)
    row["stage7_instance_cluster_id"] = expected_instance_cluster_id(row)
    row["relation_id"] = expected_relation_id(row)
    row["family_id"] = canonical_family_groups([row])[0]["family_id"]
    return row


def additive_artifact(root: Path, rows: list[dict[str, object]]) -> tuple[Path, Path]:
    root.mkdir()
    table = root / "accepted_relations.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=ADDITIVE_ACCEPTED_RELATIONS_SCHEMA), table)
    table_sha = sha256_file(table)
    receipt = root / "success.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": f"{ADDITIVE_ACCEPTED_POLICY}-success",
                "status": "complete",
                "producer_id": ADDITIVE_PRODUCER_ID,
                "accepted_set_policy_id": ADDITIVE_ACCEPTED_POLICY,
                "authority": False,
                "relations": len(rows),
                "identity_sha256": relation_identity_sha256(rows),
                "outputs": {table.name: table_sha},
            }
        )
    )
    return table, receipt


def test_plan_shard_merge_failure_retention_idempotence_and_sentinel_no_access(
    tmp_path: Path,
) -> None:
    good = tmp_path / "good.kicad_pcb"
    bad = tmp_path / "bad.kicad_pcb"
    meta = tmp_path / "render.json"
    good.write_text(BOARD)
    bad.write_text(BOARD[:-1])
    render_meta(meta)
    missing = tmp_path / "sealed-sentinel-must-not-open"
    rows = [
        relation(0, sha256_file(good)),
        relation(1, sha256_file(bad)),
        relation(2, "22" * 32, policy="mask_silk_region_boardfit_v1"),
        relation(3, "33" * 32),
    ]
    for row in rows:
        row["render_meta_sha256"] = sha256_file(meta)
    accepted = tmp_path / "accepted.parquet"
    write_parquet(accepted, rows)
    accepted_sha = sha256_file(accepted)
    receipt = tmp_path / "success.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "stage7-accepted-mappings/v2-success",
                "accepted_set_policy_id": "paper-accepted-mappings/v2",
                "accepted_mappings": 4,
                "outputs": {"accepted_mappings.parquet": accepted_sha},
            }
        )
    )
    inputs = tmp_path / "inputs.parquet"
    write_parquet(
        inputs,
        [
            explicit(rows[0], good, meta),
            explicit(rows[1], bad, meta),
            explicit(rows[2], missing, missing),
            explicit(rows[3], missing, missing, sealed=True),
        ],
    )
    plan = tmp_path / "plan"
    result = build_stage8_plan(
        accepted_mappings=accepted,
        accepted_receipt=receipt,
        explicit_inputs=inputs,
        accepted_mappings_sha256=accepted_sha,
        accepted_receipt_sha256=sha256_file(receipt),
        explicit_inputs_sha256=sha256_file(inputs),
        output_directory=plan,
        shard_count=1,
    )
    assert result["work_items"] == 2
    assert result["accepted_set_policy_id"] == "paper-accepted-mappings/v2"
    assert result["geometry_implementation_version"] == GEOMETRY_IMPLEMENTATION_VERSION
    assert result["geometry_coordinate_convention"] == GEOMETRY_COORDINATE_CONVENTION
    abstentions = pq.read_table(plan / "planning_abstentions.parquet").to_pylist()
    assert {row["reason_code"] for row in abstentions} == {
        "region_boardfit_abstain",
        "sealed_holdout_no_access",
    }
    assert not missing.exists()  # neither planning nor workers materialized/opened the sentinel
    rerun = build_stage8_plan(
        accepted_mappings=accepted,
        accepted_receipt=receipt,
        explicit_inputs=inputs,
        accepted_mappings_sha256=accepted_sha,
        accepted_receipt_sha256=sha256_file(receipt),
        explicit_inputs_sha256=sha256_file(inputs),
        output_directory=plan,
        shard_count=1,
    )
    assert rerun["no_op"] is True

    shard = tmp_path / "shard0"
    shard_result = run_stage8_shard(
        plan_directory=plan,
        shard_id=0,
        output_directory=shard,
        allowed_project_roots=(tmp_path,),
    )
    assert shard_result["work_items"] == 2
    assert shard_result["geometry_implementation_version"] == GEOMETRY_IMPLEMENTATION_VERSION
    assert shard_result["geometry_coordinate_convention"] == GEOMETRY_COORDINATE_CONVENTION
    failures = pq.read_table(shard / "failures.parquet").to_pylist()
    assert any(row["reason_code"] == "malformed_unbalanced_kicad" for row in failures)
    projections = pq.read_table(shard / "projection_attempts.parquet").to_pylist()
    transforms = pq.read_table(shard / "transforms.parquet").to_pylist()
    succeeded = [row for row in transforms if row["status"] == "succeeded"]
    # This board's outline is a board-level rectangle plus a footprint-hosted segment, so
    # the extent is now exact rather than a graphics-only fallback, and it says so.
    assert [row["reason_code"] for row in succeeded] == [
        "validated_edge_extrema_boardfit_transform"
    ]
    assert [
        json.loads(row["transform_details_json"])["board_extent_source"] for row in succeeded
    ] == ["all_supported_edge_extrema_with_placed_footprint_outline"]
    assert projections and all(row["amodal"] and not row["detector_truth"] for row in projections)
    assert all(row["observed_occupancy"] == "unknown" for row in projections)
    assert all(not row["annotation_eligible"] for row in projections)
    sources = {row["geometry_source"] for row in projections}
    assert {"fab", "courtyard", "pad"}.issubset(sources)
    assert not missing.exists()

    outdated_shard_success = (shard / "success.json").read_bytes()
    outdated_shard = json.loads(outdated_shard_success)
    outdated_shard["schema_version"] = "stage8-canonical-component-shard/v2-success"
    (shard / "success.json").write_text(json.dumps(outdated_shard))
    with pytest.raises(ValueError, match="stage8_shard_schema_mismatch"):
        merge_stage8_shards(
            plan_directory=plan, shard_directories=(shard,), output_directory=tmp_path / "old-merge"
        )
    (shard / "success.json").write_bytes(outdated_shard_success)

    merged = tmp_path / "merged"
    merge_result = merge_stage8_shards(
        plan_directory=plan, shard_directories=(shard,), output_directory=merged
    )
    assert merge_result["ordinary_detector_annotations"] == 0
    assert merge_result["failures"] >= 1
    assert merge_result["geometry_implementation_version"] == GEOMETRY_IMPLEMENTATION_VERSION
    assert merge_result["geometry_coordinate_convention"] == GEOMETRY_COORDINATE_CONVENTION
    assert json.loads((plan / "request.json").read_text())["geometry_implementation_version"] == (
        GEOMETRY_IMPLEMENTATION_VERSION
    )
    assert json.loads((plan / "request.json").read_text())["geometry_coordinate_convention"] == (
        GEOMETRY_COORDINATE_CONVENTION
    )
    assert json.loads((shard / "request.json").read_text())["geometry_implementation_version"] == (
        GEOMETRY_IMPLEMENTATION_VERSION
    )
    assert json.loads((shard / "request.json").read_text())["geometry_coordinate_convention"] == (
        GEOMETRY_COORDINATE_CONVENTION
    )
    assert json.loads((merged / "request.json").read_text())["geometry_implementation_version"] == (
        GEOMETRY_IMPLEMENTATION_VERSION
    )
    assert json.loads((merged / "request.json").read_text())["geometry_coordinate_convention"] == (
        GEOMETRY_COORDINATE_CONVENTION
    )
    assert (
        merge_stage8_shards(
            plan_directory=plan, shard_directories=(shard,), output_directory=merged
        )["no_op"]
        is True
    )
    family_path = plan / "family_groups.parquet"
    original_family = family_path.read_bytes()
    family_path.write_bytes(original_family + b"tampered")
    with pytest.raises(ValueError, match="family_groups_checksum_mismatch"):
        merge_stage8_shards(
            plan_directory=plan,
            shard_directories=(shard,),
            output_directory=tmp_path / "tampered-merge",
        )
    family_path.write_bytes(original_family)
    assert not missing.exists()


def test_shard_fails_closed_when_requested_side_has_no_components(tmp_path: Path) -> None:
    board = tmp_path / "front-only.kicad_pcb"
    metadata = tmp_path / "back-render.json"
    board.write_text(BOARD)
    render_meta(metadata, side="B")
    row = relation(0, sha256_file(board))
    row["side"] = "B"
    row["render_meta_sha256"] = sha256_file(metadata)
    accepted = tmp_path / "accepted.parquet"
    write_parquet(accepted, [row])
    accepted_sha = sha256_file(accepted)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "stage7-accepted-mappings/v2-success",
                "accepted_set_policy_id": "paper-accepted-mappings/v2",
                "accepted_mappings": 1,
                "outputs": {"accepted_mappings.parquet": accepted_sha},
            }
        )
    )
    inputs = tmp_path / "inputs.parquet"
    write_parquet(inputs, [explicit(row, board, metadata)])
    plan = tmp_path / "plan"
    build_stage8_plan(
        accepted_mappings=accepted,
        accepted_receipt=receipt,
        explicit_inputs=inputs,
        accepted_mappings_sha256=accepted_sha,
        accepted_receipt_sha256=sha256_file(receipt),
        explicit_inputs_sha256=sha256_file(inputs),
        output_directory=plan,
        shard_count=1,
    )
    shard = tmp_path / "shard"
    run_stage8_shard(
        plan_directory=plan,
        shard_id=0,
        output_directory=shard,
        allowed_project_roots=(tmp_path,),
    )
    transforms = pq.read_table(shard / "transforms.parquet").to_pylist()
    assert [(row["status"], row["reason_code"]) for row in transforms] == [
        ("failure", "no_components_on_requested_side")
    ]
    assert pq.read_table(shard / "projection_attempts.parquet").num_rows == 0


def test_family_grouping_is_transitive_and_order_independent() -> None:
    rows = [
        {
            "relation_id": "a",
            "normalized_sha256": "01" * 32,
            "raw_content_sha256s": ["11" * 32],
            "cad_file_location_ids": ["cad-a"],
            "photo_file_location_id": "p1",
            "project_group_ids": [],
            "source_record_ids": [],
        },
        {
            "relation_id": "b",
            "normalized_sha256": "02" * 32,
            "raw_content_sha256s": ["22" * 32],
            "cad_file_location_ids": ["cad-b"],
            "photo_file_location_id": "p1",
            "project_group_ids": ["project"],
            "source_record_ids": [],
        },
        {
            "relation_id": "c",
            "normalized_sha256": "03" * 32,
            "raw_content_sha256s": ["33" * 32],
            "cad_file_location_ids": ["cad-c"],
            "photo_file_location_id": "p3",
            "project_group_ids": ["project"],
            "source_record_ids": ["source"],
        },
        {
            "relation_id": "d",
            "normalized_sha256": "04" * 32,
            "raw_content_sha256s": ["44" * 32],
            "cad_file_location_ids": ["cad-d"],
            "photo_file_location_id": "p4",
            "project_group_ids": [],
            "source_record_ids": ["source"],
        },
    ]
    first = family_groups(rows)
    second = family_groups(list(reversed(rows)))
    assert first == second
    assert len({row["family_id"] for row in first}) == 1
    assert {row["member_count"] for row in first} == {4}
    basis = json.loads(first[0]["identity_basis_json"])
    assert sum(token.startswith("normalized_sha256:") for token in basis) == 4
    assert sum(token.startswith("raw_cad_sha256:") for token in basis) == 4
    assert sum(token.startswith("cad_location:") for token in basis) == 4
    renamed = family_groups(
        [{**row, "relation_id": f"renamed-{row['relation_id']}"} for row in rows]
    )
    assert {row["family_id"] for row in renamed} == {row["family_id"] for row in first}


def test_plan_refuses_prohibited_supervision_and_unchecksummed_inputs(tmp_path: Path) -> None:
    accepted = tmp_path / "accepted.parquet"
    row = relation(0, "11" * 32)
    write_parquet(accepted, [row])
    digest = sha256_file(accepted)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "stage7-accepted-mappings/v2-success",
                "accepted_set_policy_id": "paper-accepted-mappings/v2",
                "accepted_mappings": 1,
                "outputs": {"accepted_mappings.parquet": digest},
            }
        )
    )
    inputs = tmp_path / "inputs.parquet"
    write_parquet(
        inputs,
        [
            {
                "relation_id": "rel0",
                "normalized_board_path": "/not-opened",
                "normalized_size_bytes": 1,
                "normalized_sha256": "11" * 32,
                "render_metadata_path": "/not-opened",
                "render_metadata_size_bytes": 1,
                "render_metadata_sha256": "22" * 32,
                "photo_sha256": "33" * 32,
                "photo_width": 1,
                "photo_height": 1,
                "access_authority": ACCESS_AUTHORITY,
                "storage_scope": "project_artifact",
                "sealed_holdout": False,
                "render_policy": "mask_silk_edge_boardfit_v1",
                "photo_coordinate_frame": MATCHER_PHOTO_FRAME,
                "photo_exif_orientation": 1,
                "detector_prediction_as_truth": True,
            }
        ],
    )
    with pytest.raises(ValueError, match="prohibited_supervision_field"):
        build_stage8_plan(
            accepted_mappings=accepted,
            accepted_receipt=receipt,
            explicit_inputs=inputs,
            accepted_mappings_sha256=digest,
            accepted_receipt_sha256=sha256_file(receipt),
            explicit_inputs_sha256=sha256_file(inputs),
            output_directory=tmp_path / "out",
            shard_count=1,
        )
    with pytest.raises(ValueError, match="explicit_inputs_checksum_mismatch"):
        build_stage8_plan(
            accepted_mappings=accepted,
            accepted_receipt=receipt,
            explicit_inputs=inputs,
            accepted_mappings_sha256=digest,
            accepted_receipt_sha256=sha256_file(receipt),
            explicit_inputs_sha256="00" * 32,
            output_directory=tmp_path / "out2",
            shard_count=1,
        )


def test_receipt_checksum_final50_path_and_parent_symlink_are_refused(tmp_path: Path) -> None:
    accepted = tmp_path / "accepted.parquet"
    row = relation(0, "11" * 32)
    write_parquet(accepted, [row])
    digest = sha256_file(accepted)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "stage7-accepted-mappings/v2-success",
                "accepted_set_policy_id": "paper-accepted-mappings/v2",
                "accepted_mappings": 1,
                "outputs": {"accepted_mappings.parquet": digest},
            }
        )
    )
    inputs = tmp_path / "inputs.parquet"
    write_parquet(
        inputs,
        [
            {
                "relation_id": "rel0",
                "normalized_board_path": "/project/final-50/never-open.kicad_pcb",
                "normalized_size_bytes": 1,
                "normalized_sha256": "11" * 32,
                "render_metadata_path": "/project/render.json",
                "render_metadata_size_bytes": 1,
                "render_metadata_sha256": "22" * 32,
                "photo_sha256": "33" * 32,
                "photo_width": 1,
                "photo_height": 1,
                "access_authority": ACCESS_AUTHORITY,
                "storage_scope": "project_artifact",
                "sealed_holdout": True,
                "render_policy": "mask_silk_edge_boardfit_v1",
                "photo_coordinate_frame": MATCHER_PHOTO_FRAME,
                "photo_exif_orientation": 1,
            }
        ],
    )
    with pytest.raises(ValueError, match="accepted_receipt_checksum_mismatch"):
        build_stage8_plan(
            accepted_mappings=accepted,
            accepted_receipt=receipt,
            explicit_inputs=inputs,
            accepted_mappings_sha256=digest,
            accepted_receipt_sha256="00" * 32,
            explicit_inputs_sha256=sha256_file(inputs),
            output_directory=tmp_path / "bad-receipt",
            shard_count=1,
        )
    with pytest.raises(ValueError, match="prohibited_final50_sentinel"):
        build_stage8_plan(
            accepted_mappings=accepted,
            accepted_receipt=receipt,
            explicit_inputs=inputs,
            accepted_mappings_sha256=digest,
            accepted_receipt_sha256=sha256_file(receipt),
            explicit_inputs_sha256=sha256_file(inputs),
            output_directory=tmp_path / "sealed-path",
            shard_count=1,
        )

    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    payload = outside / "board.kicad_pcb"
    payload.write_bytes(b"board")
    (root / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside_allowed_project_roots"):
        _read_exact(
            root / "escape" / payload.name,
            size=payload.stat().st_size,
            expected_sha=sha256_file(payload),
            roots=(root,),
        )


def test_marker_transform_fallback_is_explicit_and_receipt_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = tmp_path / "board.kicad_pcb"
    board.write_text(BOARD)
    metadata = tmp_path / "render.json"
    render_meta(metadata)
    metadata_value = json.loads(metadata.read_text())
    metadata_value["svg_viewbox"] = "0 0 99 50"
    metadata_value["svg_width"] = "99mm"
    metadata.write_text(json.dumps(metadata_value))
    row = relation(0, sha256_file(board))
    row["render_meta_sha256"] = sha256_file(metadata)
    accepted = tmp_path / "accepted.parquet"
    write_parquet(accepted, [row])
    accepted_sha = sha256_file(accepted)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "stage7-accepted-mappings/v2-success",
                "accepted_set_policy_id": "paper-accepted-mappings/v2",
                "accepted_mappings": 1,
                "outputs": {"accepted_mappings.parquet": accepted_sha},
            }
        )
    )
    inputs = tmp_path / "inputs.parquet"
    write_parquet(inputs, [explicit(row, board, metadata)])
    plan = tmp_path / "plan"
    build_stage8_plan(
        accepted_mappings=accepted,
        accepted_receipt=receipt,
        explicit_inputs=inputs,
        accepted_mappings_sha256=accepted_sha,
        accepted_receipt_sha256=sha256_file(receipt),
        explicit_inputs_sha256=sha256_file(inputs),
        output_directory=plan,
        shard_count=1,
    )
    render = tmp_path / "render.png"
    render.write_bytes(b"receipt pixels")
    fallback_manifest = tmp_path / "fallback.json"
    fallback_manifest.write_text(
        json.dumps(
            {
                "schema_version": stage8_pipeline.MARKER_FALLBACK_MANIFEST_VERSION,
                "fallback_policy": stage8_pipeline.MARKER_FALLBACK_POLICY,
                "renderer": {
                    "artifact_contract": KICAD_APPIMAGE_ARTIFACT_CONTRACT,
                    "invocation_contract": KICAD_APPIMAGE_INVOCATION_CONTRACT,
                    "invocation_environment": KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
                    "appimage_sha256": PINNED_KICAD_APPIMAGE_SHA256,
                    "kicad_cli_version": PINNED_KICAD_CLI_VERSION,
                },
                "relations": [
                    {
                        "relation_id": "rel0",
                        "normalized_sha256": sha256_file(board),
                        "render_metadata_sha256": sha256_file(metadata),
                        "side": "F",
                        "render_png_path": str(render),
                        "render_png_size_bytes": render.stat().st_size,
                        "render_png_sha256": sha256_file(render),
                    }
                ],
            }
        )
    )
    runtime = MarkerRuntime(
        appimage_bytes=b"validated appimage",
        appimage_sha256=PINNED_KICAD_APPIMAGE_SHA256,
        kicad_version=PINNED_KICAD_CLI_VERSION,
        artifact_contract=KICAD_APPIMAGE_ARTIFACT_CONTRACT,
        invocation_contract=KICAD_APPIMAGE_INVOCATION_CONTRACT,
        invocation_environment=KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
        library_versions={"test": "1"},
    )
    monkeypatch.setattr(stage8_pipeline, "prepare_marker_runtime", lambda *args, **kwargs: runtime)

    called: dict[str, object] = {}

    def fake_derive(**kwargs):
        called.update(kwargs)
        return (
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            {
                "fallback_contract": MARKER_FALLBACK_CONTRACT,
                "b_side_flip_count": 0,
                "renderer_provenance": {
                    "artifact_contract": KICAD_APPIMAGE_ARTIFACT_CONTRACT,
                    "invocation_contract": KICAD_APPIMAGE_INVOCATION_CONTRACT,
                    "invocation_environment": KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
                    "appimage_sha256": PINNED_KICAD_APPIMAGE_SHA256,
                    "kicad_cli_version": PINNED_KICAD_CLI_VERSION,
                    "render_library_versions": {"test": "1"},
                },
            },
        )

    monkeypatch.setattr(stage8_pipeline, "derive_marker_board_to_render_transform", fake_derive)
    output = tmp_path / "fallback-shard"
    result = run_stage8_shard(
        plan_directory=plan,
        shard_id=0,
        output_directory=output,
        allowed_project_roots=(tmp_path,),
        marker_fallback_manifest=fallback_manifest,
        marker_fallback_manifest_sha256=sha256_file(fallback_manifest),
        marker_fallback_kicad_appimage=tmp_path / "first" / "kicad.AppImage",
    )
    assert called["receipt_render_png"] == render.read_bytes()
    assert result["marker_transform_fallback"]["validated_transforms"] == 1
    transforms = pq.read_table(output / "transforms.parquet").to_pylist()
    assert [(item["status"], item["reason_code"]) for item in transforms] == [
        ("succeeded", "validated_marker_derived_boardfit_transform")
    ]
    details = json.loads(transforms[0]["transform_details_json"])
    assert "regenerated_unmarked_svg_sha256" not in details
    assert "marked_svg_sha256" not in details
    assert "kicad_cli_path_runtime" not in details

    second_output = tmp_path / "fallback-shard-second-fresh"
    second_result = run_stage8_shard(
        plan_directory=plan,
        shard_id=0,
        output_directory=second_output,
        allowed_project_roots=(tmp_path,),
        marker_fallback_manifest=fallback_manifest,
        marker_fallback_manifest_sha256=sha256_file(fallback_manifest),
        marker_fallback_kicad_appimage=tmp_path / "another-machine" / "kicad.AppImage",
    )
    assert second_result["outputs"] == result["outputs"]
    assert (second_output / "request.json").read_bytes() == (output / "request.json").read_bytes()
    assert pq.read_table(second_output / "transforms.parquet").to_pylist() == transforms
    replay = run_stage8_shard(
        plan_directory=plan,
        shard_id=0,
        output_directory=output,
        allowed_project_roots=(tmp_path,),
        marker_fallback_manifest=fallback_manifest,
        marker_fallback_manifest_sha256=sha256_file(fallback_manifest),
        marker_fallback_kicad_appimage=tmp_path / "first" / "kicad.AppImage",
    )
    assert replay["no_op"] is True

    default_output = tmp_path / "default-shard"
    run_stage8_shard(
        plan_directory=plan,
        shard_id=0,
        output_directory=default_output,
        allowed_project_roots=(tmp_path,),
    )
    default_request = json.loads((default_output / "request.json").read_text())
    assert "marker_transform_fallback" not in default_request
    default_transform = pq.read_table(default_output / "transforms.parquet").to_pylist()
    assert default_transform[0]["reason_code"] == "render_frame_edge_extrema_mismatch"

    with pytest.raises(ValueError, match="arguments_must_be_supplied_together"):
        run_stage8_shard(
            plan_directory=plan,
            shard_id=0,
            output_directory=tmp_path / "incomplete-config",
            allowed_project_roots=(tmp_path,),
            marker_fallback_manifest=fallback_manifest,
        )


def _plan_additive(
    tmp_path: Path,
    table: Path,
    receipt: Path,
    row: dict[str, object],
    *,
    table_sha256: str | None = None,
) -> dict[str, object]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    inputs = tmp_path / "additive-inputs.parquet"
    explicit_row = explicit(
        row, Path(row["normalized_path_runtime"]), Path(row["render_meta_path"])
    )
    explicit_row["photo_sha256"] = row["photo_sha256"]
    write_parquet(inputs, [explicit_row])
    return build_stage8_plan(
        accepted_policy=ADDITIVE_ACCEPTED_POLICY,
        accepted_mappings=table,
        accepted_receipt=receipt,
        explicit_inputs=inputs,
        accepted_mappings_sha256=table_sha256 or sha256_file(table),
        accepted_receipt_sha256=sha256_file(receipt),
        explicit_inputs_sha256=sha256_file(inputs),
        output_directory=tmp_path / "additive-plan",
        shard_count=1,
    )


def test_additive_accepted_policy_plans_candidates_and_preserves_relation_ids(
    tmp_path: Path,
) -> None:
    board, metadata = tmp_path / "board.kicad_pcb", tmp_path / "render.json"
    board.write_text(BOARD)
    render_meta(metadata)
    row = additive_relation(0, board, metadata)
    table, receipt = additive_artifact(tmp_path / "accepted-artifact", [row])
    result = _plan_additive(tmp_path, table, receipt, row)
    assert result["accepted_set_policy_id"] == ADDITIVE_ACCEPTED_POLICY
    work = pq.read_table(tmp_path / "additive-plan" / "work_items.parquet").to_pylist()
    assert [(item["relation_id"], item["pair_id"]) for item in work] == [
        (row["relation_id"], row["pair_id"])
    ]
    assert work[0]["photo_sha256"] == row["photo_sha256"]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"authority": True}, "status_or_authority"),
        ({"status": "candidate"}, "status_or_authority"),
        ({"source_side": "B"}, "family_source_side"),
        ({"family_id": "family-arbitrary"}, "family_derivation"),
        ({"normalized_object_id": ""}, "portable opaque identifier"),
        ({"stage7_instance_cluster_id": ""}, "portable opaque identifier"),
        ({"relative_path": "adafruit/development-test/photo.jpg"}, "protected_marker"),
    ],
)
def test_additive_relation_authority_side_status_and_protected_drift_fail_closed(
    tmp_path: Path,
    mutation: dict[str, object],
    message: str,
) -> None:
    board, metadata = tmp_path / "board.kicad_pcb", tmp_path / "render.json"
    board.write_text(BOARD)
    render_meta(metadata)
    row = {**additive_relation(0, board, metadata), **mutation}
    table, receipt = additive_artifact(tmp_path / "accepted-artifact", [row])
    with pytest.raises(ValueError, match=message):
        _plan_additive(tmp_path, table, receipt, row)


def test_additive_schema_checksum_duplicate_receipt_and_output_closure_fail_closed(
    tmp_path: Path,
) -> None:
    board, metadata = tmp_path / "board.kicad_pcb", tmp_path / "render.json"
    board.write_text(BOARD)
    render_meta(metadata)
    row = additive_relation(0, board, metadata)

    table, receipt = additive_artifact(tmp_path / "checksum-artifact", [row])
    with pytest.raises(ValueError, match="table_checksum_mismatch"):
        _plan_additive(tmp_path, table, receipt, row, table_sha256="00" * 32)

    receipt_value = json.loads(receipt.read_text())
    receipt_value["authority"] = True
    receipt.write_text(json.dumps(receipt_value))
    with pytest.raises(ValueError, match="policy_authority_or_output"):
        _plan_additive(tmp_path / "receipt-case", table, receipt, row)

    duplicate = {**row, "pair_id": "pair-duplicate", "photo_file_location_id": "photo-duplicate"}
    duplicate_table, duplicate_receipt = additive_artifact(
        tmp_path / "duplicate-artifact", [row, duplicate]
    )
    with pytest.raises(ValueError, match="relation_id_not_unique"):
        _plan_additive(tmp_path / "duplicate-case", duplicate_table, duplicate_receipt, row)

    schema_root = tmp_path / "schema-artifact"
    schema_root.mkdir()
    schema_table = schema_root / "accepted_relations.parquet"
    pq.write_table(pa.Table.from_pylist([{**row, "unexpected": "field"}]), schema_table)
    schema_sha = sha256_file(schema_table)
    schema_receipt = schema_root / "success.json"
    schema_receipt.write_text(
        json.dumps(
            {
                "schema_version": f"{ADDITIVE_ACCEPTED_POLICY}-success",
                "status": "complete",
                "producer_id": ADDITIVE_PRODUCER_ID,
                "accepted_set_policy_id": ADDITIVE_ACCEPTED_POLICY,
                "authority": False,
                "relations": 1,
                "identity_sha256": relation_identity_sha256([row]),
                "outputs": {schema_table.name: schema_sha},
            }
        )
    )
    with pytest.raises(ValueError, match="table_schema_mismatch"):
        _plan_additive(tmp_path / "schema-case", schema_table, schema_receipt, row)

    closure_table, closure_receipt = additive_artifact(tmp_path / "closure-artifact", [row])
    (closure_table.parent / "component_truth.parquet").write_text("drift")
    with pytest.raises(ValueError, match="output_closure_mismatch"):
        _plan_additive(tmp_path / "closure-case", closure_table, closure_receipt, row)


def test_additive_relation_artifact_symlink_is_refused(tmp_path: Path) -> None:
    board, metadata = tmp_path / "board.kicad_pcb", tmp_path / "render.json"
    board.write_text(BOARD)
    render_meta(metadata)
    row = additive_relation(0, board, metadata)
    table, receipt = additive_artifact(tmp_path / "accepted-artifact", [row])
    outside = tmp_path / "outside.parquet"
    table.replace(outside)
    table.symlink_to(outside)
    with pytest.raises(ValueError, match="not_regular_file"):
        _plan_additive(tmp_path, table, receipt, row)


def test_additive_relation_artifact_hardlink_output_map_and_path_swap_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    board, metadata = tmp_path / "board.kicad_pcb", tmp_path / "render.json"
    board.write_text(BOARD)
    render_meta(metadata)
    row = additive_relation(0, board, metadata)

    hard_table, hard_receipt = additive_artifact(tmp_path / "hardlink-artifact", [row])
    outside = tmp_path / "outside-hardlink.parquet"
    hard_table.replace(outside)
    hard_table.hardlink_to(outside)
    with pytest.raises(ValueError, match="hardlink_refused"):
        _plan_additive(tmp_path / "hardlink-case", hard_table, hard_receipt, row)

    map_table, map_receipt = additive_artifact(tmp_path / "map-artifact", [row])
    receipt_value = json.loads(map_receipt.read_text())
    receipt_value["outputs"]["component_truth.parquet"] = "00" * 32
    map_receipt.write_text(json.dumps(receipt_value))
    with pytest.raises(ValueError, match="policy_authority_or_output"):
        _plan_additive(tmp_path / "map-case", map_table, map_receipt, row)

    swap_table, swap_receipt = additive_artifact(tmp_path / "swap-artifact", [row])
    original_read = additive_contract.os.read
    calls = 0

    def swapping_read(descriptor: int, size: int) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 3:
            original = swap_table.with_suffix(".original")
            swap_table.replace(original)
            swap_table.write_bytes(original.read_bytes())
        return original_read(descriptor, size)

    monkeypatch.setattr(additive_contract.os, "read", swapping_read)
    with pytest.raises(ValueError, match="identity_drift"):
        _plan_additive(tmp_path / "swap-case", swap_table, swap_receipt, row)


def _protection(tmp_path: Path, accepted_sha: str, roles: dict[str, str]) -> tuple[Path, Path]:
    table = tmp_path / "protection.parquet"
    write_parquet(
        table,
        [
            {"relation_id": key, "protected_role": value, "sealed": value == "sealed_test"}
            for key, value in sorted(roles.items())
        ],
    )
    receipt = tmp_path / "protection-success.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "stage8-paper-protection-selection/v2-success",
                "accepted_mappings_sha256": accepted_sha,
                "census_relations_sha256": "44" * 32,
                "hq250_manifest_sha256": "55" * 32,
                "outputs": {"protection.parquet": sha256_file(table)},
            }
        )
    )
    return table, receipt


def test_plan_v3_protection_region_route_and_photo_frame(tmp_path: Path) -> None:
    """Plan v3: sealing from the protection table, region routing, and the photo frame.

    A sealed relation abstains without any explicit input; a sealed relation that *has* an
    explicit input proves its media was read and fails closed. A region-boardfit relation is
    a work item under the marker route and an abstention under the default route. An input
    without the matcher photo-frame convention (explicit-inputs v1) is refused.
    """
    board = tmp_path / "board.kicad_pcb"
    meta = tmp_path / "render.json"
    board.write_text(BOARD)
    render_meta(meta)
    rows = [
        relation(0, sha256_file(board)),
        relation(1, sha256_file(board), policy="mask_silk_region_boardfit_v1"),
        relation(2, "33" * 32),
    ]
    for row in rows:
        row["render_meta_sha256"] = sha256_file(meta)
    accepted = tmp_path / "accepted.parquet"
    write_parquet(accepted, rows)
    accepted_sha = sha256_file(accepted)
    receipt = tmp_path / "success.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "stage7-accepted-mappings/v2-success",
                "accepted_set_policy_id": "paper-accepted-mappings/v2",
                "accepted_mappings": 3,
                "outputs": {"accepted_mappings.parquet": accepted_sha},
            }
        )
    )
    table, protection_receipt = _protection(
        tmp_path, accepted_sha, {"rel0": "train_pool", "rel1": "paper600", "rel2": "sealed_test"}
    )

    def plan(inputs_rows: list[dict[str, object]], name: str, route: str) -> dict[str, object]:
        inputs = tmp_path / f"{name}.parquet"
        write_parquet(inputs, inputs_rows)
        return build_stage8_plan(
            accepted_mappings=accepted,
            accepted_receipt=receipt,
            explicit_inputs=inputs,
            accepted_mappings_sha256=accepted_sha,
            accepted_receipt_sha256=sha256_file(receipt),
            explicit_inputs_sha256=sha256_file(inputs),
            output_directory=tmp_path / name,
            shard_count=1,
            protection_table=table,
            protection_table_sha256=sha256_file(table),
            protection_receipt=protection_receipt,
            protection_receipt_sha256=sha256_file(protection_receipt),
            region_boardfit_route=route,
        )

    good_inputs = [explicit(rows[0], board, meta), explicit(rows[1], board, meta)]
    routed = plan(good_inputs, "routed", "marker_fallback")
    assert routed["work_items"] == 2
    assert routed["planning_abstention_reasons"] == {"sealed_holdout_no_access": 1}
    assert routed["protection"]["census_relations_sha256"] == "44" * 32
    work = {row["relation_id"]: row for row in pq.read_table(tmp_path / "routed" / "work_items.parquet").to_pylist()}
    assert work["rel1"]["render_policy"] == "mask_silk_region_boardfit_v1"
    assert work["rel1"]["protected_role"] == "paper600"
    assert work["rel0"]["photo_coordinate_frame"] == MATCHER_PHOTO_FRAME
    sealed = pq.read_table(tmp_path / "routed" / "planning_abstentions.parquet").to_pylist()
    assert sealed == [
        {
            "relation_id": "rel2",
            "reason_code": "sealed_holdout_no_access",
            "sealed_holdout": True,
            "protected_role": "sealed_test",
        }
    ]
    default = plan(good_inputs, "default", "abstain")
    assert default["planning_abstention_reasons"] == {
        "region_boardfit_abstain": 1,
        "sealed_holdout_no_access": 1,
    }
    with pytest.raises(ValueError, match="sealed_relation_present_in_explicit_inputs"):
        plan([*good_inputs, explicit(rows[2], board, meta)], "leaked", "marker_fallback")
    legacy = [dict(row) for row in good_inputs]
    for row in legacy:
        del row["photo_coordinate_frame"]
    with pytest.raises(ValueError, match="photo_coordinate_frame"):
        plan(legacy, "legacy", "marker_fallback")


def _single_relation_shard(tmp_path: Path, board_bytes: bytes, *, policy: str) -> list[dict]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    board = tmp_path / "board.kicad_pcb"
    metadata = tmp_path / "render.json"
    board.write_bytes(board_bytes)
    render_meta(metadata)
    if policy != "mask_silk_edge_boardfit_v1":
        meta = json.loads(metadata.read_text())
        meta["render_policy"] = policy
        metadata.write_text(json.dumps(meta))
    row = relation(0, sha256_file(board), policy=policy)
    row["render_meta_sha256"] = sha256_file(metadata)
    accepted = tmp_path / "accepted.parquet"
    write_parquet(accepted, [row])
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "stage7-accepted-mappings/v2-success",
                "accepted_set_policy_id": "paper-accepted-mappings/v2",
                "accepted_mappings": 1,
                "outputs": {"accepted_mappings.parquet": sha256_file(accepted)},
            }
        )
    )
    inputs = tmp_path / "inputs.parquet"
    write_parquet(inputs, [explicit(row, board, metadata)])
    build_stage8_plan(
        accepted_mappings=accepted,
        accepted_receipt=receipt,
        explicit_inputs=inputs,
        accepted_mappings_sha256=sha256_file(accepted),
        accepted_receipt_sha256=sha256_file(receipt),
        explicit_inputs_sha256=sha256_file(inputs),
        output_directory=tmp_path / "plan",
        shard_count=1,
        region_boardfit_route="marker_fallback",
    )
    run_stage8_shard(
        plan_directory=tmp_path / "plan",
        shard_id=0,
        output_directory=tmp_path / "shard",
        allowed_project_roots=(tmp_path,),
    )
    return pq.read_table(tmp_path / "shard" / "transforms.parquet").to_pylist()


def test_shard_v6_latin1_board_degenerate_outline_and_outline_free_region(tmp_path: Path) -> None:
    # A cp1252 "µ" in a value string used to fail the whole board as a UTF-8 error.
    latin1 = BOARD.replace('"chip"', '"10\u00b5F"').encode("latin-1")
    (row,) = _single_relation_shard(tmp_path / "latin1", latin1, policy="mask_silk_edge_boardfit_v1")
    assert (row["status"], row["reason_code"]) == ("succeeded", "validated_edge_extrema_boardfit_transform")
    assert json.loads(row["transform_details_json"])["board_text_encoding"] == "latin-1_fallback"
    # A zero-radius Edge.Cuts circle on the outline is its centre point, not a board failure.
    degenerate = BOARD.replace(
        ' (gr_rect (start 10 20) (end 110 70) (layer "Edge.Cuts"))',
        ' (gr_rect (start 10 20) (end 110 70) (layer "Edge.Cuts"))\n'
        ' (gr_circle (center 50 40) (end 50 40) (layer "Edge.Cuts"))',
    )
    (row,) = _single_relation_shard(
        tmp_path / "degenerate", degenerate.encode(), policy="mask_silk_edge_boardfit_v1"
    )
    assert row["status"] == "succeeded"
    # No outline at all: an edge render still fails with the outline reason; a region render
    # is laid out from its own frame and reaches the marker route (absent here -> its trigger).
    outline_free = BOARD.replace(' (gr_rect (start 10 20) (end 110 70) (layer "Edge.Cuts"))\n', "")
    outline_free = outline_free.replace('  (fp_line (start -1 -1) (end 1 -1) (layer "Edge.Cuts"))\n', "")
    (row,) = _single_relation_shard(
        tmp_path / "edge", outline_free.encode(), policy="mask_silk_edge_boardfit_v1"
    )
    assert (row["status"], row["reason_code"]) == ("failure", "edge_cuts_missing_or_nonfinite")
    (row,) = _single_relation_shard(
        tmp_path / "region", outline_free.encode(), policy="mask_silk_region_boardfit_v1"
    )
    assert (row["status"], row["reason_code"]) == ("failure", "region_boardfit_abstain")
