from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.release.planning import build_release_plan
from ecad_corpus.release.validation import validate_release_plan, write_release_plan_receipt

CATALOG_SCHEMA = pa.schema(
    [
        ("file_location_id", pa.string()),
        ("snapshot_id", pa.string()),
        ("logical_root_id", pa.string()),
        ("relative_path", pa.string()),
        ("path_bytes_b64", pa.string()),
        ("size_bytes", pa.int64()),
        ("mtime_ns", pa.int64()),
        ("entry_type", pa.string()),
        ("stat_status", pa.string()),
    ]
)


class ReleasePlanningTest(unittest.TestCase):
    def test_metadata_only_dry_run_includes_candidates_and_project_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tables = root / "tables"
            tables.mkdir()
            paths: dict[str, Path] = {}

            def write(table_id: str, rows: list[dict], schema: pa.Schema | None = None) -> None:
                path = tables / f"{table_id}.parquet"
                pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
                paths[table_id] = path

            catalog_rows = []
            for index, name in enumerate(
                ("board-a.kicad_pcb", "board-b.pcb", "board-c.brd", "symbols.kicad_sym")
            ):
                catalog_rows.append(
                    {
                        "file_location_id": f"location-{index}",
                        "snapshot_id": "fixture-snapshot",
                        "logical_root_id": "legacy_hw",
                        "relative_path": name,
                        "path_bytes_b64": None,
                        "size_bytes": 100 + index,
                        "mtime_ns": index + 1,
                        "entry_type": "file",
                        "stat_status": "ok",
                    }
                )
            write("catalog_legacy_hw", catalog_rows, CATALOG_SCHEMA)
            write("catalog_legacy_oshwa", [], CATALOG_SCHEMA)
            write(
                "normalization_input",
                [
                    {
                        "normalization_input_id": f"candidate-{index}",
                        "file_location_id": f"location-{index}",
                        "logical_root_id": "legacy_hw",
                        "relative_path": catalog_rows[index]["relative_path"],
                        "size_bytes": catalog_rows[index]["size_bytes"],
                        "probable_format": "kicad_pcb",
                        "evidence": ["fixture"],
                        "legacy_candidate": index < 2,
                        "legacy_status": "ok" if index == 0 else "failed",
                        "legacy_success": index == 0,
                    }
                    for index in range(3)
                ],
            )
            write(
                "normalization_attempts",
                [
                    {
                        "content_sha256": "a" * 64,
                        "parent_attempt_id": "attempt-a",
                        "parent_status": "succeeded",
                        "parent_reason_code": "validated",
                        "parent_detected_format": "kicad_native",
                        "effective_status": "validated",
                        "effective_reason_code": "validated",
                        "effective_source": "parent",
                        "recovery_id": None,
                        "implementation": None,
                        "implementation_version": None,
                        "materialization_status": "populated",
                        "outline_status": "validated",
                        "region_status": "not_assessed",
                        "render_status": "validated",
                        "footprint_count": 2,
                        "pad_count": 8,
                        "normalized_sha256": "b" * 64,
                        "artifact_uri": "normalization-version://normalization-v1/attempt/attempt-a",
                        "evidence_uri": None,
                    },
                    {
                        "content_sha256": "c" * 64,
                        "parent_attempt_id": "attempt-b",
                        "parent_status": "failed",
                        "parent_reason_code": "unsupported_detected_format",
                        "parent_detected_format": "unknown",
                        "effective_status": "rejected",
                        "effective_reason_code": "unsupported_detected_format",
                        "effective_source": "parent_rejection",
                        "recovery_id": None,
                        "implementation": None,
                        "implementation_version": None,
                        "materialization_status": "none",
                        "outline_status": "unknown",
                        "region_status": "none",
                        "render_status": "not_attempted",
                        "footprint_count": 0,
                        "pad_count": 0,
                        "normalized_sha256": None,
                        "artifact_uri": None,
                        "evidence_uri": None,
                    },
                ],
            )
            write(
                "normalization_content_aliases",
                [
                    {"file_location_id": "location-0", "content_sha256": "a" * 64},
                    {"file_location_id": "location-1", "content_sha256": "c" * 64},
                ],
            )
            write(
                "normalization_work_items",
                [
                    {
                        "content_sha256": "a" * 64,
                        "logical_root_id": "legacy_hw",
                        "relative_path": "board-a.kicad_pcb",
                        "size_bytes": 100,
                    },
                    {
                        "content_sha256": "c" * 64,
                        "logical_root_id": "legacy_hw",
                        "relative_path": "board-b.pcb",
                        "size_bytes": 101,
                    },
                ],
            )
            write("normalization_shards", [{"shard_id": 0}])
            write("source_records", [{"source_record_id": "record-1"}])
            write(
                "file_claims",
                [
                    {
                        "file_claim_id": "claim-1",
                        "source_record_id": "record-1",
                        "logical_root_id": "legacy_hw",
                        "relative_path": "board-a.kicad_pcb",
                        "claim_role": "board",
                        "file_location_id": "location-0",
                        "match_status": "matched",
                    },
                    {
                        "file_claim_id": "claim-2",
                        "source_record_id": "record-1",
                        "logical_root_id": "legacy_hw",
                        "relative_path": "symbols.kicad_sym",
                        "claim_role": "symbol_library",
                        "file_location_id": "location-3",
                        "match_status": "matched",
                    },
                ],
            )
            relation_schema = pa.schema(
                [
                    ("source_record_relation_id", pa.string()),
                    ("from_source_record_id", pa.string()),
                    ("to_source_record_id", pa.string()),
                    ("relation_type", pa.string()),
                ]
            )
            write("source_record_relations", [], relation_schema)
            write(
                "asset_classifications",
                [
                    {"file_location_id": f"location-{index}", "asset_role": "cad"}
                    for index in range(4)
                ],
            )
            parent = root / "parent"
            shard = parent / "shards" / "00000"
            item = shard / "items" / "attempt-a"
            item.mkdir(parents=True)
            (item / "board.kicad_pcb").write_bytes(b"normalized")
            pq.write_table(
                pa.Table.from_pylist([{"attempt_id": "attempt-a"}]),
                shard / "attempts.parquet",
            )
            spec = root / "release.toml"
            required = ", ".join(f'"{key}"' for key in sorted(paths))
            spec.write_text(
                f"""schema_version = "ecad-corpus.release-spec/v1"
release_id = "fixture-v1"
snapshot_id = "fixture-snapshot"
normalization_version_id = "normalization-v2"
required_tables = [{required}]
[expectations]
board_candidates = 3
processed_candidate_locations = 2
normalization_rows = 2
effective_materializations = 1
[asset_policy]
mode = "ecad-only-v1"
include_asset_roles = ["cad"]
exclude_asset_roles = ["archive", "image"]
include_claim_roles = ["board_file", "license_file", "schematic_file"]
include_extensions = [".kicad_pcb", ".kicad_sym"]
include_filename_prefixes = ["license", "readme"]
[scope]
include_all_board_candidates = true
include_complete_project_assets = true
include_rejected_candidates = true
include_unattempted_candidates = true
[bundles]
types = ["board-only", "ecad-project", "complete-source-record"]
[publish]
provider = "r2"
bucket = "fixture"
object_prefix = "objects/sha256"
release_prefix = "releases/fixture-v1"
storage_class = "Standard"
"""
            )
            output = root / "plan"
            summary = build_release_plan(
                spec_path=spec,
                tables=paths,
                artifact_roots={},
                parent_normalization_root=parent,
                output_root=output,
            )
            self.assertEqual(summary.board_candidates, 3)
            self.assertEqual(summary.effective_materializations, 1)
            self.assertEqual(summary.raw_assets, 4)
            self.assertEqual(summary.unresolved_raw_hashes, 2)
            manifest = json.loads((output / "success.json").read_text())
            self.assertTrue(manifest["dry_run"])
            self.assertFalse(manifest["publish_ready"])
            self.assertFalse(manifest["safety"]["legacy_source_files_opened"])
            validation = validate_release_plan(output)
            self.assertTrue(validation["valid"])
            receipt = root / "receipt.json"
            write_release_plan_receipt(plan_root=output, output=receipt)
            self.assertEqual(json.loads(receipt.read_text())["release_id"], "fixture-v1")
            write_release_plan_receipt(plan_root=output, output=receipt)

            before = (output / "success.json").read_bytes()
            build_release_plan(
                spec_path=spec,
                tables=paths,
                artifact_roots={},
                parent_normalization_root=parent,
                output_root=output,
            )
            self.assertEqual(before, (output / "success.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
