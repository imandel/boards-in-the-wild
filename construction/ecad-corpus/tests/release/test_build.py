from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.release.build import build_release


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReleaseBuildTest(unittest.TestCase):
    def test_verified_build_generates_same_origin_browser_and_is_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / "release.toml"
            spec.write_text(
                """schema_version = "ecad-corpus.release-spec/v1"
release_id = "fixture-v1"
snapshot_id = "fixture-snapshot"
normalization_version_id = "normalization-v2"
required_tables = ["fixture"]
[expectations]
board_candidates = 1
processed_candidate_locations = 1
normalization_rows = 1
effective_materializations = 1
[asset_policy]
mode = "ecad-only-v1"
include_asset_roles = ["cad"]
exclude_asset_roles = ["archive", "image"]
include_claim_roles = ["board_file", "license_file", "schematic_file"]
include_extensions = [".kicad_pcb"]
include_filename_prefixes = ["license", "readme"]
[scope]
include_all_board_candidates = true
include_complete_project_assets = true
include_rejected_candidates = true
include_unattempted_candidates = true
[bundles]
types = ["board-only"]
[publish]
provider = "r2"
bucket = "fixture-bucket"
object_prefix = "objects/sha256"
release_prefix = "releases/fixture-v1"
storage_class = "Standard"
public_base_url = "https://docorpus.example"
"""
            )
            table = root / "fixture.parquet"
            pq.write_table(pa.Table.from_pylist([{"id": "fixture"}]), table)
            table_digest = digest(table)

            content = b"fixture board"
            content_digest = hashlib.sha256(content).hexdigest()
            object_root = root / "object-root"
            object = object_root / "sha256" / content_digest[:2] / content_digest
            object.parent.mkdir(parents=True)
            object.write_bytes(content)

            plan = root / "plan"
            plan.mkdir()
            rows = {
                "board_candidates.parquet": [
                    {
                        "normalization_input_id": "candidate-1",
                        "file_location_id": "location-1",
                        "logical_root_id": "legacy_hw",
                        "relative_path": "fixture.kicad_pcb",
                        "probable_format": "kicad_pcb",
                        "legacy_candidate": True,
                        "content_sha256": content_digest,
                        "processing_status": "processed",
                        "effective_status": "validated",
                        "effective_reason_code": "validated",
                        "normalized_sha256": content_digest,
                        "normalized_object_key": f"objects/sha256/{content_digest[:2]}/{content_digest}",
                        "source_record_ids": [],
                        "project_group_ids": ["project-1"],
                    }
                ],
                "raw_assets.parquet": [
                    {
                        "file_location_id": "location-1",
                        "size_bytes": len(content),
                        "hash_status": "materialized",
                        "object_source": "materialization",
                        "object_relative_path": f"sha256/{content_digest[:2]}/{content_digest}",
                        "content_sha256": content_digest,
                        "object_key": f"objects/sha256/{content_digest[:2]}/{content_digest}",
                    }
                ],
                "normalized_objects.parquet": [
                    {
                        "normalized_sha256": content_digest,
                        "object_key": f"objects/sha256/{content_digest[:2]}/{content_digest}",
                        "size_bytes": len(content),
                        "artifact_root_id": "normalization_parent",
                        "artifact_relative_path": "unused",
                        "source_kind": "manifested_legacy_source",
                    }
                ],
                "canonical_objects.parquet": [
                    {
                        "object_kind": "canonical_table",
                        "table_id": "fixture",
                        "sha256": table_digest,
                        "size_bytes": table.stat().st_size,
                        "object_key": f"objects/sha256/{table_digest[:2]}/{table_digest}",
                        "content_type": "application/vnd.apache.parquet",
                    }
                ],
                "source_record_scope.parquet": [],
                "project_groups.parquet": [
                    {
                        "project_group_id": "project-1",
                        "source_record_count": 1,
                        "board_candidate_relations": 1,
                        "raw_asset_relations": 1,
                    }
                ],
            }
            schemas = {
                "source_record_scope.parquet": pa.schema(
                    [
                        ("source_record_id", pa.string()),
                        ("project_group_id", pa.string()),
                        ("direct_board_candidate_relation", pa.bool_()),
                    ]
                )
            }
            checksums = {}
            for name, value in rows.items():
                path = plan / name
                pq.write_table(pa.Table.from_pylist(value, schema=schemas.get(name)), path)
                checksums[name] = digest(path)
            manifest = {
                "implementation_version": "ecad-corpus.release-plan/v4",
                "dry_run": True,
                "release_id": "fixture-v1",
                "snapshot_id": "fixture-snapshot",
                "normalization_version_id": "normalization-v2",
                "plan_fingerprint": "fixture-plan-fingerprint",
                "spec_checksum": digest(spec),
                "input_checksums": {"fixture": table_digest},
                "board_candidates": 1,
                "raw_assets": 1,
                "normalized_objects": 1,
                "canonical_objects": 1,
                "source_records": 0,
                "project_groups": 1,
                "materialization_ready": True,
                "unresolved_raw_hashes": 0,
                "safety": {
                    "legacy_source_files_opened": False,
                    "legacy_directories_enumerated": False,
                    "source_writes": False,
                    "uploads_performed": False,
                },
                "artifact_checksums": checksums,
            }
            (plan / "success.json").write_text(json.dumps(manifest))

            output = root / "build"
            summary = build_release(
                spec_path=spec,
                plan_root=plan,
                raw_object_stores={"materialization": object_root},
                artifact_roots={},
                canonical_tables={"fixture": table},
                output_root=output,
                workers=2,
            )
            self.assertEqual(summary.objects, 8)  # raw, canonical table, and six plan artifacts
            self.assertEqual(summary.browser_entries, 1)
            self.assertIn(
                "fixture.kicad_pcb", (output / "public" / "browse-index.json").read_text()
            )
            self.assertIn(
                "fetch('browse-index.json')", (output / "public" / "index.html").read_text()
            )
            self.assertIn("table-wrap", (output / "public" / "index.html").read_text())
            release_manifest = json.loads((output / "public" / "release-manifest.json").read_text())
            self.assertEqual(release_manifest["browser"]["entries"], 1)
            before = (output / "success.json").read_bytes()
            build_release(
                spec_path=spec,
                plan_root=plan,
                raw_object_stores={"materialization": object_root},
                artifact_roots={},
                canonical_tables={"fixture": table},
                output_root=output,
                workers=1,
            )
            self.assertEqual(before, (output / "success.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
