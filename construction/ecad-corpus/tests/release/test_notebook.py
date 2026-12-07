from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.release.notebook import generate_release_marimo_notebook


class ReleaseNotebookTest(unittest.TestCase):
    def test_generates_checksum_bound_marimo_notebook_and_is_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan"
            plan.mkdir()
            tables = {
                "board_candidates.parquet": [
                    {
                        "normalization_input_id": "candidate-1",
                        "file_location_id": "location-1",
                        "relative_path": "board.kicad_pcb",
                        "processing_status": "processed",
                        "effective_status": "validated",
                        "effective_reason_code": "validated",
                    }
                ],
                "raw_assets.parquet": [],
                "normalized_objects.parquet": [],
                "canonical_objects.parquet": [],
                "source_record_scope.parquet": [],
                "project_groups.parquet": [],
            }
            checksums = {}
            schemas = {
                "normalized_objects.parquet": pa.schema(
                    [
                        ("normalized_sha256", pa.string()),
                        ("object_key", pa.string()),
                        ("size_bytes", pa.int64()),
                    ]
                )
            }
            for name, rows in tables.items():
                path = plan / name
                pq.write_table(pa.Table.from_pylist(rows, schema=schemas.get(name)), path)
                checksums[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            summary = {
                "implementation_version": "ecad-corpus.release-plan/v4",
                "dry_run": True,
                "release_id": "fixture-release",
                "plan_fingerprint": "fixture-fingerprint",
                "board_candidates": 1,
                "raw_assets": 0,
                "normalized_objects": 0,
                "canonical_objects": 0,
                "source_records": 0,
                "project_groups": 0,
                "known_objects": 0,
                "known_bytes": 0,
                "effective_materializations": 1,
                "unresolved_raw_hashes": 0,
                "publish_ready": False,
                "publish_blockers": ["release_build_not_created"],
                "materialization_ready": True,
                "raw_asset_role_counts": {},
                "raw_asset_role_bytes": {},
                "candidate_status_counts": {"validated": 1},
                "bundle_counts": {"board-only": 1},
                "safety": {
                    "legacy_source_files_opened": False,
                    "legacy_directories_enumerated": False,
                    "source_writes": False,
                    "uploads_performed": False,
                },
                "artifact_checksums": checksums,
            }
            (plan / "success.json").write_text(json.dumps(summary))
            output = root / "release_report.py"
            generate_release_marimo_notebook(plan_root=plan, output=output)
            text = output.read_text()
            self.assertIn("import marimo", text)
            self.assertIn("fixture-fingerprint", text)
            self.assertIn("board_candidates.parquet", text)
            before = output.read_bytes()
            generate_release_marimo_notebook(plan_root=plan, output=output)
            self.assertEqual(before, output.read_bytes())


if __name__ == "__main__":
    unittest.main()
