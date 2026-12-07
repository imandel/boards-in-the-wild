from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.release.refresh import build_drift_refresh_plan, execute_drift_refresh


class DriftRefreshTest(unittest.TestCase):
    def test_exact_preselected_pro_refresh_is_hashed_and_proposed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            project = source / "board.pro"
            project.write_bytes(b"new project file")
            old_stat = project.stat()
            failed = root / "failed.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "file_location_id": "fixture-location",
                            "logical_root_id": "fixture",
                            "relative_path": "board.pro",
                            "path_bytes_b64": None,
                            "size_bytes": old_stat.st_size,
                            "mtime_ns": old_stat.st_mtime_ns - 1,
                            "selection_reasons": ["extension:.pro"],
                            "status": "failed",
                        }
                    ]
                ),
                failed,
            )
            plan = root / "plan"
            planned = build_drift_refresh_plan(
                failed_materializations=failed,
                source_roots={"fixture": source},
                selection_reason="extension:.pro",
                expected_rows=1,
                output_root=plan,
            )
            self.assertEqual(planned.rows, 1)
            execution = root / "execution"
            refreshed = execute_drift_refresh(
                refresh_plan_root=plan,
                source_roots={"fixture": source},
                output_root=execution,
                workers=1,
            )
            self.assertEqual((refreshed.succeeded, refreshed.failed), (1, 0))
            decision = json.loads((execution / "decision.json").read_text())
            self.assertEqual(decision["decision"], "proposed_current_content_delta")
            result = pq.read_table(execution / "refresh_results.parquet").to_pylist()[0]
            self.assertTrue((execution / "objects" / result["object_relative_path"]).is_file())
            no_op = execute_drift_refresh(
                refresh_plan_root=plan,
                source_roots={"fixture": source},
                output_root=execution,
            )
            self.assertEqual(no_op.succeeded, 1)

    def test_file_changed_after_refresh_plan_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            project = source / "board.pro"
            project.write_bytes(b"first")
            current = project.stat()
            failed = root / "failed.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "file_location_id": "fixture-location",
                            "logical_root_id": "fixture",
                            "relative_path": "board.pro",
                            "path_bytes_b64": None,
                            "size_bytes": current.st_size,
                            "mtime_ns": current.st_mtime_ns - 1,
                            "selection_reasons": ["extension:.pro"],
                            "status": "failed",
                        }
                    ]
                ),
                failed,
            )
            plan = root / "plan"
            build_drift_refresh_plan(
                failed_materializations=failed,
                source_roots={"fixture": source},
                selection_reason="extension:.pro",
                expected_rows=1,
                output_root=plan,
            )
            project.write_bytes(b"changed after plan")
            execution = root / "execution"
            result = execute_drift_refresh(
                refresh_plan_root=plan,
                source_roots={"fixture": source},
                output_root=execution,
            )
            self.assertEqual((result.succeeded, result.failed), (0, 1))
            self.assertEqual(
                json.loads((execution / "decision.json").read_text())["decision"], "not_acceptable"
            )


if __name__ == "__main__":
    unittest.main()
