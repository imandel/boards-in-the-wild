from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.normalize.composition import RECOVERY_SCHEMA, compose_normalization_version


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NormalizationCompositionTest(unittest.TestCase):
    def test_parent_success_is_referenced_and_failure_is_recovered_without_copy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "parent.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "content_sha256": "1" * 64,
                            "attempt_id": "attempt-parent-success",
                            "status": "succeeded",
                            "reason_code": "validated",
                            "detected_format": "kicad_native",
                            "footprint_count": 2,
                            "pad_count": 8,
                            "normalized_sha256": "2" * 64,
                        },
                        {
                            "content_sha256": "3" * 64,
                            "attempt_id": "attempt-parent-failure",
                            "status": "failed",
                            "reason_code": "missing_board_outline",
                            "detected_format": "eagle_xml",
                            "footprint_count": 3,
                            "pad_count": 12,
                            "normalized_sha256": None,
                        },
                    ]
                ),
                parent,
            )
            artifacts = root / "recoveries"
            artifacts.mkdir()
            board = artifacts / "board.kicad_pcb"
            board.write_text("(kicad_pcb (footprint x) (pad 1 thru_hole circle))")
            recoveries = root / "recoveries.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "recovery_id": "recovery-1",
                            "content_sha256": "3" * 64,
                            "implementation": "fixture-recovery",
                            "implementation_version": "fixture/v1",
                            "priority": 20,
                            "effective_status": "materialized",
                            "reason_code": "populated_region_synthetic",
                            "materialization_status": "populated",
                            "outline_status": "missing",
                            "region_status": "synthetic",
                            "render_status": "failed",
                            "footprint_count": 3,
                            "pad_count": 12,
                            "artifact_root_id": "fixture",
                            "artifact_relative_path": board.name,
                            "normalized_sha256": _sha(board),
                            "evidence_uri": "evidence://fixture/recovery-1",
                            "input_fingerprint": "input-1",
                            "config_fingerprint": "config-1",
                        }
                    ],
                    schema=RECOVERY_SCHEMA,
                ),
                recoveries,
            )
            output = root / "v2"
            summary = compose_normalization_version(
                parent_attempts=parent,
                recovery_records=recoveries,
                artifact_roots={"fixture": artifacts},
                output_root=output,
                parent_version_id="normalization-v1",
                version_id="normalization-v2",
            )
            self.assertEqual(summary.parent_successes, 1)
            self.assertEqual(summary.added_materializations, 1)
            self.assertEqual(summary.effective_materializations, 2)
            rows = {
                row["content_sha256"]: row
                for row in pq.read_table(output / "attempts.parquet").to_pylist()
            }
            self.assertEqual(rows["1" * 64]["effective_source"], "parent")
            self.assertEqual(rows["3" * 64]["effective_source"], "recovery")
            self.assertTrue(rows["1" * 64]["artifact_uri"].startswith("normalization-version://"))
            self.assertTrue(rows["3" * 64]["artifact_uri"].startswith("artifact-root://"))
            self.assertFalse((output / "board.kicad_pcb").exists())
            before = (output / "success.json").read_bytes()
            again = compose_normalization_version(
                parent_attempts=parent,
                recovery_records=recoveries,
                artifact_roots={"fixture": artifacts},
                output_root=output,
                parent_version_id="normalization-v1",
                version_id="normalization-v2",
            )
            self.assertEqual(again.added_materializations, 1)
            self.assertEqual(before, (output / "success.json").read_bytes())
            manifest = json.loads(before)
            self.assertFalse(manifest["parent_artifacts_copied"])
            self.assertFalse(manifest["recovery_artifacts_copied"])

    def test_recovery_cannot_replace_parent_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "parent.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "content_sha256": "a" * 64,
                            "attempt_id": "attempt",
                            "status": "succeeded",
                            "reason_code": "validated",
                            "detected_format": "kicad_native",
                            "footprint_count": 2,
                            "pad_count": 4,
                            "normalized_sha256": "b" * 64,
                        }
                    ]
                ),
                parent,
            )
            artifacts = root / "artifacts"
            artifacts.mkdir()
            board = artifacts / "board"
            board.write_text("board")
            recovery = root / "recovery.parquet"
            row = {
                "recovery_id": "invalid-replacement",
                "content_sha256": "a" * 64,
                "implementation": "fixture",
                "implementation_version": "v1",
                "priority": 1,
                "effective_status": "validated",
                "reason_code": "validated",
                "materialization_status": "populated",
                "outline_status": "validated",
                "region_status": "validated",
                "render_status": "validated",
                "footprint_count": 2,
                "pad_count": 4,
                "artifact_root_id": "fixture",
                "artifact_relative_path": "board",
                "normalized_sha256": _sha(board),
                "evidence_uri": "evidence://fixture",
                "input_fingerprint": "input",
                "config_fingerprint": "config",
            }
            pq.write_table(pa.Table.from_pylist([row], schema=RECOVERY_SCHEMA), recovery)
            with self.assertRaisesRegex(ValueError, "replace a parent success"):
                compose_normalization_version(
                    parent_attempts=parent,
                    recovery_records=recovery,
                    artifact_roots={"fixture": artifacts},
                    output_root=root / "v2",
                    parent_version_id="v1",
                    version_id="v2",
                )


if __name__ == "__main__":
    unittest.main()
