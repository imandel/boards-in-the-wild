from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.release.materialization import (
    build_materialization_plan,
    materialize_release_shard,
    merge_materializations,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_plan(root: Path, raw_rows: list[dict]) -> Path:
    plan = root / "release-plan"
    plan.mkdir()
    files = {
        "board_candidates.parquet": [],
        "raw_assets.parquet": raw_rows,
        "normalized_objects.parquet": [],
        "canonical_objects.parquet": [],
        "source_record_scope.parquet": [],
        "project_groups.parquet": [],
    }
    checksums = {}
    schemas = {
        "board_candidates.parquet": pa.schema(
            [
                ("normalization_input_id", pa.string()),
                ("file_location_id", pa.string()),
                ("effective_status", pa.string()),
            ]
        ),
        "normalized_objects.parquet": pa.schema(
            [
                ("normalized_sha256", pa.string()),
                ("object_key", pa.string()),
                ("size_bytes", pa.int64()),
            ]
        ),
    }
    for name, rows in files.items():
        path = plan / name
        pq.write_table(pa.Table.from_pylist(rows, schema=schemas.get(name)), path)
        checksums[name] = _sha(path)
    manifest = {
        "implementation_version": "ecad-corpus.release-plan/v4",
        "dry_run": True,
        "release_id": "fixture-v1",
        "plan_fingerprint": "fixture-plan-fingerprint",
        "board_candidates": 0,
        "raw_assets": len(raw_rows),
        "normalized_objects": 0,
        "canonical_objects": 0,
        "source_records": 0,
        "project_groups": 0,
        "safety": {
            "legacy_source_files_opened": False,
            "legacy_directories_enumerated": False,
            "source_writes": False,
            "uploads_performed": False,
        },
        "artifact_checksums": checksums,
    }
    (plan / "success.json").write_text(json.dumps(manifest))
    return plan


class ReleaseMaterializationTest(unittest.TestCase):
    def test_manifest_bound_hash_copy_dedup_merge_and_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            first = source / "first.kicad_pcb"
            second = source / "second.kicad_pcb"
            first.write_bytes(b"same ECAD payload")
            second.write_bytes(b"same ECAD payload")
            digest = _sha(first)
            rows = []
            for index, path in enumerate((first, second)):
                current = path.stat()
                rows.append(
                    {
                        "file_location_id": f"location-{index}",
                        "logical_root_id": "fixture",
                        "relative_path": path.name,
                        "path_bytes_b64": None,
                        "size_bytes": current.st_size,
                        "mtime_ns": current.st_mtime_ns,
                        "content_sha256": digest if index == 0 else None,
                        "selection_reasons": ["board_candidate"],
                    }
                )
            release_plan = _write_plan(root, rows)
            materialization_plan = root / "materialization-plan"
            summary = build_materialization_plan(
                release_plan_root=release_plan,
                output_root=materialization_plan,
                shard_count=1,
            )
            self.assertEqual((summary.rows, summary.shards), (2, 1))
            output = root / "materialization"
            shard = materialize_release_shard(
                materialization_plan_root=materialization_plan,
                output_root=output,
                source_roots={"fixture": source},
                shard_id=0,
                workers=2,
            )
            self.assertEqual((shard.succeeded, shard.failed), (2, 0))
            object_path = output / "objects" / "sha256" / digest[:2] / digest
            self.assertEqual(object_path.read_bytes(), b"same ECAD payload")
            merged = merge_materializations(
                materialization_plan_root=materialization_plan, output_root=output
            )
            merged_summary = json.loads((merged / "success.json").read_text())
            self.assertEqual((merged_summary["rows"], merged_summary["unique_objects"]), (2, 1))
            before = (output / "shards" / "0000" / "success.json").read_bytes()
            no_op = materialize_release_shard(
                materialization_plan_root=materialization_plan,
                output_root=output,
                source_roots={"fixture": source},
                shard_id=0,
                workers=1,
            )
            self.assertTrue(no_op.skipped_existing)
            self.assertEqual(before, (output / "shards" / "0000" / "success.json").read_bytes())

    def test_stat_drift_is_preserved_as_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            payload = source / "drift.kicad_pcb"
            payload.write_bytes(b"before")
            original = payload.stat()
            row = {
                "file_location_id": "drift-location",
                "logical_root_id": "fixture",
                "relative_path": payload.name,
                "path_bytes_b64": None,
                "size_bytes": original.st_size,
                "mtime_ns": original.st_mtime_ns,
                "content_sha256": _sha(payload),
                "selection_reasons": ["board_candidate"],
            }
            release_plan = _write_plan(root, [row])
            materialization_plan = root / "materialization-plan"
            build_materialization_plan(
                release_plan_root=release_plan,
                output_root=materialization_plan,
                shard_count=1,
            )
            payload.write_bytes(b"after changed")
            output = root / "materialization"
            summary = materialize_release_shard(
                materialization_plan_root=materialization_plan,
                output_root=output,
                source_roots={"fixture": source},
                shard_id=0,
            )
            self.assertEqual((summary.succeeded, summary.failed), (0, 1))
            rows = pq.read_table(
                output / "shards" / "0000" / "materializations.parquet"
            ).to_pylist()
            self.assertEqual(rows[0]["reason_code"], "ValueError")
            merged = merge_materializations(
                materialization_plan_root=materialization_plan, output_root=output
            )
            self.assertFalse(json.loads((merged / "success.json").read_text())["publish_ready"])


if __name__ == "__main__":
    unittest.main()
