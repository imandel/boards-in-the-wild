"""Temp-directory tests for immutable catalog output and checkpoint contracts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ecad_corpus.catalog import (
    CatalogRunPlan,
    CatalogRunSettings,
    CatalogShard,
    ScanCheckpoint,
    ScanConfig,
    ShardKind,
    ShardPlan,
    scan_batches,
)
from ecad_corpus.execution import Checkpoint, ItemStatus, WorkResult, complete_checkpoint
from ecad_corpus.schema import escape_relative_path, path_bytes_b64
from ecad_corpus.storage import (
    CatalogOutputStore,
    CatalogScopeCheckpointStore,
    DirectoryCheckpointStore,
    JsonlTableSerializer,
    OutputConflictError,
    OutputValidationError,
    PromotionRefusedError,
    append_progress_observation,
    atomic_write_bytes,
    create_staging_directory,
    discard_staging_directory,
    write_progress_snapshot,
)


def make_plan(*, implementation_version: str = "1") -> CatalogRunPlan:
    shard_plan = ShardPlan(
        plan_id="storage-fixture-top-level-plan",
        snapshot_id="storage-fixture-snapshot",
        logical_root_id="storage-fixture-root",
        shards=(
            CatalogShard("root-entries-v1", ShardKind.ROOT_ENTRIES, b""),
            CatalogShard("directory-tree-v1-alpha", ShardKind.DIRECTORY_TREE, b"alpha"),
            CatalogShard("directory-tree-v1-beta", ShardKind.DIRECTORY_TREE, b"beta"),
        ),
    )
    return CatalogRunPlan.build(
        shard_plan,
        settings=CatalogRunSettings(
            batch_size=2,
            execution_shard_count=3,
            implementation="storage-fixture",
            implementation_version=implementation_version,
        ),
    )


def completion_for(plan: CatalogRunPlan, shard_index: int, *, failure: bool = False):
    results = []
    for index, item in enumerate(plan.work_plan.items_for_shard(shard_index)):
        if failure and index == 0:
            results.append(
                WorkResult(
                    item.canonical_id,
                    ItemStatus.FAILED,
                    reason_code="fixture_failure",
                    error_type="RuntimeError",
                    error_message="preserved fixture failure",
                )
            )
        else:
            results.append(
                WorkResult(
                    item.canonical_id,
                    ItemStatus.SUCCEEDED,
                    output_fingerprint=f"out:{item.canonical_id}",
                )
            )
    return complete_checkpoint(
        plan.work_plan,
        Checkpoint(
            plan_fingerprint=plan.work_plan.plan_fingerprint,
            shard_index=shard_index,
            results=tuple(results),
        ),
    )


def shard_rows(shard_index: int):
    def record(label: str):
        return {
            "file_location_id": f"location:{shard_index}:{label}",
            "snapshot_id": "storage-fixture-snapshot",
            "logical_root_id": "storage-fixture-root",
            "relative_path": f"scope-{shard_index}/{label}.bin",
            "path_bytes_b64": None,
            "basename": f"{label}.bin",
            "suffix": ".bin",
            "entry_type": "file",
            "symlink_target": None,
            "symlink_target_bytes_b64": None,
            "symlink_target_kind": None,
            "size_bytes": 1,
            "mtime_ns": 0,
            "mode": 0o600,
            "uid": 1,
            "gid": 1,
            "inode": 1,
            "device": 1,
            "nlink": 1,
            "stat_status": "ok",
            "content_sha256": None,
            "classification_status": "unclassified",
        }

    return (record("b"), record("a"))


def catalog_issue():
    return {
        "snapshot_id": "storage-fixture-snapshot",
        "logical_root_id": "storage-fixture-root",
        "relative_path": "bad-file",
        "path_bytes_b64": None,
        "operation": "lstat",
        "reason_code": "entry_stat_failed",
        "error_type": "PermissionError",
        "errno": 13,
        "message": "preserved fixture issue",
    }


class CatalogOutputStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.plan = make_plan()
        self.store = CatalogOutputStore(self.root.as_uri(), self.plan)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_crash_before_directory_promotion_has_no_final_output(self) -> None:
        final = self.root / "final-output"
        staging = create_staging_directory(final)
        atomic_write_bytes(staging / "partial.json", b"incomplete")

        self.assertTrue(staging.exists())
        self.assertFalse(final.exists())
        discard_staging_directory(staging)
        self.assertFalse(final.exists())

    def test_idempotent_repeat_and_refusal_to_patch_promoted_shard(self) -> None:
        completion = completion_for(self.plan, 0)
        first = self.store.write_shard(completion, records=shard_rows(0), issues=())
        second = self.store.write_shard(completion, records=shard_rows(0), issues=())

        self.assertEqual(first.directory, second.directory)
        self.assertEqual(first.success_manifest, second.success_manifest)
        with self.assertRaises(OutputConflictError):
            self.store.write_shard(
                completion,
                records=({"file_location_id": "location:0:changed"},),
                issues=(),
            )

    def test_wrong_plan_duplicate_ids_and_incomplete_output_are_rejected(self) -> None:
        completion = completion_for(self.plan, 0)
        with self.assertRaisesRegex(OutputValidationError, "duplicate"):
            self.store.write_shard(
                completion,
                records=(
                    {**shard_rows(0)[0], "file_location_id": "duplicate"},
                    {**shard_rows(0)[1], "file_location_id": "duplicate"},
                ),
                issues=(),
            )

        other_plan = make_plan(implementation_version="other")
        with self.assertRaises(OutputValidationError):
            self.store.write_shard(completion_for(other_plan, 0), records=shard_rows(0), issues=())
        with self.assertRaisesRegex(OutputValidationError, "canonical table schema"):
            self.store.write_shard(
                completion,
                records=({"file_location_id": "incomplete"},),
                issues=(),
            )

        stored = self.store.write_shard(completion, records=shard_rows(0), issues=())
        (stored.directory / "records.parquet").unlink()
        with self.assertRaises(OutputValidationError):
            self.store.read_shard(0)

    def test_merge_manifest_is_deterministic_and_preserves_failure_and_issues(self) -> None:
        issue = catalog_issue()
        for index in reversed(range(self.plan.execution_shard_count)):
            self.store.write_shard(
                completion_for(self.plan, index, failure=index == 1),
                records=shard_rows(index),
                issues=(issue,) if index == 1 else (),
            )
        merged = self.store.merge()
        self.assertEqual(
            [row["file_location_id"] for row in merged.records],
            sorted(row["file_location_id"] for row in merged.records),
        )
        self.assertEqual(merged.issues, (issue,))
        failure = next(row for row in merged.completion.results if row.status is ItemStatus.FAILED)
        self.assertEqual(failure.reason_code, "fixture_failure")
        self.assertEqual(failure.error_message, "preserved fixture failure")

        other_root = self.root / "same-logical-output"
        other = CatalogOutputStore(other_root, self.plan)
        for index in range(self.plan.execution_shard_count):
            other.write_shard(
                completion_for(self.plan, index, failure=index == 1),
                records=reversed(shard_rows(index)),
                issues=(issue,) if index == 1 else (),
            )
        other.merge()
        self.assertEqual(
            (self.store.merged_directory / "success.json").read_bytes(),
            (other.merged_directory / "success.json").read_bytes(),
        )
        success = json.loads((self.store.merged_directory / "success.json").read_text())
        self.assertTrue(all(artifact["canonical"] for artifact in success["artifacts"].values()))
        self.assertTrue(
            all(artifact["content_sha256"] for artifact in success["artifacts"].values())
        )

    def test_rejects_inspection_serializer_for_promoted_catalog(self) -> None:
        with self.assertRaisesRegex(ValueError, "canonical table serializers"):
            CatalogOutputStore(
                self.root / "inspection", self.plan, serializer=JsonlTableSerializer()
            )


class CheckpointAndAtomicFileTests(unittest.TestCase):
    def test_checkpoint_resume_lookup_uses_exact_identity(self) -> None:
        scan_root = self.root = Path(tempfile.mkdtemp())
        try:
            (scan_root / "directory").mkdir()
            (scan_root / "directory" / "file.bin").write_bytes(b"fixture")
            config = ScanConfig(
                root=scan_root,
                snapshot_id="checkpoint-snapshot",
                logical_root_id="checkpoint-root",
                batch_size=1,
            )
            checkpoints = [
                batch.checkpoint for batch in scan_batches(config) if batch.checkpoint is not None
            ]
            self.assertTrue(checkpoints)
            store = DirectoryCheckpointStore(scan_root / "checkpoints")
            for checkpoint in checkpoints:
                store.record(checkpoint)
                self.assertEqual(store.record(checkpoint), store.record(checkpoint))
            resumed = list(scan_batches(config, checkpoint_reader=store))
            self.assertEqual(resumed, [])
            self.assertFalse(
                store.is_directory_complete(
                    snapshot_id="different",
                    logical_root_id="checkpoint-root",
                    shard_id="whole-root-v1",
                    relative_path_bytes=b"",
                )
            )
        finally:
            import shutil

            shutil.rmtree(scan_root)

    def test_plan_bound_checkpoint_keys_include_scope_and_plan_fingerprint(self) -> None:
        root = Path(tempfile.mkdtemp())
        try:
            plan = make_plan()
            scope = plan.scope_assignments[1].catalog_shard
            checkpoint = ScanCheckpoint(
                snapshot_id=plan.snapshot_id,
                logical_root_id=plan.logical_root_id,
                shard_id=scope.shard_id,
                completed_directory="invalid-%FF-directory",
                completed_directory_bytes_b64=path_bytes_b64(b"invalid-\xff-directory"),
                records_emitted=1,
                issues_emitted=0,
            )
            first = CatalogScopeCheckpointStore(root / "checkpoints", plan)
            first.record(checkpoint)
            self.assertTrue(
                first.is_directory_complete(
                    snapshot_id=plan.snapshot_id,
                    logical_root_id=plan.logical_root_id,
                    shard_id=scope.shard_id,
                    relative_path_bytes=b"invalid-\xff-directory",
                )
            )
            invalidated = CatalogScopeCheckpointStore(
                root / "checkpoints", make_plan(implementation_version="2")
            )
            self.assertFalse(
                invalidated.is_directory_complete(
                    snapshot_id=plan.snapshot_id,
                    logical_root_id=plan.logical_root_id,
                    shard_id=scope.shard_id,
                    relative_path_bytes=b"invalid-\xff-directory",
                )
            )
        finally:
            import shutil

            shutil.rmtree(root)

    def test_checkpoint_paths_round_trip_canonical_escapes_and_non_utf8_bytes(self) -> None:
        root = Path(tempfile.mkdtemp())
        try:
            store = DirectoryCheckpointStore(root / "checkpoints")
            for raw_path in (b"percent%directory", b"invalid-\xff-directory"):
                checkpoint = ScanCheckpoint(
                    snapshot_id="checkpoint-snapshot",
                    logical_root_id="checkpoint-root",
                    shard_id="fixture-shard",
                    completed_directory=escape_relative_path(raw_path),
                    completed_directory_bytes_b64=(
                        path_bytes_b64(raw_path) if b"\xff" in raw_path else None
                    ),
                    records_emitted=1,
                    issues_emitted=0,
                )
                store.record(checkpoint)
                self.assertTrue(
                    store.is_directory_complete(
                        snapshot_id="checkpoint-snapshot",
                        logical_root_id="checkpoint-root",
                        shard_id="fixture-shard",
                        relative_path_bytes=raw_path,
                    )
                )
        finally:
            import shutil

            shutil.rmtree(root)

    def test_atomic_no_replace_and_replace_snapshot_are_explicit(self) -> None:
        path = Path(tempfile.mkdtemp()) / "progress.json"
        try:
            atomic_write_bytes(path, b"first")
            with self.assertRaises(PromotionRefusedError):
                atomic_write_bytes(path, b"second")
            atomic_write_bytes(path, b"replacement", replace=True)
            self.assertEqual(path.read_bytes(), b"replacement")
        finally:
            import shutil

            shutil.rmtree(path.parent)

    def test_progress_snapshot_replaces_and_observations_append(self) -> None:
        root = Path(tempfile.mkdtemp())
        try:
            snapshot = root / "progress.json"
            history = root / "progress.jsonl"
            write_progress_snapshot(snapshot, {"completed": 1, "failed": 0})
            write_progress_snapshot(snapshot, {"completed": 2, "failed": 1})
            self.assertEqual(snapshot.read_text(), '{"completed":2,"failed":1}')
            append_progress_observation(history, {"event": "started", "sequence": 1})
            append_progress_observation(history, {"event": "checkpoint", "sequence": 2})
            self.assertEqual(
                history.read_text(),
                '{"event":"started","sequence":1}\n{"event":"checkpoint","sequence":2}\n',
            )
        finally:
            import shutil

            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
