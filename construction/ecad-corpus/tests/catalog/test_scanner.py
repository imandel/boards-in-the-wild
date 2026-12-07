"""Synthetic-tree tests for the metadata-only Stage 1 scanner."""

from __future__ import annotations

import errno
import os
import tempfile
import unittest
from base64 import b64decode
from pathlib import Path
from unittest.mock import patch

from ecad_corpus.catalog import (
    EntryType,
    ScanConfig,
    StatStatus,
    SymlinkTargetKind,
    build_top_level_shard_plan,
    scan_batches,
)
from ecad_corpus.catalog import scanner as scanner_module
from ecad_corpus.schema import file_location_id


def raw_path(record_or_issue: object) -> bytes:
    display = getattr(record_or_issue, "relative_path")
    encoded = getattr(record_or_issue, "path_bytes_b64")
    return b64decode(encoded) if encoded is not None else display.encode("utf-8")


def collect(
    config: ScanConfig, **kwargs: object
) -> tuple[list[object], list[object], list[object]]:
    records: list[object] = []
    issues: list[object] = []
    checkpoints: list[object] = []
    for batch in scan_batches(config, **kwargs):
        records.extend(batch.records)
        issues.extend(batch.issues)
        if batch.checkpoint is not None:
            checkpoints.append(batch.checkpoint)
    return records, issues, checkpoints


@unittest.skipUnless(hasattr(os, "symlink"), "symlink support is required")
class ScannerFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name) / "root"
        self.root.mkdir()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def config(self, *, batch_size: int = 3, root: Path | None = None) -> ScanConfig:
        return ScanConfig(
            root=root or self.root,
            snapshot_id="fixture-snapshot-v1",
            logical_root_id="fixture-root",
            batch_size=batch_size,
        )

    def write(self, relative_path: str, payload: bytes = b"fixture") -> None:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    def symlink(self, target: bytes, name: bytes) -> None:
        os.symlink(target, os.fsencode(self.root) + b"/" + name)

    def test_hidden_unknown_and_non_utf8_names_are_preserved(self) -> None:
        self.write(".hidden/inside.unknown", b"hidden")
        self.write("ordinary.weird_extension", b"ordinary")
        self.write("README", b"no suffix")
        raw_root = os.fsencode(self.root)
        raw_name = b"bad-\xff-name.mystery"
        descriptor = os.open(raw_root + b"/" + raw_name, os.O_WRONLY | os.O_CREAT, 0o600)
        os.close(descriptor)

        records, issues, checkpoints = collect(self.config(batch_size=1))
        by_raw_path = {raw_path(record): record for record in records}

        self.assertEqual(issues, [])
        self.assertIn(b".hidden", by_raw_path)
        self.assertIn(b".hidden/inside.unknown", by_raw_path)
        self.assertIn(b"ordinary.weird_extension", by_raw_path)
        self.assertIn(b"README", by_raw_path)
        non_utf8 = by_raw_path[raw_name]
        self.assertEqual(non_utf8.path_bytes_b64, "YmFkLf8tbmFtZS5teXN0ZXJ5")
        self.assertEqual(non_utf8.relative_path, "bad-%FF-name.mystery")
        self.assertEqual(non_utf8.entry_type, EntryType.FILE)
        self.assertEqual(non_utf8.suffix, ".mystery")
        self.assertTrue(checkpoints)

    def test_symlinks_are_never_traversed_and_are_classified(self) -> None:
        self.write("target.bin")
        self.write("internal-directory/child.not_scanned_through_link")
        outside = Path(self.temporary_directory.name) / "outside"
        outside.mkdir()
        (outside / "external-only.txt").write_text("must never be cataloged via link")

        self.symlink(b"target.bin", b"internal-file-link")
        self.symlink(b"internal-directory", b"internal-directory-link")
        self.symlink(b"does-not-exist", b"broken-link")
        self.symlink(b"cycle-b", b"cycle-a")
        self.symlink(b"cycle-a", b"cycle-b")
        self.symlink(os.fsencode(self.root) + b"/target.bin", b"absolute-internal-link")
        self.symlink(os.fsencode(outside), b"absolute-external-link")
        self.symlink(b"../outside", b"relative-external-link")

        records, issues, _ = collect(self.config())
        self.assertEqual(issues, [])
        by_raw_path = {raw_path(record): record for record in records}
        kinds = {
            name: by_raw_path[name].symlink_target_kind
            for name in by_raw_path
            if by_raw_path[name].entry_type is EntryType.SYMLINK
        }
        self.assertEqual(kinds[b"internal-file-link"], SymlinkTargetKind.INTERNAL)
        self.assertEqual(kinds[b"internal-directory-link"], SymlinkTargetKind.INTERNAL)
        self.assertEqual(kinds[b"broken-link"], SymlinkTargetKind.BROKEN)
        self.assertEqual(kinds[b"cycle-a"], SymlinkTargetKind.CYCLE)
        self.assertEqual(kinds[b"cycle-b"], SymlinkTargetKind.CYCLE)
        self.assertEqual(kinds[b"absolute-internal-link"], SymlinkTargetKind.INTERNAL)
        self.assertEqual(kinds[b"absolute-external-link"], SymlinkTargetKind.EXTERNAL)
        self.assertEqual(kinds[b"relative-external-link"], SymlinkTargetKind.EXTERNAL)
        self.assertNotIn(b"absolute-external-link/external-only.txt", by_raw_path)
        self.assertNotIn(b"external-only.txt", by_raw_path)
        self.assertNotIn(b"internal-directory-link/child.not_scanned_through_link", by_raw_path)
        self.assertIn(b"internal-directory/child.not_scanned_through_link", by_raw_path)

    def test_order_batches_shards_and_checkpoints_are_deterministic(self) -> None:
        self.write("z-root.unknown")
        self.write("a-root.bin")
        self.write("z-dir/z-child")
        self.write("a-dir/b-child")
        self.write("a-dir/a-child")

        config = self.config(batch_size=2)
        first_records, first_issues, first_checkpoints = collect(config)
        second_records, second_issues, second_checkpoints = collect(config)
        self.assertEqual(first_issues, [])
        self.assertEqual(second_issues, [])
        self.assertEqual(
            [raw_path(record) for record in first_records],
            [raw_path(record) for record in second_records],
        )
        self.assertEqual(
            [checkpoint.completed_directory for checkpoint in first_checkpoints],
            [checkpoint.completed_directory for checkpoint in second_checkpoints],
        )
        self.assertEqual(
            [checkpoint.completed_directory for checkpoint in first_checkpoints],
            ["a-dir", "z-dir", ""],
        )

        for batch in scan_batches(config):
            self.assertLessEqual(len(batch.records) + len(batch.issues), 2)

        first_plan = build_top_level_shard_plan(config)
        second_plan = build_top_level_shard_plan(config)
        self.assertEqual(first_plan.to_mapping(), second_plan.to_mapping())
        shard_records: list[object] = []
        shard_issues: list[object] = []
        for shard in first_plan.shards:
            records, issues, _ = collect(config, shard=shard)
            shard_records.extend(records)
            shard_issues.extend(issues)
        self.assertEqual(shard_issues, [])
        self.assertEqual(
            sorted(record.canonical_sort_key() for record in first_records),
            sorted(record.canonical_sort_key() for record in shard_records),
        )
        self.assertEqual(
            sorted(raw_path(record) for record in first_records),
            sorted(raw_path(record) for record in shard_records),
        )

        class CompletedADirectory:
            def is_directory_complete(self, **kwargs: object) -> bool:
                return kwargs["relative_path_bytes"] == b"a-dir"

        resumed_records, resumed_issues, _ = collect(
            config, checkpoint_reader=CompletedADirectory()
        )
        self.assertEqual(resumed_issues, [])
        self.assertFalse(any(raw_path(record).startswith(b"a-dir") for record in resumed_records))

    def test_scandir_descriptors_do_not_leak_across_many_directories(self) -> None:
        if not Path("/proc/self/fd").is_dir():
            self.skipTest("Linux procfs is required for descriptor accounting")
        for index in range(300):
            self.write(f"wide/directory-{index:04d}/file.bin")

        before = len(tuple(Path("/proc/self/fd").iterdir()))
        records, issues, _ = collect(self.config(batch_size=17))
        after = len(tuple(Path("/proc/self/fd").iterdir()))

        self.assertEqual(issues, [])
        self.assertEqual(sum(record.entry_type is EntryType.FILE for record in records), 300)
        self.assertLessEqual(after - before, 2)

    def test_structured_permission_stat_error_is_preserved(self) -> None:
        self.write("denied.bin")
        original_lstat_at = scanner_module._lstat_at

        def denied_lstat(directory_fd: int, name: bytes) -> os.stat_result:
            if name == b"denied.bin":
                raise PermissionError(errno.EACCES, "fixture permission denial", name)
            return original_lstat_at(directory_fd, name)

        with patch.object(scanner_module, "_lstat_at", side_effect=denied_lstat):
            records, issues, _ = collect(self.config())

        denied_record = next(record for record in records if raw_path(record) == b"denied.bin")
        denied_issue = next(issue for issue in issues if raw_path(issue) == b"denied.bin")
        self.assertEqual(denied_record.entry_type, EntryType.UNKNOWN)
        self.assertEqual(denied_record.stat_status, StatStatus.ERROR)
        self.assertEqual(denied_issue.operation, "lstat")
        self.assertEqual(denied_issue.reason_code, "entry_stat_failed")
        self.assertEqual(denied_issue.errno, errno.EACCES)

    def test_location_identity_uses_raw_relative_bytes_not_absolute_root(self) -> None:
        raw_name = b"same-\xff-path"
        root_a = self.root / "a"
        root_b = self.root / "b"
        root_a.mkdir()
        root_b.mkdir()
        for root in (root_a, root_b):
            descriptor = os.open(
                os.fsencode(root) + b"/" + raw_name, os.O_WRONLY | os.O_CREAT, 0o600
            )
            os.close(descriptor)

        config_a = self.config(root=root_a)
        config_b = self.config(root=root_b)
        records_a, _, _ = collect(config_a)
        records_b, _, _ = collect(config_b)
        record_a = next(record for record in records_a if raw_path(record) == raw_name)
        record_b = next(record for record in records_b if raw_path(record) == raw_name)
        self.assertEqual(record_a.file_location_id, record_b.file_location_id)
        self.assertEqual(
            record_a.file_location_id,
            file_location_id("fixture-snapshot-v1", "fixture-root", raw_name),
        )
        self.assertEqual(record_a.path_bytes_b64, record_b.path_bytes_b64)

        class SchemaAdapter:
            def file_location_id(self, **kwargs: object) -> str:
                self.received = kwargs
                return "schema-owned-id"

        adapter = SchemaAdapter()
        adapted_records, _, _ = collect(
            ScanConfig(
                root=root_a,
                snapshot_id="fixture-snapshot-v1",
                logical_root_id="fixture-root",
                identity_adapter=adapter,
            )
        )
        adapted = next(record for record in adapted_records if raw_path(record) == raw_name)
        self.assertEqual(adapted.file_location_id, "schema-owned-id")
        self.assertEqual(adapter.received["relative_path_bytes"], raw_name)


if __name__ == "__main__":
    unittest.main()
