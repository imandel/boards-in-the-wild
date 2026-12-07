"""Cross-track Milestone B contract test using only the synthetic Stage 0 fixture.

This proves that the independently developed contracts agree without invoking a CAD
parser, image decoder, legacy source root, GPU, or scheduler.
"""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

from ecad_corpus.catalog import EntryType, ScanConfig, scan_batches
from ecad_corpus.execution import (
    ItemStatus,
    WorkItem,
    WorkPlan,
    WorkResult,
    complete_checkpoint,
    merge_completions,
    run_local_shard,
    stable_fingerprint,
)
from ecad_corpus.schema import (
    FileEntryType,
    FileLocation,
    FileStatFingerprint,
    StatStatus,
)

FIXTURE_ROOT = Path(__file__).parents[1] / "fixtures" / "stage0"
ENTRY_TYPE_MAP = {
    EntryType.FILE: FileEntryType.REGULAR,
    EntryType.DIRECTORY: FileEntryType.DIRECTORY,
    EntryType.SYMLINK: FileEntryType.SYMLINK,
    EntryType.OTHER: FileEntryType.OTHER,
}


def scan_fixture():
    """Return stable records from the fixture-only metadata scan."""

    config = ScanConfig(
        root=FIXTURE_ROOT,
        snapshot_id="stage0-synthetic-snapshot-v1",
        logical_root_id="stage0-fixture-root",
        batch_size=3,
    )
    records = []
    issues = []
    for batch in scan_batches(config):
        records.extend(batch.records)
        issues.extend(batch.issues)
    return records, issues


def as_schema_location(record) -> FileLocation:
    """Exercise the canonical catalog-to-schema stat/location contract."""

    assert record.stat_status.value == "ok"
    stat = FileStatFingerprint(
        stat_status=StatStatus.OK,
        size_bytes=record.size_bytes,
        mtime_ns=record.mtime_ns,
        mode=record.mode,
        uid=record.uid,
        gid=record.gid,
        inode=record.inode,
        device=record.device,
        nlink=record.nlink,
    )
    return FileLocation(
        file_location_id=record.file_location_id,
        snapshot_id=record.snapshot_id,
        logical_root_id=record.logical_root_id,
        relative_path=record.relative_path,
        path_bytes_b64=record.path_bytes_b64,
        entry_type=ENTRY_TYPE_MAP[record.entry_type],
        stat=stat,
        symlink_target=record.symlink_target,
    )


class FixturePipelineContractTest(unittest.TestCase):
    def test_fixture_scan_rows_are_schema_valid_and_repeatable(self):
        first_records, first_issues = scan_fixture()
        second_records, second_issues = scan_fixture()

        self.assertEqual(first_issues, [])
        self.assertEqual(second_issues, [])
        self.assertEqual(
            [record.to_mapping() for record in first_records],
            [record.to_mapping() for record in second_records],
        )
        self.assertTrue(first_records)

        locations = [as_schema_location(record) for record in first_records]
        self.assertEqual(
            [location.file_location_id for location in locations],
            [record.file_location_id for record in first_records],
        )
        self.assertEqual(len({location.file_location_id for location in locations}), len(locations))

        observed_paths = {location.relative_path for location in locations}
        self.assertIn("manifest.json", observed_paths)
        self.assertIn("cad/kicad_native/controller.kicad_pcb", observed_paths)
        self.assertIn("photos/mixed_bare_populated.svg", observed_paths)

    def test_fixture_plan_merges_deterministically_and_checkpoint_rerun_is_a_noop(self):
        records, issues = scan_fixture()
        self.assertEqual(issues, [])
        items = tuple(
            WorkItem(
                canonical_id=record.file_location_id,
                input_fingerprint=stable_fingerprint(
                    record.to_mapping(), domain="ecad-corpus.test.fixture-input/v1"
                ),
            )
            for record in records
        )
        plan = WorkPlan.build(
            stage_name="fixture_catalog_contract",
            implementation="synthetic_fixture",
            implementation_version="1",
            schema_version="1.0.0",
            config={"fixture_id": "stage0_synthetic_ecad_v1", "mode": "metadata_only"},
            items=reversed(items),
            tool_versions={"fixture-contract": "1"},
            shard_count=3,
        )
        rebuilt_plan = WorkPlan.build(
            stage_name="fixture_catalog_contract",
            implementation="synthetic_fixture",
            implementation_version="1",
            schema_version="1.0.0",
            config={"mode": "metadata_only", "fixture_id": "stage0_synthetic_ecad_v1"},
            items=items,
            tool_versions={"fixture-contract": "1"},
            shard_count=3,
        )
        self.assertEqual(plan.plan_fingerprint, rebuilt_plan.plan_fingerprint)

        calls: list[str] = []

        def worker(item: WorkItem) -> WorkResult:
            calls.append(item.canonical_id)
            output = hashlib.sha256(item.input_fingerprint.encode("ascii")).hexdigest()
            return WorkResult(
                canonical_id=item.canonical_id,
                status=ItemStatus.SUCCEEDED,
                output_fingerprint=output,
            )

        completions = []
        for shard_index in range(plan.shard_count):
            initial = run_local_shard(plan, shard_index, worker, max_workers=2)
            calls_after_initial = len(calls)
            repeated = run_local_shard(
                plan,
                shard_index,
                worker,
                max_workers=2,
                checkpoint=initial,
            )
            self.assertEqual(repeated.results, initial.results)
            self.assertEqual(len(calls), calls_after_initial)
            completions.append(complete_checkpoint(plan, repeated))

        merged = merge_completions(plan, reversed(completions))
        self.assertEqual(
            [result.canonical_id for result in merged.results],
            sorted(record.file_location_id for record in records),
        )
        self.assertTrue(all(result.status is ItemStatus.SUCCEEDED for result in merged.results))


if __name__ == "__main__":
    unittest.main()
