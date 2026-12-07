"""Synthetic-only end-to-end contract for the unified catalog-run plan."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from ecad_corpus.catalog import ScanConfig, scan_batches
from ecad_corpus.catalog.safety import (
    STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT,
    OperationAuthorization,
    RegisteredRoot,
    Stage1Operation,
    WriterCheckReport,
    WriterObservation,
    WriterState,
    preflight_stage1_catalog_scan,
)
from ecad_corpus.cli.catalog_plan import build_catalog_plan
from ecad_corpus.cli.config import load_config
from ecad_corpus.execution import (
    Checkpoint,
    ItemStatus,
    WorkResult,
    complete_checkpoint,
    stable_fingerprint,
)
from ecad_corpus.storage import CatalogOutputStore, CatalogScopeCheckpointStore

CONFIG_TEXT = """\
config_version = 1

[roots]
data = "./data"
artifacts = "./data/artifacts"
runs = "./data/runs"
releases = "./data/releases"
archive = "./data/archive"
tmp = "./data/tmp"

[[source_roots]]
id = "synthetic-root"
path = "./source"

[catalog]
batch_size = 1
execution_shard_count = 2

[execution]
executor = "local"
concurrency = 2
gpu_visibility = "auto"

[tools]
kicad_cli = "kicad-cli"
"""


class CatalogRunPlanExecutionIntegrationTest(unittest.TestCase):
    """Every filesystem action is confined to this test's TemporaryDirectory."""

    def test_acknowledged_plan_drives_safety_scanning_checkpoints_storage_and_noop_rerun(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = workspace / "source"
            output = workspace / "output"
            source.mkdir()
            output.mkdir()
            (source / "alpha").mkdir()
            (source / "alpha" / "board.unknown").write_bytes(b"synthetic alpha")
            (source / "top-level.mystery").write_bytes(b"synthetic root entry")
            raw_source = os.fsencode(source)
            raw_non_utf8_directory = b"bad-\xff-scope"
            os.mkdir(raw_source + b"/" + raw_non_utf8_directory)
            descriptor = os.open(
                raw_source + b"/" + raw_non_utf8_directory + b"/inside.bin",
                os.O_CREAT | os.O_WRONLY,
                0o600,
            )
            os.close(descriptor)

            config_path = workspace / "config.toml"
            config_path.write_text(CONFIG_TEXT, encoding="utf-8")
            config = load_config(config_path)
            plan = build_catalog_plan(
                config,
                root=source,
                snapshot_id="synthetic-snapshot-v1",
                logical_root_id="synthetic-root",
                acknowledge_root_enumeration=True,
                config_path=config_path,
            )
            self.assertEqual(plan.execution_shard_count, 2)
            self.assertEqual(
                {assignment.catalog_shard.shard_id for assignment in plan.scope_assignments},
                {shard.shard_id for shard in plan.catalog_shard_plan.shards},
            )
            self.assertTrue(all(plan.assignments_for_execution_shard(index) for index in range(2)))
            self.assertNotIn(str(source), plan.to_json())
            self.assertNotIn(str(config_path), plan.to_json())

            observed_at = datetime.now(UTC)
            preflight = preflight_stage1_catalog_scan(
                source_roots=(RegisteredRoot("synthetic-root", source),),
                output_root=output,
                authorization=OperationAuthorization(
                    operation=Stage1Operation.CATALOG_SCAN,
                    acknowledgement=STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT,
                    authorization_reference="synthetic-unified-run-plan-test",
                ),
                writer_report=WriterCheckReport(
                    observed_at=observed_at,
                    observations=(
                        WriterObservation(
                            logical_root_id="synthetic-root",
                            state=WriterState.WRITER_FREE,
                            probe_name="synthetic-owned-tree",
                            evidence="this temporary directory is owned by this test",
                            observed_at=observed_at,
                        ),
                    ),
                ),
                checked_at=observed_at,
            )
            self.assertTrue(preflight.writer_assessment.permitted)

            checkpoint_store = CatalogScopeCheckpointStore(output / "checkpoints", plan)
            output_store = CatalogOutputStore(output / "storage", plan)
            scan_config = ScanConfig(
                root=source,
                snapshot_id=plan.snapshot_id,
                logical_root_id=plan.logical_root_id,
                batch_size=plan.settings.batch_size,
            )

            scan_calls = 0

            def execute_or_read_promoted_shards() -> tuple[object, int]:
                nonlocal scan_calls
                completed = 0
                for execution_index in range(plan.execution_shard_count):
                    final = output_store.shards_directory / f"{execution_index:05d}"
                    if final.exists():
                        output_store.read_shard(execution_index)
                        continue
                    records = []
                    issues = []
                    results = []
                    for assignment in plan.assignments_for_execution_shard(execution_index):
                        for batch in scan_batches(
                            scan_config,
                            shard=assignment.catalog_shard,
                            checkpoint_reader=checkpoint_store,
                        ):
                            scan_calls += 1
                            records.extend(batch.records)
                            issues.extend(batch.issues)
                            if batch.checkpoint is not None:
                                checkpoint_store.record(batch.checkpoint)
                        results.append(
                            WorkResult(
                                canonical_id=assignment.work_item.canonical_id,
                                status=ItemStatus.SUCCEEDED,
                                output_fingerprint=stable_fingerprint(
                                    {
                                        "catalog_shard_id": assignment.catalog_shard.shard_id,
                                        "input_fingerprint": assignment.work_item.input_fingerprint,
                                    },
                                    domain="ecad-corpus.test.catalog-scope-output/v1",
                                ),
                            )
                        )
                    completion = complete_checkpoint(
                        plan.work_plan,
                        Checkpoint(
                            plan_fingerprint=plan.plan_fingerprint,
                            shard_index=execution_index,
                            results=tuple(results),
                        ),
                    )
                    output_store.write_shard(completion, records=records, issues=issues)
                    completed += 1
                return output_store.merge(), completed

            first_merged, first_completed = execute_or_read_promoted_shards()
            self.assertEqual(first_completed, plan.execution_shard_count)
            self.assertGreater(scan_calls, 0)
            self.assertTrue(
                all(
                    result.status is ItemStatus.SUCCEEDED
                    for result in first_merged.completion.results
                )
            )
            self.assertEqual(
                [record["file_location_id"] for record in first_merged.records],
                sorted(record["file_location_id"] for record in first_merged.records),
            )

            non_utf8_checkpoint = next(
                path
                for path in checkpoint_store.root.iterdir()
                if "bad-%FF-scope" in path.read_text(encoding="utf-8")
            )
            checkpoint_payload = non_utf8_checkpoint.read_text(encoding="utf-8")
            self.assertIn("bad-%FF-scope", checkpoint_payload)
            self.assertIn("YmFkLf8tc2NvcGU=", checkpoint_payload)

            # A plan-bound scope checkpoint suppresses re-traversal before storage's
            # promoted-shard no-op shortcut is even consulted.
            for assignment in plan.scope_assignments:
                self.assertEqual(
                    list(
                        scan_batches(
                            scan_config,
                            shard=assignment.catalog_shard,
                            checkpoint_reader=checkpoint_store,
                        )
                    ),
                    [],
                )

            canonical_plan_manifest = (output_store.stage_directory / "plan.json").read_text(
                encoding="utf-8"
            )
            promoted_manifest = (output_store.merged_directory / "success.json").read_text(
                encoding="utf-8"
            )
            self.assertNotIn(str(source), canonical_plan_manifest)
            self.assertNotIn(str(config_path), canonical_plan_manifest)
            self.assertNotIn(str(source), promoted_manifest)
            self.assertIn('"canonical":true', canonical_plan_manifest)
            self.assertTrue((output_store.merged_directory / "records.parquet").is_file())
            for artifact in output_store.stage_directory.rglob("*.parquet"):
                self.assertNotIn(os.fsencode(source), artifact.read_bytes())

            calls_before_rerun = scan_calls
            second_merged, second_completed = execute_or_read_promoted_shards()
            self.assertEqual(second_completed, 0)
            self.assertEqual(scan_calls, calls_before_rerun)
            self.assertEqual(second_merged.success_manifest, first_merged.success_manifest)
            self.assertEqual(second_merged.records, first_merged.records)
            self.assertEqual(second_merged.issues, first_merged.issues)


if __name__ == "__main__":
    unittest.main()
