"""Cross-track planning-gate checks confined to a generated synthetic tree."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from ecad_corpus.catalog import ScanConfig
from ecad_corpus.catalog.benchmark import (
    BenchmarkConfig,
    SyntheticTreeSpec,
    execute_benchmark,
    generate_synthetic_tree,
    plan_benchmark,
)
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


class CatalogPlanningGateIntegrationTest(unittest.TestCase):
    def test_fixture_plan_safety_and_benchmark_share_the_same_catalog_shards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = workspace / "source"
            output = workspace / "output"
            output.mkdir()
            generate_synthetic_tree(
                source,
                SyntheticTreeSpec(
                    seed=11,
                    directory_count=2,
                    files_per_directory=2,
                    root_file_count=1,
                    file_size_bytes=8,
                ),
            )
            config = {
                "catalog": {"batch_size": 2},
            }
            catalog_plan = build_catalog_plan(
                config,
                root=source,
                snapshot_id="fixture-snapshot-v1",
                logical_root_id="fixture-root",
                acknowledge_root_enumeration=True,
            )
            canonical_json = catalog_plan.to_json()
            self.assertNotIn(str(source), canonical_json)
            self.assertNotIn(str(output), canonical_json)
            self.assertEqual(
                catalog_plan.work_plan.plan_fingerprint,
                catalog_plan.plan_fingerprint,
            )

            observed_at = datetime.now(UTC)
            preflight = preflight_stage1_catalog_scan(
                source_roots=(RegisteredRoot("fixture-root", source),),
                output_root=output,
                authorization=OperationAuthorization(
                    operation=Stage1Operation.CATALOG_SCAN,
                    acknowledgement=STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT,
                    authorization_reference="synthetic-integration-test",
                ),
                writer_report=WriterCheckReport(
                    observed_at=observed_at,
                    observations=(
                        WriterObservation(
                            logical_root_id="fixture-root",
                            state=WriterState.WRITER_FREE,
                            probe_name="synthetic-test-probe",
                            evidence="temporary tree is owned exclusively by this test",
                            observed_at=observed_at,
                        ),
                    ),
                ),
                checked_at=observed_at,
            )
            self.assertTrue(preflight.writer_assessment.permitted)

            benchmark_plan = plan_benchmark(
                ScanConfig(
                    root=source,
                    snapshot_id="fixture-snapshot-v1",
                    logical_root_id="fixture-root",
                    batch_size=2,
                ),
                benchmark_config=BenchmarkConfig(
                    concurrency=2,
                    repetitions=1,
                    batch_size=2,
                ),
                catalog_run_plan=catalog_plan,
                acknowledge_root_enumeration=True,
            )
            self.assertEqual(benchmark_plan.catalog_run_plan, catalog_plan)
            self.assertEqual(
                catalog_plan.catalog_shard_plan.shards,
                benchmark_plan.shard_plan.shards,
            )
            benchmark_result = execute_benchmark(benchmark_plan, acknowledge=True)
            self.assertEqual(benchmark_result.measured_runs[0].issues, 0)
            self.assertGreater(benchmark_result.measured_runs[0].entries, 0)


if __name__ == "__main__":
    unittest.main()
