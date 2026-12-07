"""Fixture-only tests for the traversal benchmark harness."""

from __future__ import annotations

import errno
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ecad_corpus.catalog import ScanConfig
from ecad_corpus.catalog import scanner as scanner_module
from ecad_corpus.catalog.benchmark import (
    BenchmarkAcknowledgementError,
    BenchmarkConfig,
    SyntheticTreeSpec,
    execute_benchmark,
    extrapolate_benchmark,
    generate_synthetic_tree,
    plan_benchmark,
)


class BenchmarkHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def scan_config(self, root: Path, *, batch_size: int = 2) -> ScanConfig:
        return ScanConfig(
            root=root,
            snapshot_id="benchmark-fixture-v1",
            logical_root_id="synthetic-root",
            batch_size=batch_size,
        )

    def test_synthetic_generation_and_plan_are_deterministic(self) -> None:
        spec = SyntheticTreeSpec(
            seed=17,
            directory_count=2,
            files_per_directory=2,
            root_file_count=1,
            file_size_bytes=11,
            include_hidden=True,
            include_unknown=True,
        )
        first = generate_synthetic_tree(self.base / "first", spec)
        second = generate_synthetic_tree(self.base / "second", spec)
        self.assertEqual(first.canonical_mapping(), second.canonical_mapping())
        first_bytes = {path: (self.base / "first" / path).read_bytes() for path in first.file_paths}
        second_bytes = {
            path: (self.base / "second" / path).read_bytes() for path in second.file_paths
        }
        self.assertEqual(first_bytes, second_bytes)

        first_plan = plan_benchmark(
            self.scan_config(self.base / "first"),
            benchmark_config=BenchmarkConfig(concurrency=2, batch_size=2),
            acknowledge_root_enumeration=True,
        )
        second_plan = plan_benchmark(
            self.scan_config(self.base / "second"),
            benchmark_config=BenchmarkConfig(concurrency=2, batch_size=2),
            acknowledge_root_enumeration=True,
        )
        self.assertEqual(first_plan.plan_id, second_plan.plan_id)
        self.assertEqual(first_plan.canonical_mapping(), second_plan.canonical_mapping())
        self.assertEqual(
            first_plan.catalog_run_plan.canonical_mapping(),
            second_plan.catalog_run_plan.canonical_mapping(),
        )
        self.assertNotIn(str(self.base / "first"), str(first_plan.canonical_mapping()))

    def test_refuses_planning_and_execution_without_acknowledgement(self) -> None:
        generate_synthetic_tree(
            self.base / "tree",
            SyntheticTreeSpec(directory_count=1, files_per_directory=1),
        )
        scan_config = self.scan_config(self.base / "tree")
        with patch("ecad_corpus.catalog.benchmark.plan_catalog_run") as planner:
            with self.assertRaises(BenchmarkAcknowledgementError):
                plan_benchmark(scan_config)
        planner.assert_not_called()

        plan = plan_benchmark(scan_config, acknowledge_root_enumeration=True)
        with patch("ecad_corpus.catalog.benchmark.scan_batches") as scan:
            with self.assertRaises(BenchmarkAcknowledgementError):
                execute_benchmark(plan)
        scan.assert_not_called()

    def test_metric_accounting_warmups_repetitions_and_concurrency_bound(self) -> None:
        manifest = generate_synthetic_tree(
            self.base / "tree",
            SyntheticTreeSpec(
                seed=4,
                directory_count=3,
                files_per_directory=2,
                root_file_count=2,
                file_size_bytes=10,
                include_hidden=True,
            ),
        )
        plan = plan_benchmark(
            self.scan_config(self.base / "tree"),
            benchmark_config=BenchmarkConfig(
                concurrency=2, warmup_runs=1, repetitions=2, batch_size=2
            ),
            acknowledge_root_enumeration=True,
        )
        result = execute_benchmark(plan, acknowledge=True)
        self.assertEqual(len(result.warmup_runs), 1)
        self.assertEqual(len(result.measured_runs), 2)
        for metrics in (*result.warmup_runs, *result.measured_runs):
            self.assertEqual(
                metrics.entries, len(manifest.directory_paths) + len(manifest.file_paths)
            )
            self.assertEqual(metrics.directories, len(manifest.directory_paths))
            self.assertEqual(metrics.files, len(manifest.file_paths))
            self.assertEqual(metrics.bytes, manifest.represented_bytes)
            self.assertEqual(metrics.issues, 0)
            self.assertEqual(metrics.stat_failures, 0)
            self.assertEqual(metrics.concurrency, 2)
            self.assertLessEqual(metrics.max_active_shards, 2)
            self.assertEqual(metrics.shard_count, 4)
            self.assertGreaterEqual(metrics.elapsed_seconds, 0)

    def test_issue_and_stat_failure_are_preserved(self) -> None:
        root = self.base / "tree"
        generate_synthetic_tree(
            root,
            SyntheticTreeSpec(directory_count=1, files_per_directory=1, root_file_count=1),
        )
        plan = plan_benchmark(
            self.scan_config(root),
            acknowledge_root_enumeration=True,
        )
        original_lstat_at = scanner_module._lstat_at

        def denied_lstat(directory_fd: int, name: bytes):
            if name == b"root-file-0000.mystery":
                raise PermissionError(errno.EACCES, "fixture permission denial", name)
            return original_lstat_at(directory_fd, name)

        with patch.object(scanner_module, "_lstat_at", side_effect=denied_lstat):
            result = execute_benchmark(plan, acknowledge=True)
        metrics = result.measured_runs[0]
        self.assertEqual(metrics.stat_failures, 1)
        self.assertEqual(metrics.issues, 1)
        self.assertEqual(metrics.issue_records[0]["reason_code"], "entry_stat_failed")

    def test_machine_schema_is_stable_and_extrapolation_is_explicit(self) -> None:
        spec = SyntheticTreeSpec(directory_count=1, files_per_directory=1, root_file_count=1)
        generate_synthetic_tree(self.base / "tree", spec)
        plan = plan_benchmark(
            self.scan_config(self.base / "tree"),
            benchmark_config=BenchmarkConfig(repetitions=1),
            acknowledge_root_enumeration=True,
        )
        first = execute_benchmark(plan, acknowledge=True).to_mapping()
        time.sleep(0.001)
        second_result = execute_benchmark(plan, acknowledge=True)
        second = second_result.to_mapping()

        self.assertEqual(first.keys(), second.keys())
        self.assertEqual(first["plan"], second["plan"])
        self.assertEqual(first["configuration"], second["configuration"])
        self.assertEqual(first["measured_runs"][0].keys(), second["measured_runs"][0].keys())
        self.assertEqual(
            first["measured_runs"][0]["rates"].keys(), second["measured_runs"][0]["rates"].keys()
        )
        estimate = extrapolate_benchmark(second_result, target_entries=100)
        self.assertEqual(estimate["basis"], "entries")
        self.assertIn("assumptions", estimate)
        self.assertIn("not a production ETA", estimate["warning"])
        with self.assertRaises(ValueError):
            extrapolate_benchmark(second_result)


if __name__ == "__main__":
    unittest.main()
