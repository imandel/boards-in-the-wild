"""Synthetic end-to-end test for the committed Stage 1 catalog runner."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from ecad_corpus.catalog.run_plan import CatalogRunSettings
from ecad_corpus.catalog.runner import CatalogImportRoot, run_catalog_import

NOW = datetime(2026, 7, 10, 12, 0, tzinfo=UTC)


class CatalogRunnerIntegrationTest(unittest.TestCase):
    def test_runner_promotes_parquet_and_identical_rerun_skips_scanning(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            source = workspace / "source"
            output = workspace / "output"
            run = workspace / "run"
            source.mkdir()
            output.mkdir()
            (source / "alpha").mkdir()
            (source / "alpha" / "board.unknown").write_bytes(b"fixture")
            (source / "top-level.bin").write_bytes(b"fixture")
            kwargs = {
                "roots": (CatalogImportRoot("fixture-root", source),),
                "output_root": output,
                "run_root": run,
                "snapshot_id": "fixture-snapshot-v1",
                "settings": CatalogRunSettings(batch_size=1, execution_shard_count=2),
                "writer_attestation": "temporary source is owned exclusively by this test",
                "authorization_reference": "synthetic-runner-test",
                "drift_sample_size": 8,
                "progress": lambda message: None,
                "now": lambda: NOW,
            }

            first = run_catalog_import(**kwargs)
            self.assertTrue(first.successful)
            self.assertEqual(first.roots[0].record_count, 3)
            self.assertEqual(first.roots[0].issue_count, 0)
            self.assertTrue(first.roots[0].drift_clean)
            self.assertTrue(first.run_manifest.is_file())
            parquet_files = tuple(output.rglob("*.parquet"))
            self.assertTrue(parquet_files)

            with patch(
                "ecad_corpus.catalog.runner.scan_batches",
                side_effect=AssertionError("promoted rerun rescanned source"),
            ):
                second = run_catalog_import(**kwargs)
            self.assertTrue(second.successful)
            self.assertEqual(second.roots[0].record_count, first.roots[0].record_count)


if __name__ == "__main__":
    unittest.main()
