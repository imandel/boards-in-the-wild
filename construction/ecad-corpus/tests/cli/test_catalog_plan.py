"""Focused safety and determinism tests for the catalog planning CLI."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ecad_corpus.cli.catalog_plan import build_catalog_plan, render_catalog_plan_json
from ecad_corpus.cli.config import load_config
from ecad_corpus.cli.main import main

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "stage0"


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
id = "registered-but-not-selected"
path = "/never/probe/this/source"

[catalog]
batch_size = 17

[execution]
executor = "local"
concurrency = 1
gpu_visibility = "auto"

[tools]
kicad_cli = "kicad-cli"
"""


class CatalogPlanCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temporary_directory.name) / "config.toml"
        self.config_path.write_text(CONFIG_TEXT, encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_config_validation_does_not_probe_configured_roots(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch("os.scandir", side_effect=AssertionError("validation probed a root")),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            status = main(["config", "validate", str(self.config_path)])
        self.assertEqual(status, 0)
        self.assertIn("Configuration is valid", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")

    def test_acknowledgement_refusal_does_not_enumerate_root(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch("ecad_corpus.cli.catalog_plan.plan_catalog_run") as build,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            status = main(
                [
                    "catalog",
                    "plan",
                    "--config",
                    str(self.config_path),
                    "--root",
                    str(FIXTURE_ROOT),
                    "--snapshot-id",
                    "fixture-snapshot-v1",
                    "--logical-root-id",
                    "fixture-root",
                ]
            )
        self.assertEqual(status, 2)
        build.assert_not_called()
        self.assertIn("--acknowledge-root-enumeration", stderr.getvalue())
        self.assertIn("no source root was accessed", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_fixture_plan_is_machine_readable_and_contains_contracts(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = main(
                [
                    "catalog",
                    "plan",
                    "--config",
                    str(self.config_path),
                    "--root",
                    str(FIXTURE_ROOT),
                    "--snapshot-id",
                    "fixture-snapshot-v1",
                    "--logical-root-id",
                    "fixture-root",
                    "--acknowledge-root-enumeration",
                ]
            )
        self.assertEqual(status, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["snapshot_id"], "fixture-snapshot-v1")
        self.assertEqual(payload["logical_root_id"], "fixture-root")
        self.assertGreaterEqual(len(payload["catalog_shard_plan"]["shards"]), 1)
        self.assertEqual(payload["stage_name"], "catalog")
        self.assertEqual(payload["implementation"], "portable_metadata_scanner")
        self.assertEqual(payload["work_plan"]["plan_fingerprint"], payload["plan_fingerprint"])
        self.assertTrue(
            all(uri.startswith("configured://") for uri in payload["output_uri_templates"].values())
        )
        self.assertIn("{catalog_shard_id}", payload["output_uri_templates"]["file_locations"])
        self.assertIn(
            "{checkpoint_key}", payload["output_uri_templates"]["catalog_scope_checkpoint"]
        )
        self.assertEqual(
            {
                assignment["catalog_shard"]["shard_id"]
                for assignment in payload["catalog_scope_assignments"]
            },
            {shard["shard_id"] for shard in payload["catalog_shard_plan"]["shards"]},
        )

    def test_json_is_deterministic_and_root_free(self) -> None:
        config = load_config(self.config_path)
        first = build_catalog_plan(
            config,
            root=FIXTURE_ROOT,
            snapshot_id="fixture-snapshot-v1",
            logical_root_id="fixture-root",
            acknowledge_root_enumeration=True,
            config_path=self.config_path,
        )
        second = build_catalog_plan(
            config,
            root=FIXTURE_ROOT,
            snapshot_id="fixture-snapshot-v1",
            logical_root_id="fixture-root",
            acknowledge_root_enumeration=True,
            config_path=self.config_path,
        )
        first_json = first.to_json()
        self.assertEqual(first_json, second.to_json())
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertNotIn(str(FIXTURE_ROOT), first_json)
        self.assertNotIn(str(self.config_path), first_json)
        self.assertIn(
            str(FIXTURE_ROOT),
            render_catalog_plan_json(
                first,
                runtime={"source_root": str(FIXTURE_ROOT), "config_path": str(self.config_path)},
            ),
        )

    def test_planning_metadata_issues_fail_instead_of_emitting_promotable_plan(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        missing_root = Path(self.temporary_directory.name) / "missing-root"
        with (
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            status = main(
                [
                    "catalog",
                    "plan",
                    "--config",
                    str(self.config_path),
                    "--root",
                    str(missing_root),
                    "--snapshot-id",
                    "fixture-snapshot-v1",
                    "--logical-root-id",
                    "fixture-root",
                    "--acknowledge-root-enumeration",
                ]
            )
        self.assertEqual(status, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("root_stat_failed", stderr.getvalue())

    def test_bare_catalog_command_remains_refused(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = main(["catalog"])
        self.assertEqual(status, 2)
        self.assertIn("complete explicit subcommand", stderr.getvalue())

    def test_text_output_is_concise_and_labels_runtime_path(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = main(
                [
                    "catalog",
                    "plan",
                    "--config",
                    str(self.config_path),
                    "--root",
                    str(FIXTURE_ROOT),
                    "--snapshot-id",
                    "fixture-snapshot-v1",
                    "--logical-root-id",
                    "fixture-root",
                    "--acknowledge-root-enumeration",
                    "--format",
                    "text",
                ]
            )
        self.assertEqual(status, 0)
        text = stdout.getvalue()
        self.assertIn("Catalog run plan (read-only metadata enumeration)", text)
        self.assertIn("runtime-only (noncanonical) source root:", text)
        self.assertIn(str(FIXTURE_ROOT), text)


if __name__ == "__main__":
    unittest.main()
