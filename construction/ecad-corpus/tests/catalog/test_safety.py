"""Synthetic-only contracts for Stage 1 catalog safety preflight."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from ecad_corpus.catalog import ScanConfig, scan_batches
from ecad_corpus.catalog import safety as safety_module
from ecad_corpus.catalog.safety import (
    STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT,
    CatalogSafetyPreflightError,
    OperationAuthorization,
    RegisteredRoot,
    SafetyFailureCode,
    Stage1Operation,
    StatDriftStatus,
    StatDriftTarget,
    UnknownWriterPolicy,
    WriterCheckReport,
    WriterObservation,
    WriterState,
    baseline_from_catalog_record,
    begin_scan_window,
    capture_stat_drift_baselines,
    collect_writer_report,
    compare_stat_drift,
    evaluate_writer_policy,
    finish_scan_window,
    preflight_stage1_catalog_scan,
    select_stat_drift_sample,
    validate_registered_roots,
)

NOW = datetime(2026, 7, 10, 12, 0, tzinfo=UTC)


class CatalogSafetyFixtureTests(unittest.TestCase):
    """All filesystem interactions in this class are confined to a TemporaryDirectory."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary_directory.name)
        self.source_a = self.workspace / "source-a"
        self.source_b = self.workspace / "source-b"
        self.output = self.workspace / "output"
        self.source_a.mkdir()
        self.source_b.mkdir()
        self.output.mkdir()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def roots(self):
        return (RegisteredRoot("source_a", self.source_a),)

    def root_validation(self):
        return validate_registered_roots(self.roots(), self.output)

    def authorization(self) -> OperationAuthorization:
        return OperationAuthorization(
            operation=Stage1Operation.CATALOG_SCAN,
            acknowledgement=STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT,
            authorization_reference="fixture-approval-001",
        )

    def writer_report(self, state: WriterState = WriterState.WRITER_FREE) -> WriterCheckReport:
        return WriterCheckReport(
            observed_at=NOW,
            observations=(
                WriterObservation(
                    logical_root_id="source_a",
                    state=state,
                    probe_name="fixture-writer-probe",
                    evidence="fixture probe completed for the temporary tree",
                    observed_at=NOW,
                ),
            ),
        )

    def passing_preflight(self):
        return preflight_stage1_catalog_scan(
            source_roots=self.roots(),
            output_root=self.output,
            authorization=self.authorization(),
            writer_report=self.writer_report(),
            checked_at=NOW,
        )

    @staticmethod
    def failure_codes(error: CatalogSafetyPreflightError) -> set[SafetyFailureCode]:
        return {failure.code for failure in error.failures}

    def test_safe_disjoint_roots_preserve_absolute_paths_only_as_runtime_provenance(self) -> None:
        validation = self.root_validation()

        self.assertEqual(validation.source_roots[0].logical_root_id, "source_a")
        self.assertEqual(validation.source_roots[0].runtime_path, str(self.source_a))
        self.assertEqual(validation.output_root.runtime_path, str(self.output))
        runtime_report = validation.runtime_provenance_mapping()
        self.assertEqual(runtime_report["source_roots"][0]["runtime_path"], str(self.source_a))

        preflight = self.passing_preflight()
        window = begin_scan_window(preflight, scan_started_at=NOW + timedelta(seconds=1))
        finished = finish_scan_window(window, scan_finished_at=NOW + timedelta(seconds=2))
        self.assertEqual(finished.logical_root_ids, ("source_a",))
        self.assertEqual(finished.scan_finished_at, NOW + timedelta(seconds=2))
        # Scan-window metadata is portable provenance and never contains a runtime root.
        self.assertNotIn(str(self.workspace), repr(finished.to_mapping()))

    def test_root_validation_refuses_non_directory_symlink_and_empty_registration(self) -> None:
        not_a_directory = self.workspace / "not-a-directory"
        not_a_directory.write_text("synthetic")
        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            validate_registered_roots((RegisteredRoot("source_a", not_a_directory),), self.output)
        self.assertIn(SafetyFailureCode.ROOT_NOT_DIRECTORY, self.failure_codes(caught.exception))

        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            validate_registered_roots((), self.output)
        self.assertIn(
            SafetyFailureCode.NO_REGISTERED_SOURCE_ROOTS, self.failure_codes(caught.exception)
        )

        if not hasattr(os, "symlink"):
            self.skipTest("symlink support is required for the symlink-root assertion")
        source_link = self.workspace / "source-link"
        os.symlink(self.source_a, source_link)
        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            validate_registered_roots((RegisteredRoot("source_a", source_link),), self.output)
        self.assertIn(SafetyFailureCode.ROOT_IS_SYMLINK, self.failure_codes(caught.exception))
        refusal = caught.exception.to_mapping()
        self.assertEqual(refusal["status"], "refused")
        self.assertEqual(refusal["failures"][0]["code"], SafetyFailureCode.ROOT_IS_SYMLINK.value)
        self.assertTrue(refusal["failures"][0]["remediation"])

    def test_root_validation_refuses_overlapping_source_and_output_boundaries(self) -> None:
        nested_source = self.source_a / "nested-source"
        nested_source.mkdir()
        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            validate_registered_roots(
                (
                    RegisteredRoot("source_a", self.source_a),
                    RegisteredRoot("source_b", nested_source),
                ),
                self.output,
            )
        self.assertIn(
            SafetyFailureCode.REGISTERED_ROOTS_OVERLAP, self.failure_codes(caught.exception)
        )

        nested_output = self.source_a / "catalog-output"
        nested_output.mkdir()
        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            validate_registered_roots(self.roots(), nested_output)
        self.assertIn(SafetyFailureCode.SOURCE_OUTPUT_OVERLAP, self.failure_codes(caught.exception))

    def test_authorization_refusal_happens_before_any_root_validation(self) -> None:
        with patch.object(safety_module, "validate_registered_roots") as validate_roots:
            with self.assertRaises(CatalogSafetyPreflightError) as caught:
                preflight_stage1_catalog_scan(
                    source_roots=self.roots(),
                    output_root=self.output,
                    authorization=None,
                    writer_report=self.writer_report(),
                    checked_at=NOW,
                )
        validate_roots.assert_not_called()
        self.assertIn(SafetyFailureCode.AUTHORIZATION_MISSING, self.failure_codes(caught.exception))

        invalid = OperationAuthorization(
            operation=Stage1Operation.CATALOG_SCAN,
            acknowledgement="yes",
            authorization_reference="fixture-approval-001",
        )
        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            preflight_stage1_catalog_scan(
                source_roots=self.roots(),
                output_root=self.output,
                authorization=invalid,
                writer_report=self.writer_report(),
                checked_at=NOW,
            )
        self.assertIn(
            SafetyFailureCode.AUTHORIZATION_ACKNOWLEDGEMENT_INVALID,
            self.failure_codes(caught.exception),
        )

    def test_writer_unknown_is_policy_controlled_and_never_writer_free_without_evidence(
        self,
    ) -> None:
        validation = self.root_validation()
        unknown = WriterCheckReport(observed_at=NOW, observations=())
        self.assertEqual(unknown.state_for("source_a"), WriterState.UNKNOWN)

        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            preflight_stage1_catalog_scan(
                source_roots=self.roots(),
                output_root=self.output,
                authorization=self.authorization(),
                writer_report=unknown,
                checked_at=NOW,
            )
        self.assertIn(SafetyFailureCode.WRITER_STATE_UNKNOWN, self.failure_codes(caught.exception))

        assessment = evaluate_writer_policy(
            unknown,
            validation.source_roots,
            policy=UnknownWriterPolicy.ALLOW,
        )
        self.assertTrue(assessment.permitted)
        self.assertEqual(assessment.roots[0].state, WriterState.UNKNOWN)
        self.assertNotEqual(assessment.roots[0].state, WriterState.WRITER_FREE)

        allowed_preflight = preflight_stage1_catalog_scan(
            source_roots=self.roots(),
            output_root=self.output,
            authorization=self.authorization(),
            writer_report=unknown,
            unknown_writer_policy=UnknownWriterPolicy.ALLOW,
            checked_at=NOW,
        )
        self.assertEqual(allowed_preflight.writer_assessment.roots[0].state, WriterState.UNKNOWN)

        with self.assertRaisesRegex(ValueError, "evidence"):
            WriterObservation(
                logical_root_id="source_a",
                state=WriterState.WRITER_FREE,
                probe_name="fixture-writer-probe",
                evidence="",
                observed_at=NOW,
            )

    def test_writer_evidence_must_be_fresh_and_internally_time_consistent(self) -> None:
        stale = WriterCheckReport(
            observed_at=NOW - timedelta(minutes=10),
            observations=(
                WriterObservation(
                    logical_root_id="source_a",
                    state=WriterState.WRITER_FREE,
                    probe_name="fixture-writer-probe",
                    evidence="stale fixture evidence",
                    observed_at=NOW - timedelta(minutes=10),
                ),
            ),
        )
        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            preflight_stage1_catalog_scan(
                source_roots=self.roots(),
                output_root=self.output,
                authorization=self.authorization(),
                writer_report=stale,
                checked_at=NOW,
                max_writer_report_age_seconds=60,
            )
        self.assertIn(
            SafetyFailureCode.WRITER_REPORT_STALE,
            self.failure_codes(caught.exception),
        )

        future = WriterCheckReport(
            observed_at=NOW + timedelta(seconds=1),
            observations=(),
        )
        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            preflight_stage1_catalog_scan(
                source_roots=self.roots(),
                output_root=self.output,
                authorization=self.authorization(),
                writer_report=future,
                unknown_writer_policy=UnknownWriterPolicy.ALLOW,
                checked_at=NOW,
            )
        self.assertIn(
            SafetyFailureCode.WRITER_REPORT_FROM_FUTURE,
            self.failure_codes(caught.exception),
        )

        with self.assertRaisesRegex(ValueError, "postdate"):
            WriterCheckReport(
                observed_at=NOW,
                observations=(
                    WriterObservation(
                        logical_root_id="source_a",
                        state=WriterState.UNKNOWN,
                        probe_name="fixture-writer-probe",
                        evidence="future child observation",
                        observed_at=NOW + timedelta(seconds=1),
                    ),
                ),
            )

    def test_positive_writer_evidence_refuses_even_when_unknowns_are_allowed(self) -> None:
        with self.assertRaises(CatalogSafetyPreflightError) as caught:
            preflight_stage1_catalog_scan(
                source_roots=self.roots(),
                output_root=self.output,
                authorization=self.authorization(),
                writer_report=self.writer_report(WriterState.WRITERS_PRESENT),
                unknown_writer_policy=UnknownWriterPolicy.ALLOW,
                checked_at=NOW,
            )
        self.assertIn(SafetyFailureCode.WRITERS_PRESENT, self.failure_codes(caught.exception))

    def test_environment_specific_probe_interface_only_receives_validated_roots(self) -> None:
        class FixtureProbe:
            def __init__(self) -> None:
                self.observed_paths: list[str] = []

            def observe(self, root):
                self.observed_paths.append(root.runtime_path)
                return WriterObservation(
                    logical_root_id=root.logical_root_id,
                    state=WriterState.WRITER_FREE,
                    probe_name="fixture-adapter",
                    evidence="external fixture adapter found no writer",
                    observed_at=NOW,
                )

        validation = self.root_validation()
        probe = FixtureProbe()
        report = collect_writer_report(validation.source_roots, (probe,), observed_at=NOW)
        self.assertEqual(probe.observed_paths, [str(self.source_a)])
        self.assertEqual(report.state_for("source_a"), WriterState.WRITER_FREE)
        self.assertEqual(report.to_mapping()["observations"][0]["probe_name"], "fixture-adapter")

    def test_stat_drift_sampling_is_order_independent_and_uses_only_relative_targets(self) -> None:
        names = ("alpha.bin", "nested/beta.bin", "gamma.bin", "delta.bin")
        for index, name in enumerate(names):
            path = self.source_a / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"fixture-{index}".encode("ascii"))
        targets = tuple(StatDriftTarget("source_a", name.encode("ascii")) for name in names)
        baselines = capture_stat_drift_baselines(self.root_validation(), targets)

        first = select_stat_drift_sample(
            baselines,
            sample_size=3,
            sampling_seed=b"synthetic-sampling-seed",
        )
        second = select_stat_drift_sample(
            reversed(baselines),
            sample_size=3,
            sampling_seed=b"synthetic-sampling-seed",
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first.entries), 3)
        self.assertNotIn(str(self.workspace), repr(first.to_mapping()))
        self.assertTrue(
            all(
                entry.target.relative_path_bytes in {name.encode("ascii") for name in names}
                for entry in first.entries
            )
        )

    def test_changed_deleted_and_replaced_stat_entries_are_distinguished(self) -> None:
        changed = self.source_a / "changed.bin"
        deleted = self.source_a / "deleted.bin"
        replaced = self.source_a / "replaced.bin"
        changed.write_bytes(b"before")
        deleted.write_bytes(b"before")
        replaced.write_bytes(b"before")
        targets = (
            StatDriftTarget("source_a", b"changed.bin"),
            StatDriftTarget("source_a", b"deleted.bin"),
            StatDriftTarget("source_a", b"replaced.bin"),
        )
        baselines = capture_stat_drift_baselines(self.root_validation(), targets)
        sample = select_stat_drift_sample(baselines, sample_size=3, sampling_seed=b"all-targets")

        changed.write_bytes(b"changed-with-a-different-size")
        deleted.unlink()
        replacement = self.source_a / "replacement-staging.bin"
        replacement.write_bytes(b"replacement")
        os.replace(replacement, replaced)

        report = compare_stat_drift(sample, self.root_validation())
        by_path = {result.target.relative_path_bytes: result for result in report.results}
        self.assertEqual(by_path[b"changed.bin"].status, StatDriftStatus.CHANGED)
        self.assertEqual(by_path[b"deleted.bin"].status, StatDriftStatus.DELETED)
        self.assertEqual(by_path[b"replaced.bin"].status, StatDriftStatus.REPLACED)
        self.assertFalse(report.clean)

    def test_catalog_record_baseline_seam_and_drift_check_never_open_file_contents(self) -> None:
        path = self.source_a / "metadata-only.bin"
        path.write_bytes(b"synthetic content must not be read")
        config = ScanConfig(
            root=self.source_a,
            snapshot_id="fixture_snapshot",
            logical_root_id="source_a",
        )
        records = [record for batch in scan_batches(config) for record in batch.records]
        record = next(record for record in records if record.relative_path == "metadata-only.bin")
        baseline = baseline_from_catalog_record(record)

        with (
            patch("builtins.open", side_effect=AssertionError("content read attempted")),
            patch.object(Path, "read_bytes", side_effect=AssertionError("content read attempted")),
        ):
            direct = capture_stat_drift_baselines(self.root_validation(), (baseline.target,))
            sample = select_stat_drift_sample(
                direct,
                sample_size=1,
                sampling_seed=b"metadata-only",
            )
            report = compare_stat_drift(sample, self.root_validation())

        self.assertEqual(direct, (baseline,))
        self.assertTrue(report.clean)
        self.assertEqual(report.results[0].status, StatDriftStatus.UNCHANGED)


if __name__ == "__main__":
    unittest.main()
