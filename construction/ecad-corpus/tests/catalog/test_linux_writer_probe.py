"""Synthetic procfs tests for the Linux Stage 1 writer-evidence adapter."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from ecad_corpus.catalog.linux_writer_probe import (
    CommandOutcome,
    LinuxProcfsWriterProbe,
    SlurmQueueTelemetry,
    collect_linux_procfs_writer_report,
)
from ecad_corpus.catalog.safety import RegisteredRoot, WriterState, validate_registered_roots

NOW = datetime(2026, 7, 10, 12, 0, tzinfo=UTC)


class LinuxProcfsWriterProbeTests(unittest.TestCase):
    """The fake procfs and all target files live exclusively in TemporaryDirectory."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary_directory.name)
        self.source = self.workspace / "source"
        self.output = self.workspace / "output"
        self.proc = self.workspace / "proc"
        self.source.mkdir()
        self.output.mkdir()
        self.proc.mkdir()
        self.root = validate_registered_roots(
            (RegisteredRoot("fixture-root", self.source),), self.output
        ).source_roots[0]

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def add_descriptor(self, *, pid: str, fd: str, target: Path, flags: int) -> None:
        process = self.proc / pid
        (process / "fd").mkdir(parents=True, exist_ok=True)
        (process / "fdinfo").mkdir(parents=True, exist_ok=True)
        os.symlink(target, process / "fd" / fd)
        (process / "fdinfo" / fd).write_text(f"flags:\t0{flags:o}\n", encoding="ascii")

    def test_detects_visible_writable_descriptor_inside_registered_root(self) -> None:
        target = self.source / "nested" / "board.bin"
        target.parent.mkdir()
        target.write_bytes(b"fixture")
        self.add_descriptor(pid="101", fd="3", target=target, flags=os.O_WRONLY)
        self.add_descriptor(pid="101", fd="4", target=self.source, flags=os.O_RDWR)

        observation = LinuxProcfsWriterProbe(
            observed_at=NOW,
            proc_root=self.proc,
            complete_writer_visibility=True,
        ).observe(self.root)

        self.assertEqual(observation.state, WriterState.WRITERS_PRESENT)
        self.assertIn("pid=101", observation.evidence)
        self.assertIn("path=nested/board.bin", observation.evidence)
        self.assertIn("path=<root>", observation.evidence)
        self.assertNotIn(str(self.source), observation.evidence)

    def test_clean_local_procfs_is_unknown_without_complete_visibility_attestation(self) -> None:
        target = self.source / "readonly.bin"
        target.write_bytes(b"fixture")
        self.add_descriptor(pid="102", fd="4", target=target, flags=os.O_RDONLY)

        local_only = LinuxProcfsWriterProbe(observed_at=NOW, proc_root=self.proc).observe(self.root)
        complete = LinuxProcfsWriterProbe(
            observed_at=NOW,
            proc_root=self.proc,
            complete_writer_visibility=True,
        ).observe(self.root)

        self.assertEqual(local_only.state, WriterState.UNKNOWN)
        self.assertIn("local_procfs_only=true", local_only.evidence)
        self.assertEqual(complete.state, WriterState.WRITER_FREE)
        report = collect_linux_procfs_writer_report(
            (self.root,),
            observed_at=NOW,
            proc_root=self.proc,
            complete_writer_visibility=True,
        )
        self.assertEqual(report.state_for("fixture-root"), WriterState.WRITER_FREE)

    def test_inaccessible_process_state_is_unknown_and_scheduler_is_only_telemetry(self) -> None:
        (self.proc / "103").write_text("not a process directory", encoding="ascii")
        telemetry = SlurmQueueTelemetry(
            runner=lambda command, timeout: CommandOutcome(0, "11\n22\n"),
        )

        observation = LinuxProcfsWriterProbe(
            observed_at=NOW,
            proc_root=self.proc,
            complete_writer_visibility=True,
            slurm_telemetry=telemetry,
        ).observe(self.root)

        self.assertEqual(observation.state, WriterState.UNKNOWN)
        self.assertIn("fd_list:NotADirectoryError", observation.evidence)
        self.assertIn("slurm=active_or_pending_jobs:2", observation.evidence)


if __name__ == "__main__":
    unittest.main()
