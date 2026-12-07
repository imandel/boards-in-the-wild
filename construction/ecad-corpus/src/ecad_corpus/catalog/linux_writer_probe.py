"""Linux runtime evidence adapter for the Stage 1 writer-safety gate.

This module is deliberately separate from :mod:`ecad_corpus.catalog.safety`: its
``/proc`` and optional ``squeue`` observations are runtime evidence, never canonical
catalog identity. It does not enumerate, read, hash, or modify registered source roots.

A local ``/proc`` view is not automatically cluster-wide evidence. Therefore a clean
local scan is ``unknown`` unless the caller explicitly attests that its process view
covers every possible writer. A detected writable descriptor is always positive writer
evidence regardless of that setting.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final, Protocol

from ecad_corpus.schema import escape_relative_path

from .safety import (
    ValidatedSourceRoot,
    WriterCheckReport,
    WriterObservation,
    WriterState,
    collect_writer_report,
)

_PROCFS_PROBE_NAME: Final = "linux-procfs-writable-fd-v1"
_DEFAULT_SQUEUE_COMMAND: Final = (
    "squeue",
    "--noheader",
    "--states=RUNNING,PENDING",
    "--format=%i",
)


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    """Minimal, path-free result of an optional scheduler telemetry command."""

    returncode: int
    stdout: str
    stderr: str = ""


class SlurmTelemetry(Protocol):
    """Optional scheduler summary included as supplemental writer-probe evidence."""

    def summary(self) -> str:
        """Return a concise, path-free diagnostic without deciding writer state."""


@dataclass(frozen=True, slots=True)
class SlurmQueueTelemetry:
    """Count active/pending Slurm jobs without claiming that they write a source root.

    Scheduler state is useful operator context but cannot, by itself, identify writes to
    a particular NFS path. It therefore never changes the process-descriptor conclusion.
    """

    command: tuple[str, ...] = _DEFAULT_SQUEUE_COMMAND
    timeout_seconds: float = 10.0
    runner: Callable[[tuple[str, ...], float], CommandOutcome] | None = None

    def summary(self) -> str:
        if not self.command:
            return "slurm=disabled"
        try:
            outcome = (
                self.runner(self.command, self.timeout_seconds)
                if self.runner is not None
                else _run_command(self.command, self.timeout_seconds)
            )
        except (OSError, subprocess.SubprocessError) as error:
            return f"slurm=unavailable:{type(error).__name__}"
        if outcome.returncode != 0:
            return f"slurm=error:returncode-{outcome.returncode}"
        active_jobs = sum(1 for line in outcome.stdout.splitlines() if line.strip())
        return f"slurm=active_or_pending_jobs:{active_jobs}"


def _run_command(command: tuple[str, ...], timeout_seconds: float) -> CommandOutcome:
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    return CommandOutcome(completed.returncode, completed.stdout, completed.stderr)


@dataclass(frozen=True, slots=True)
class LinuxProcfsWriterProbe:
    """Inspect writable process file descriptors visible through one Linux ``/proc``.

    ``complete_writer_visibility`` must be true only when the supplied procfs view
    covers every possible writer (for example, a deliberately local-only deployment).
    On a multi-node cluster, a normal login-node ``/proc`` view is local-only and must
    leave clean results as ``unknown``. This conservative default prevents a local scan
    from falsely certifying an NFS root as globally writer-free.
    """

    observed_at: datetime
    proc_root: Path = Path("/proc")
    complete_writer_visibility: bool = False
    slurm_telemetry: SlurmTelemetry | None = None

    def __post_init__(self) -> None:
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise ValueError("observed_at must be timezone-aware")
        if self.observed_at.utcoffset() != timedelta(0):
            raise ValueError("observed_at must be UTC")

    def observe(self, root: ValidatedSourceRoot) -> WriterObservation:
        """Return evidence for one validated root without traversing that root."""

        writers: list[str] = []
        indeterminate: list[str] = []
        processes_scanned = 0
        fd_entries_scanned = 0
        try:
            process_entries = tuple(os.scandir(self.proc_root))
        except OSError as error:
            return self._observation(
                root,
                WriterState.UNKNOWN,
                f"procfs=unavailable:{type(error).__name__}; {self._slurm_summary()}",
            )

        for process_entry in process_entries:
            if not process_entry.name.isdecimal():
                continue
            pid = process_entry.name
            fd_directory = Path(process_entry.path) / "fd"
            try:
                fd_entries = tuple(os.scandir(fd_directory))
            except FileNotFoundError:
                # A process exiting between the top-level and fd listing is not an
                # accessible writer at observation time.
                continue
            except OSError as error:
                indeterminate.append(f"pid={pid}:fd_list:{type(error).__name__}")
                continue
            processes_scanned += 1
            for fd_entry in fd_entries:
                fd_entries_scanned += 1
                try:
                    target = os.fsencode(os.readlink(fd_entry.path))
                except FileNotFoundError:
                    continue
                except OSError as error:
                    indeterminate.append(
                        f"pid={pid}:fd={fd_entry.name}:readlink:{type(error).__name__}"
                    )
                    continue
                target = _strip_deleted_suffix(target)
                relative_target = _relative_to_root(target, root.runtime_path_bytes)
                if relative_target is None:
                    continue
                flags_path = Path(process_entry.path) / "fdinfo" / fd_entry.name
                try:
                    flags = _read_open_flags(flags_path)
                except FileNotFoundError:
                    continue
                except OSError as error:
                    indeterminate.append(
                        f"pid={pid}:fd={fd_entry.name}:fdinfo:{type(error).__name__}"
                    )
                    continue
                except ValueError:
                    indeterminate.append(f"pid={pid}:fd={fd_entry.name}:fdinfo:invalid_flags")
                    continue
                if _is_writable(flags):
                    display_path = (
                        "<root>" if not relative_target else escape_relative_path(relative_target)
                    )
                    writers.append(
                        f"pid={pid},fd={fd_entry.name},path={display_path},flags=0o{flags:o}"
                    )

        summary = (
            f"procfs=processes:{processes_scanned},fds:{fd_entries_scanned},"
            f"writer_fds:{len(writers)},indeterminate:{len(indeterminate)}; "
            f"{self._slurm_summary()}"
        )
        if writers:
            return self._observation(
                root,
                WriterState.WRITERS_PRESENT,
                f"{summary}; writable_descriptors=[{'; '.join(writers)}]",
            )
        if indeterminate:
            return self._observation(
                root,
                WriterState.UNKNOWN,
                f"{summary}; incomplete=[{'; '.join(indeterminate)}]",
            )
        if not self.complete_writer_visibility:
            return self._observation(
                root,
                WriterState.UNKNOWN,
                f"{summary}; local_procfs_only=true",
            )
        return self._observation(
            root,
            WriterState.WRITER_FREE,
            f"{summary}; writer_visibility=attested_complete",
        )

    def _observation(
        self, root: ValidatedSourceRoot, state: WriterState, evidence: str
    ) -> WriterObservation:
        return WriterObservation(
            logical_root_id=root.logical_root_id,
            state=state,
            probe_name=_PROCFS_PROBE_NAME,
            evidence=evidence,
            observed_at=self.observed_at,
        )

    def _slurm_summary(self) -> str:
        return self.slurm_telemetry.summary() if self.slurm_telemetry is not None else "slurm=off"


def collect_linux_procfs_writer_report(
    source_roots: tuple[ValidatedSourceRoot, ...],
    *,
    observed_at: datetime,
    proc_root: Path = Path("/proc"),
    complete_writer_visibility: bool = False,
    slurm_telemetry: SlurmTelemetry | None = None,
) -> WriterCheckReport:
    """Collect one same-timestamp procfs observation for every validated source root."""

    probe = LinuxProcfsWriterProbe(
        observed_at=observed_at,
        proc_root=proc_root,
        complete_writer_visibility=complete_writer_visibility,
        slurm_telemetry=slurm_telemetry,
    )
    return collect_writer_report(source_roots, (probe,), observed_at=observed_at)


def _strip_deleted_suffix(target: bytes) -> bytes:
    suffix = b" (deleted)"
    return target[: -len(suffix)] if target.endswith(suffix) else target


def _relative_to_root(target: bytes, root: bytes) -> bytes | None:
    normalized_target = os.path.normpath(target)
    normalized_root = os.path.normpath(root)
    if normalized_target == normalized_root:
        return b""
    prefix = normalized_root.rstrip(b"/") + b"/"
    if normalized_target.startswith(prefix):
        return normalized_target[len(prefix) :]
    return None


def _read_open_flags(path: Path) -> int:
    with path.open("r", encoding="ascii") as stream:
        for line in stream:
            name, separator, value = line.partition(":")
            if separator and name == "flags":
                return int(value.strip(), 8)
    raise ValueError("fdinfo does not contain an octal flags field")


def _is_writable(flags: int) -> bool:
    return flags & os.O_ACCMODE in {os.O_WRONLY, os.O_RDWR}


__all__ = [
    "CommandOutcome",
    "LinuxProcfsWriterProbe",
    "collect_linux_procfs_writer_report",
    "SlurmQueueTelemetry",
    "SlurmTelemetry",
]
