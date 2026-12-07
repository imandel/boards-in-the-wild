"""Executor-neutral traversal benchmark harness.

The harness deliberately keeps planning, execution, and synthetic fixture generation
separate.  A plan binds an explicitly supplied :class:`ScanConfig`, but its canonical
identity contains no absolute path, host, or other runtime fact.  Execution is refused
unless the caller explicitly acknowledges that it will traverse the bound root.

This module is intended for temporary synthetic trees and fixture paths while the legacy
roots remain unauthorized.  It performs metadata-only traversal through the existing
scanner/shard contracts and never reads file contents.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import sys
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import CatalogIssue, EntryType, ShardPlan, StatStatus
from .run_plan import CatalogRunPlan, CatalogRunPlanError, CatalogRunSettings, plan_catalog_run
from .scanner import RootSafetyError, ScanConfig, scan_batches

BENCHMARK_SCHEMA_VERSION = "catalog-benchmark-v1"


class BenchmarkAcknowledgementError(RuntimeError):
    """Raised when execution was requested without explicit traversal acknowledgement."""


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Portable controls for a metadata-I/O benchmark."""

    concurrency: int = 1
    warmup_runs: int = 0
    repetitions: int = 1
    batch_size: int = 1_000

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least one")
        if self.warmup_runs < 0:
            raise ValueError("warmup_runs must not be negative")
        if self.repetitions < 1:
            raise ValueError("repetitions must be at least one")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least one")

    def to_mapping(self) -> dict[str, int]:
        return {
            "concurrency": self.concurrency,
            "warmup_runs": self.warmup_runs,
            "repetitions": self.repetitions,
            "batch_size": self.batch_size,
        }


@dataclass(frozen=True, slots=True)
class SyntheticTreeSpec:
    """Deterministic, content-stable specification for a small benchmark tree.

    The generator creates ``root_file_count`` root files, ``directory_count``
    top-level directories, and ``files_per_directory`` files in each directory.  A
    hidden marker is optional.  File bytes are derived from ``seed`` and relative path,
    so generation does not depend on process randomness or wall-clock time.
    """

    seed: int = 0
    directory_count: int = 4
    files_per_directory: int = 4
    root_file_count: int = 2
    file_size_bytes: int = 128
    include_hidden: bool = True
    include_unknown: bool = True

    def __post_init__(self) -> None:
        for name in (
            "directory_count",
            "files_per_directory",
            "root_file_count",
            "file_size_bytes",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")

    # Readable aliases for callers that describe a synthetic tree in generic terms.
    @property
    def directories(self) -> int:
        return self.directory_count

    @property
    def root_files(self) -> int:
        return self.root_file_count

    @property
    def bytes_per_file(self) -> int:
        return self.file_size_bytes

    def to_mapping(self) -> dict[str, int | bool]:
        return {
            "seed": self.seed,
            "directory_count": self.directory_count,
            "files_per_directory": self.files_per_directory,
            "root_file_count": self.root_file_count,
            "file_size_bytes": self.file_size_bytes,
            "include_hidden": self.include_hidden,
            "include_unknown": self.include_unknown,
        }


@dataclass(frozen=True, slots=True)
class SyntheticTreeManifest:
    """Machine-readable description of a generated tree, excluding its temp root."""

    root: str
    spec: SyntheticTreeSpec
    directory_paths: tuple[str, ...]
    file_paths: tuple[str, ...]
    represented_bytes: int

    def to_mapping(self) -> dict[str, Any]:
        # ``root`` is useful runtime provenance, but is intentionally not part of the
        # generation identity represented by ``canonical_mapping``.
        return {
            "schema_version": "catalog-synthetic-tree-v1",
            "root": self.root,
            "spec": self.spec.to_mapping(),
            "directory_paths": list(self.directory_paths),
            "file_paths": list(self.file_paths),
            "represented_bytes": self.represented_bytes,
        }

    def canonical_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": "catalog-synthetic-tree-v1",
            "spec": self.spec.to_mapping(),
            "directory_paths": list(self.directory_paths),
            "file_paths": list(self.file_paths),
            "represented_bytes": self.represented_bytes,
        }


def _payload(seed: int, relative_path: str, size: int) -> bytes:
    """Return deterministic bytes without using random state."""

    if size == 0:
        return b""
    prefix = hashlib.sha256(f"synthetic-v1\x00{seed}\x00{relative_path}".encode()).digest()
    repeats = (size + len(prefix) - 1) // len(prefix)
    return (prefix * repeats)[:size]


def generate_synthetic_tree(
    root: os.PathLike[str] | str, spec: SyntheticTreeSpec
) -> SyntheticTreeManifest:
    """Create one deterministic tree at an explicit empty temporary root.

    Existing non-empty directories are rejected rather than modified.  The function
    returns paths and byte totals from the specification, not from a second traversal.
    """

    root_path = Path(root)
    if root_path.exists():
        if not root_path.is_dir():
            raise ValueError("synthetic tree root must be a directory or not exist")
        if any(root_path.iterdir()):
            raise ValueError("synthetic tree root must be empty")
    else:
        root_path.mkdir(parents=True)

    directories = tuple(f"dir-{index:04d}" for index in range(spec.directory_count))
    files: list[str] = []
    for index in range(spec.root_file_count):
        suffix = ".mystery" if spec.include_unknown else ".bin"
        files.append(f"root-file-{index:04d}{suffix}")
    if spec.include_hidden:
        files.append(".hidden-marker")

    for directory in directories:
        directory_path = root_path / directory
        directory_path.mkdir()
        for index in range(spec.files_per_directory):
            suffix = ".unknown" if spec.include_unknown else ".dat"
            relative = f"{directory}/file-{index:04d}{suffix}"
            files.append(relative)
        if spec.include_hidden:
            files.append(f"{directory}/.hidden-marker")

    for relative_path in files:
        path = root_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_payload(spec.seed, relative_path, spec.file_size_bytes))

    return SyntheticTreeManifest(
        root=os.fsdecode(os.fspath(root_path)),
        spec=spec,
        directory_paths=directories,
        file_paths=tuple(files),
        represented_bytes=len(files) * spec.file_size_bytes,
    )


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    """A benchmark wrapper around the exact core :class:`CatalogRunPlan`."""

    root: os.PathLike[str] | str | bytes
    scan_config: ScanConfig
    benchmark_config: BenchmarkConfig
    catalog_run_plan: CatalogRunPlan
    plan_id: str
    version: str = BENCHMARK_SCHEMA_VERSION

    @property
    def shard_plan(self) -> ShardPlan:
        """Compatibility view of the core plan's catalog scopes."""

        return self.catalog_run_plan.catalog_shard_plan

    def canonical_mapping(self) -> dict[str, Any]:
        """Return identity-bearing benchmark settings plus the exact core plan."""

        return {
            "version": self.version,
            "catalog_run_plan": self.catalog_run_plan.canonical_mapping(),
            "benchmark": self.benchmark_config.to_mapping(),
        }

    def to_mapping(self) -> dict[str, Any]:
        """Serialize the benchmark wrapper without leaking its runtime root."""

        return {**self.canonical_mapping(), "plan_id": self.plan_id}


def _plan_id(canonical: Mapping[str, Any]) -> str:
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "catalog_benchmark_plan_v1_" + hashlib.sha256(encoded).hexdigest()


def plan_benchmark(
    scan_config: ScanConfig,
    *,
    benchmark_config: BenchmarkConfig | None = None,
    catalog_run_plan: CatalogRunPlan | None = None,
    acknowledge_root_enumeration: bool = False,
) -> BenchmarkPlan:
    """Wrap the same core catalog-run plan used by CLI and storage.

    Without a supplied core plan this function performs acknowledged top-level planning
    once to create one.  With ``catalog_run_plan`` it performs no second shard planning;
    it only verifies that the runtime scan binding has the same portable identity.
    """

    if not acknowledge_root_enumeration:
        raise BenchmarkAcknowledgementError(
            "benchmark planning enumerates the explicitly bound root's top level; "
            "set acknowledge_root_enumeration=True to proceed"
        )
    config = benchmark_config or BenchmarkConfig(batch_size=scan_config.batch_size)
    if config.batch_size != scan_config.batch_size:
        scan_config = ScanConfig(
            root=scan_config.root,
            snapshot_id=scan_config.snapshot_id,
            logical_root_id=scan_config.logical_root_id,
            batch_size=config.batch_size,
            identity_adapter=scan_config.identity_adapter,
        )
    if catalog_run_plan is None:
        core_plan = plan_catalog_run(
            scan_config,
            settings=CatalogRunSettings(batch_size=scan_config.batch_size),
            acknowledge_root_enumeration=True,
        )
    else:
        core_plan = catalog_run_plan
        if (
            core_plan.snapshot_id != scan_config.snapshot_id
            or core_plan.logical_root_id != scan_config.logical_root_id
            or core_plan.settings.batch_size != scan_config.batch_size
        ):
            raise CatalogRunPlanError(
                "benchmark ScanConfig identity/batch size must match the supplied CatalogRunPlan"
            )
    provisional = BenchmarkPlan(
        root=scan_config.root,
        scan_config=scan_config,
        benchmark_config=config,
        catalog_run_plan=core_plan,
        plan_id="",
    )
    return BenchmarkPlan(
        root=scan_config.root,
        scan_config=scan_config,
        benchmark_config=config,
        catalog_run_plan=core_plan,
        plan_id=_plan_id(provisional.canonical_mapping()),
    )


@dataclass(slots=True)
class _ActiveShardCounter:
    active: int = 0
    maximum: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def enter(self) -> None:
        with self.lock:
            self.active += 1
            self.maximum = max(self.maximum, self.active)

    def leave(self) -> None:
        with self.lock:
            self.active -= 1


@dataclass(frozen=True, slots=True)
class BenchmarkRunMetrics:
    """One warmup or measured traversal's counters and timing."""

    run_index: int
    warmup: bool
    entries: int
    directories: int
    files: int
    bytes: int
    issues: int
    stat_failures: int
    elapsed_seconds: float
    concurrency: int
    max_active_shards: int
    shard_count: int
    issue_records: tuple[dict[str, Any], ...]

    def to_mapping(self) -> dict[str, Any]:
        elapsed = self.elapsed_seconds
        denominator = elapsed if elapsed > 0 else 1.0
        return {
            "run_index": self.run_index,
            "warmup": self.warmup,
            "entries": self.entries,
            "directories": self.directories,
            "files": self.files,
            "bytes": self.bytes,
            "issues": self.issues,
            "stat_failures": self.stat_failures,
            "elapsed_seconds": elapsed,
            "rates": {
                "entries_per_second": self.entries / denominator,
                "directories_per_second": self.directories / denominator,
                "files_per_second": self.files / denominator,
                "bytes_per_second": self.bytes / denominator,
            },
            "concurrency": self.concurrency,
            "max_active_shards": self.max_active_shards,
            "shard_count": self.shard_count,
            "issue_records": list(self.issue_records),
        }


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Machine-readable benchmark output with runtime provenance separated from plan."""

    plan: BenchmarkPlan
    warmup_runs: tuple[BenchmarkRunMetrics, ...]
    measured_runs: tuple[BenchmarkRunMetrics, ...]
    environment: dict[str, Any]
    runtime: dict[str, Any]

    @property
    def measurements(self) -> tuple[BenchmarkRunMetrics, ...]:
        """Alias emphasizing that warmups are not the measured repetitions."""

        return self.measured_runs

    def _summary(self) -> dict[str, Any]:
        first = self.measured_runs[0].to_mapping()
        return {
            "entries": first["entries"],
            "directories": first["directories"],
            "files": first["files"],
            "bytes": first["bytes"],
            "issues": first["issues"],
            "stat_failures": first["stat_failures"],
            "elapsed_seconds": first["elapsed_seconds"],
            "rates": first["rates"],
            "concurrency": first["concurrency"],
            "max_active_shards": first["max_active_shards"],
            "shard_count": first["shard_count"],
            "measured_repetitions": len(self.measured_runs),
        }

    def to_mapping(self) -> dict[str, Any]:
        root = os.fsdecode(os.fspath(self.plan.root))
        configuration = {
            "root": root,
            "snapshot_id": self.plan.scan_config.snapshot_id,
            "logical_root_id": self.plan.scan_config.logical_root_id,
            "batch_size": self.plan.scan_config.batch_size,
            "benchmark": self.plan.benchmark_config.to_mapping(),
        }
        return {
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "plan": self.plan.to_mapping(),
            "configuration": configuration,
            "environment": self.environment,
            "runtime": self.runtime,
            "summary": self._summary(),
            "warmup_runs": [run.to_mapping() for run in self.warmup_runs],
            "measured_runs": [run.to_mapping() for run in self.measured_runs],
        }


def _environment_provenance() -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "os_name": os.name,
        "cpu_count": os.cpu_count(),
        "hostname": socket.gethostname(),
    }


def _runtime_provenance(started_at: str) -> dict[str, Any]:
    return {
        "executor": "local_thread_pool",
        "pid": os.getpid(),
        "started_at": started_at,
        "module": __name__,
        "python_executable": sys.executable,
    }


@dataclass(frozen=True, slots=True)
class _ShardOutcome:
    entries: int
    directories: int
    files: int
    bytes: int
    stat_failures: int
    issues: tuple[dict[str, Any], ...]


def _run_shard(
    scan_config: ScanConfig,
    shard: Any,
    counter: _ActiveShardCounter,
) -> _ShardOutcome:
    entries = directories = files = represented_bytes = stat_failures = 0
    issues: list[dict[str, Any]] = []
    counter.enter()
    try:
        for batch in scan_batches(scan_config, shard=shard):
            entries += len(batch.records)
            issues.extend(issue.to_mapping() for issue in batch.issues)
            for record in batch.records:
                if record.entry_type is EntryType.DIRECTORY:
                    directories += 1
                elif record.entry_type is EntryType.FILE:
                    files += 1
                    represented_bytes += record.size_bytes or 0
                if record.stat_status is StatStatus.ERROR:
                    stat_failures += 1
    except RootSafetyError:
        raise
    except Exception as error:
        issue = CatalogIssue(
            snapshot_id=scan_config.snapshot_id,
            logical_root_id=scan_config.logical_root_id,
            relative_path=shard.relative_prefix,
            path_bytes_b64=None,
            operation="benchmark_shard",
            reason_code="shard_execution_failed",
            error_type=type(error).__name__,
            errno=getattr(error, "errno", None),
            message=str(error),
        )
        issues.append(issue.to_mapping())
    finally:
        counter.leave()
    return _ShardOutcome(
        entries, directories, files, represented_bytes, stat_failures, tuple(issues)
    )


def _execute_once(plan: BenchmarkPlan, *, run_index: int, warmup: bool) -> BenchmarkRunMetrics:
    started = time.perf_counter()
    counter = _ActiveShardCounter()
    with ThreadPoolExecutor(max_workers=plan.benchmark_config.concurrency) as executor:
        outcomes = list(
            executor.map(
                lambda shard: _run_shard(plan.scan_config, shard, counter),
                plan.shard_plan.shards,
            )
        )
    elapsed = time.perf_counter() - started
    issue_records = tuple(issue.to_mapping() for issue in plan.shard_plan.issues) + tuple(
        issue for outcome in outcomes for issue in outcome.issues
    )
    return BenchmarkRunMetrics(
        run_index=run_index,
        warmup=warmup,
        entries=sum(outcome.entries for outcome in outcomes),
        directories=sum(outcome.directories for outcome in outcomes),
        files=sum(outcome.files for outcome in outcomes),
        bytes=sum(outcome.bytes for outcome in outcomes),
        issues=len(issue_records),
        stat_failures=sum(outcome.stat_failures for outcome in outcomes),
        elapsed_seconds=elapsed,
        concurrency=plan.benchmark_config.concurrency,
        max_active_shards=counter.maximum,
        shard_count=len(plan.shard_plan.shards),
        issue_records=issue_records,
    )


def execute_benchmark(plan: BenchmarkPlan, *, acknowledge: bool = False) -> BenchmarkResult:
    """Execute a plan only after explicit acknowledgement of root traversal."""

    if not acknowledge:
        raise BenchmarkAcknowledgementError(
            "benchmark execution traverses the explicitly bound root; "
            "call execute_benchmark(plan, acknowledge=True) to proceed"
        )
    started_at = datetime.now(UTC).isoformat()
    warmups = tuple(
        _execute_once(plan, run_index=index, warmup=True)
        for index in range(plan.benchmark_config.warmup_runs)
    )
    measured = tuple(
        _execute_once(
            plan,
            run_index=plan.benchmark_config.warmup_runs + index,
            warmup=False,
        )
        for index in range(plan.benchmark_config.repetitions)
    )
    return BenchmarkResult(
        plan=plan,
        warmup_runs=warmups,
        measured_runs=measured,
        environment=_environment_provenance(),
        runtime=_runtime_provenance(started_at),
    )


def extrapolate_benchmark(
    result: BenchmarkResult,
    *,
    target_entries: int | None = None,
    target_bytes: int | None = None,
) -> dict[str, Any]:
    """Optionally provide a transparent linear scaling estimate.

    Exactly one target must be supplied.  This is not an ETA: it assumes equivalent
    metadata latency, cache state, filesystem topology, and shard distribution.
    """

    if (target_entries is None) == (target_bytes is None):
        raise ValueError("provide exactly one of target_entries or target_bytes")
    target = target_entries if target_entries is not None else target_bytes
    assert target is not None
    if target < 0:
        raise ValueError("extrapolation target must not be negative")
    source = result.measured_runs[0]
    source_value = source.entries if target_entries is not None else source.bytes
    if source_value == 0:
        if target != 0:
            raise ValueError("cannot scale a zero-sized benchmark to a non-zero target")
        scale = 0.0
    else:
        scale = target / source_value
    return {
        "schema_version": "catalog-benchmark-extrapolation-v1",
        "basis": "entries" if target_entries is not None else "bytes",
        "source": {
            "entries": source.entries,
            "bytes": source.bytes,
            "elapsed_seconds": source.elapsed_seconds,
        },
        "target": {"entries": target_entries, "bytes": target_bytes},
        "scale_factor": scale,
        "estimated_elapsed_seconds": source.elapsed_seconds * scale,
        "assumptions": [
            "linear scaling from the measured fixture",
            "equivalent metadata latency and filesystem/cache state",
            "equivalent shard distribution and concurrency",
            "no contention, throttling, or topology change",
        ],
        "warning": "This is a scaling estimate, not a production ETA or guarantee.",
    }


__all__ = [
    "BENCHMARK_SCHEMA_VERSION",
    "BenchmarkAcknowledgementError",
    "BenchmarkConfig",
    "BenchmarkPlan",
    "BenchmarkResult",
    "BenchmarkRunMetrics",
    "SyntheticTreeManifest",
    "SyntheticTreeSpec",
    "execute_benchmark",
    "extrapolate_benchmark",
    "generate_synthetic_tree",
    "plan_benchmark",
]
