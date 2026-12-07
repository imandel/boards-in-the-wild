"""Thin local executor for a complete metadata-only Stage 1 catalog import.

The runner deliberately resumes only at immutable execution-shard boundaries. It does
not record directory checkpoints before their rows are durably promoted, avoiding a
crash window that could otherwise skip uncommitted rows on retry.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ecad_corpus.execution import (
    Checkpoint,
    ItemStatus,
    WorkResult,
    complete_checkpoint,
    stable_fingerprint,
)
from ecad_corpus.schema import relative_path_bytes
from ecad_corpus.storage import CatalogOutputStore, atomic_write_bytes

from .models import CatalogRecord, EntryType
from .run_plan import CatalogRunSettings, plan_catalog_run
from .safety import (
    STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT,
    DriftEntryType,
    OperationAuthorization,
    RegisteredRoot,
    Stage1Operation,
    StatDriftBaseline,
    StatDriftTarget,
    StatMetadataFingerprint,
    WriterCheckReport,
    WriterObservation,
    WriterState,
    compare_stat_drift,
    preflight_stage1_catalog_scan,
    select_stat_drift_sample,
)
from .scanner import ScanConfig, scan_batches


@dataclass(frozen=True, slots=True)
class CatalogImportRoot:
    logical_root_id: str
    runtime_path: Path


@dataclass(frozen=True, slots=True)
class CatalogRootSummary:
    logical_root_id: str
    plan_fingerprint: str
    record_count: int
    issue_count: int
    drift_clean: bool
    elapsed_seconds: float
    storage_uri: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "logical_root_id": self.logical_root_id,
            "plan_fingerprint": self.plan_fingerprint,
            "record_count": self.record_count,
            "issue_count": self.issue_count,
            "drift_clean": self.drift_clean,
            "elapsed_seconds": self.elapsed_seconds,
            "storage_uri": self.storage_uri,
        }


@dataclass(frozen=True, slots=True)
class CatalogImportSummary:
    snapshot_id: str
    started_at: datetime
    finished_at: datetime
    roots: tuple[CatalogRootSummary, ...]
    run_manifest: Path

    @property
    def successful(self) -> bool:
        return all(root.issue_count == 0 and root.drift_clean for root in self.roots)


def run_catalog_import(
    *,
    roots: Sequence[CatalogImportRoot],
    output_root: Path,
    run_root: Path,
    snapshot_id: str,
    settings: CatalogRunSettings,
    writer_attestation: str,
    authorization_reference: str,
    drift_sample_size: int = 256,
    progress: Callable[[str], None] = print,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> CatalogImportSummary:
    """Run all registered roots serially and promote immutable Parquet shard outputs."""

    registrations = tuple(roots)
    if not registrations:
        raise ValueError("at least one catalog import root is required")
    if not writer_attestation.strip():
        raise ValueError("writer_attestation must be non-empty")
    if drift_sample_size < 1:
        raise ValueError("drift_sample_size must be positive")
    started_at = now()
    writer_report = WriterCheckReport(
        observed_at=started_at,
        observations=tuple(
            WriterObservation(
                logical_root_id=root.logical_root_id,
                state=WriterState.WRITER_FREE,
                probe_name="operator-attestation-v1",
                evidence=writer_attestation,
                observed_at=started_at,
            )
            for root in registrations
        ),
    )
    preflight = preflight_stage1_catalog_scan(
        source_roots=tuple(
            RegisteredRoot(root.logical_root_id, root.runtime_path) for root in registrations
        ),
        output_root=output_root,
        authorization=OperationAuthorization(
            Stage1Operation.CATALOG_SCAN,
            STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT,
            authorization_reference,
        ),
        writer_report=writer_report,
        checked_at=started_at,
    )
    run_root.mkdir(parents=True, exist_ok=True)
    summaries: list[CatalogRootSummary] = []
    plans: dict[str, Mapping[str, Any]] = {}
    for root in registrations:
        root_started = time.monotonic()
        plan = plan_catalog_run(
            ScanConfig(
                root.runtime_path,
                snapshot_id,
                root.logical_root_id,
                batch_size=settings.batch_size,
            ),
            settings=settings,
            acknowledge_root_enumeration=True,
        )
        plans[root.logical_root_id] = plan.canonical_mapping()
        store = CatalogOutputStore(output_root / root.logical_root_id, plan)
        scan_config = ScanConfig(
            root.runtime_path,
            snapshot_id,
            root.logical_root_id,
            batch_size=settings.batch_size,
        )
        for shard_index in range(plan.execution_shard_count):
            final = store.shards_directory / f"{shard_index:05d}"
            if final.exists():
                stored = store.read_shard(shard_index)
                progress(
                    f"{root.logical_root_id} shard {shard_index + 1}/{plan.execution_shard_count} "
                    f"resumed records={len(stored.records)} issues={len(stored.issues)}"
                )
                continue
            records: list[CatalogRecord] = []
            issues: list[object] = []
            results: list[WorkResult] = []
            for assignment in plan.assignments_for_execution_shard(shard_index):
                scope_records: list[CatalogRecord] = []
                scope_issues: list[object] = []
                for batch in scan_batches(scan_config, shard=assignment.catalog_shard):
                    scope_records.extend(batch.records)
                    scope_issues.extend(batch.issues)
                records.extend(scope_records)
                issues.extend(scope_issues)
                results.append(
                    _scope_result(assignment.work_item.canonical_id, scope_records, scope_issues)
                )
            completion = complete_checkpoint(
                plan.work_plan,
                Checkpoint(plan.plan_fingerprint, shard_index, tuple(results)),
            )
            stored = store.write_shard(completion, records=records, issues=issues)
            progress(
                f"{root.logical_root_id} shard {shard_index + 1}/{plan.execution_shard_count} "
                f"records={len(stored.records)} issues={len(stored.issues)}"
            )
        merged = store.merge()
        sample = select_stat_drift_sample(
            (_baseline_from_mapping(row) for row in merged.records if row["stat_status"] == "ok"),
            sample_size=min(drift_sample_size, max(1, len(merged.records))),
            sampling_seed=plan.plan_fingerprint.encode("ascii"),
        )
        drift = compare_stat_drift(sample, preflight.root_validation)
        atomic_write_bytes(
            run_root / f"{root.logical_root_id}.drift.json",
            _json_bytes(drift.to_mapping()),
            replace=True,
        )
        summaries.append(
            CatalogRootSummary(
                logical_root_id=root.logical_root_id,
                plan_fingerprint=plan.plan_fingerprint,
                record_count=len(merged.records),
                issue_count=len(merged.issues),
                drift_clean=drift.clean,
                elapsed_seconds=time.monotonic() - root_started,
                storage_uri=store.layout_uri,
            )
        )
    finished_at = now()
    manifest_path = run_root / "run_manifest.json"
    atomic_write_bytes(
        manifest_path,
        _json_bytes(
            {
                "snapshot_id": snapshot_id,
                "started_at": started_at.isoformat(),
                "finished_at": finished_at.isoformat(),
                "preflight": preflight.runtime_provenance_mapping(),
                "plans": plans,
                "roots": [summary.to_mapping() for summary in summaries],
            }
        ),
        replace=True,
    )
    return CatalogImportSummary(
        snapshot_id=snapshot_id,
        started_at=started_at,
        finished_at=finished_at,
        roots=tuple(summaries),
        run_manifest=manifest_path,
    )


def _scope_result(
    canonical_id: str,
    records: Sequence[CatalogRecord],
    issues: Sequence[object],
) -> WorkResult:
    output_fingerprint = stable_fingerprint(
        {
            "canonical_id": canonical_id,
            "record_ids": sorted(record.file_location_id for record in records),
            "issues": sorted(
                (issue.to_mapping() for issue in issues),
                key=lambda value: json.dumps(value, sort_keys=True),
            ),
        },
        domain="ecad-corpus.catalog.scope-output/v1",
    )
    if issues:
        return WorkResult(
            canonical_id,
            ItemStatus.FAILED,
            output_fingerprint=output_fingerprint,
            reason_code="catalog_scope_issues",
            error_type="CatalogScopeIncomplete",
            error_message=f"scope preserved {len(issues)} catalog issues",
        )
    return WorkResult(canonical_id, ItemStatus.SUCCEEDED, output_fingerprint=output_fingerprint)


def _baseline_from_mapping(row: Mapping[str, Any]) -> StatDriftBaseline:
    entry_type = EntryType(str(row["entry_type"]))
    if entry_type is EntryType.UNKNOWN:
        raise ValueError("successful stat row cannot have unknown entry type")
    return StatDriftBaseline(
        target=StatDriftTarget(
            logical_root_id=str(row["logical_root_id"]),
            relative_path_bytes=relative_path_bytes(
                str(row["relative_path"]),
                row.get("path_bytes_b64"),
            ),
        ),
        fingerprint=StatMetadataFingerprint(
            entry_type=DriftEntryType(entry_type.value),
            size_bytes=int(row["size_bytes"]),
            mtime_ns=int(row["mtime_ns"]),
            mode=int(row["mode"]),
            uid=int(row["uid"]),
            gid=int(row["gid"]),
            inode=int(row["inode"]),
            device=int(row["device"]),
            nlink=int(row["nlink"]),
        ),
    )


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


__all__ = [
    "CatalogImportRoot",
    "CatalogImportSummary",
    "CatalogRootSummary",
    "run_catalog_import",
]
