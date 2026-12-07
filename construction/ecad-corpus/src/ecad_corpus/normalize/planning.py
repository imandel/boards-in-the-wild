"""Deterministic representative-matrix planning from accepted catalog metadata."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.storage import atomic_write_bytes

MATRIX_SCHEMA_VERSION = "ecad-corpus.normalization-smoke-matrix/v1"
PLANNER_VERSION = "1"
DEFAULT_GROUPS = (
    "kicad_native",
    "eagle_xml",
    "altium_pcbdoc",
    "allegro_claimed",
    "brd_ambiguous",
    "cadstar_cpa_probe",
    "pcb_ascii_probe",
    "asc_ascii_probe",
)

MATRIX_SCHEMA = pa.schema(
    [
        pa.field("matrix_index", pa.int32(), False),
        pa.field("normalization_input_id", pa.string(), False),
        pa.field("file_location_id", pa.string(), False),
        pa.field("logical_root_id", pa.string(), False),
        pa.field("relative_path", pa.string(), False),
        pa.field("path_bytes_b64", pa.string()),
        pa.field("size_bytes", pa.int64(), False),
        pa.field("mtime_ns", pa.int64(), False),
        pa.field("matrix_group", pa.string(), False),
        pa.field("selection_bucket", pa.string(), False),
        pa.field("legacy_cad_format", pa.string()),
        pa.field("legacy_status", pa.string()),
        pa.field("legacy_success", pa.bool_()),
        pa.field("legacy_error_class", pa.string()),
        pa.field("legacy_error_message", pa.string()),
        pa.field("project_context_paths", pa.list_(pa.string()), False),
        pa.field("input_fingerprint", pa.string(), False),
    ],
    metadata={b"ecad_corpus.schema": MATRIX_SCHEMA_VERSION.encode()},
)


@dataclass(frozen=True, slots=True)
class SmokeMatrixSummary:
    matrix_path: Path
    plan_path: Path
    matrix_fingerprint: str
    row_count: int
    counts_by_group: dict[str, int]
    easyeda_probe_status: str


def _read_catalogs(paths: tuple[Path, ...]) -> list[dict[str, Any]]:
    columns = [
        "file_location_id",
        "logical_root_id",
        "relative_path",
        "path_bytes_b64",
        "suffix",
        "entry_type",
        "size_bytes",
        "mtime_ns",
        "stat_status",
    ]
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    return [row for row in rows if row["entry_type"] == "file" and row["stat_status"] == "ok"]


def _legacy_rows(
    cad_path: Path, files_path: Path, outcomes_path: Path
) -> dict[tuple[str, str], dict[str, Any]]:
    cad_rows = pq.read_table(cad_path).to_pylist()
    files = {row["file_id"]: row for row in pq.read_table(files_path).to_pylist()}
    outcomes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pq.read_table(outcomes_path).to_pylist():
        outcomes[str(row["cad_asset_id"])].append(row)
    root_map = {"hw_data": "legacy_hw", "oshwa_data": "legacy_oshwa"}
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for cad in cad_rows:
        file_row = files.get(cad["file_id"])
        if file_row is None:
            continue
        root = root_map.get(str(file_row["source_root_id"]))
        if root is None:
            continue
        key = (root, str(file_row["relative_path"]))
        candidates = sorted(
            outcomes.get(str(cad["cad_asset_id"]), []),
            key=lambda row: (
                not bool(row.get("success")),
                str(row.get("status") or ""),
                str(row.get("normalized_board_row_id") or ""),
            ),
        )
        outcome = candidates[0] if candidates else {}
        current = {
            "legacy_cad_format": str(cad.get("cad_format") or ""),
            "legacy_status": str(outcome.get("status") or "") or None,
            "legacy_success": outcome.get("success"),
            "legacy_error_class": str(outcome.get("error_class") or "") or None,
            "legacy_error_message": str(outcome.get("error_message") or "")[-1000:] or None,
        }
        # Duplicate legacy associations may disagree.  Preserve a failure for benchmark
        # targeting; otherwise use stable lexical order.
        prior = result.get(key)
        if prior is None or (
            prior["legacy_success"] is not False and current["legacy_success"] is False
        ):
            result[key] = current
    return result


def _matrix_group(row: dict[str, Any]) -> str | None:
    legacy = row.get("legacy_cad_format")
    suffix = PurePosixPath(row["relative_path"]).suffix.lower()
    if legacy == "kicad":
        return "kicad_native"
    if legacy == "eagle":
        return "eagle_xml"
    if legacy == "altium":
        return "altium_pcbdoc"
    if legacy == "allegro":
        return "allegro_claimed"
    if legacy == "brd_unknown_eagle_or_allegro":
        return "brd_ambiguous"
    if legacy == "cadstar_or_other_cpa" or suffix == ".cpa":
        return "cadstar_cpa_probe"
    if legacy == "pcb_unknown" or suffix == ".pcb":
        return "pcb_ascii_probe"
    if suffix == ".asc":
        return "asc_ascii_probe"
    return None


def _bucket(row: dict[str, Any]) -> str:
    if row.get("legacy_success") is True:
        return "legacy_success"
    if (
        row.get("legacy_status") == "failed"
        or row.get("legacy_success") is False
        and row.get("legacy_status") != "unsupported"
    ):
        return "legacy_failure"
    if row.get("legacy_status") == "unsupported":
        return "legacy_unsupported"
    return "new_candidate"


def _source_key(row: dict[str, Any]) -> str:
    parts = PurePosixPath(row["relative_path"]).parts
    return parts[0] if parts else ""


def _rank(group: str, row: dict[str, Any]) -> str:
    return hashlib.sha256(f"{group}\0{row['file_location_id']}".encode()).hexdigest()


def _diverse_take(rows: list[dict[str, Any]], count: int, *, group: str) -> list[dict[str, Any]]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[_source_key(row)].append(row)
    for values in by_source.values():
        values.sort(key=lambda row: (not bool(row.get("project_context_paths")), _rank(group, row)))
    chosen: list[dict[str, Any]] = []
    sources = sorted(
        by_source, key=lambda source: hashlib.sha256(f"{group}\0{source}".encode()).hexdigest()
    )
    while len(chosen) < count:
        advanced = False
        for source in sources:
            if by_source[source] and len(chosen) < count:
                chosen.append(by_source[source].pop(0))
                advanced = True
        if not advanced:
            break
    return chosen


def _select(rows: list[dict[str, Any]], target: int, *, group: str) -> list[dict[str, Any]]:
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_bucket[_bucket(row)].append(row)
    chosen: list[dict[str, Any]] = []
    quota = max(1, target // 3)
    for bucket in ("legacy_failure", "legacy_success", "legacy_unsupported", "new_candidate"):
        available = [row for row in by_bucket[bucket] if row not in chosen]
        chosen.extend(
            _diverse_take(available, min(quota, target - len(chosen)), group=f"{group}:{bucket}")
        )
    remaining = [row for row in rows if row not in chosen]
    chosen.extend(_diverse_take(remaining, target - len(chosen), group=f"{group}:fill"))
    return chosen[:target]


def build_smoke_matrix(
    *,
    normalization_input: Path,
    catalog_records: tuple[Path, ...],
    legacy_cad_files: Path,
    legacy_files: Path,
    legacy_outcomes: Path,
    output_directory: Path,
    per_group: int = 12,
) -> SmokeMatrixSummary:
    """Build a bounded matrix without reading any source-file content."""

    if not 1 <= per_group <= 20:
        raise ValueError("per_group must be in [1, 20]")
    catalog = _read_catalogs(catalog_records)
    locations = {(row["logical_root_id"], row["relative_path"]): row for row in catalog}
    contexts: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in catalog:
        if PurePosixPath(row["relative_path"]).suffix.lower() == ".prjpcb":
            contexts[
                (row["logical_root_id"], str(PurePosixPath(row["relative_path"]).parent))
            ].append(row["relative_path"])
    legacy = _legacy_rows(legacy_cad_files, legacy_files, legacy_outcomes)

    candidates: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(normalization_input).to_pylist():
        location = locations.get((row["logical_root_id"], row["relative_path"]))
        if location is None:
            continue
        combined = {**location, **legacy.get((row["logical_root_id"], row["relative_path"]), {})}
        combined["normalization_input_id"] = row["normalization_input_id"]
        candidates[row["file_location_id"]] = combined
    for location in catalog:
        suffix = PurePosixPath(location["relative_path"]).suffix.lower()
        if suffix == ".asc":
            location = dict(location)
            location["normalization_input_id"] = (
                "normalization_probe_" + location["file_location_id"]
            )
            candidates.setdefault(location["file_location_id"], location)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates.values():
        group = _matrix_group(row)
        if group is None:
            continue
        parent = str(PurePosixPath(row["relative_path"]).parent)
        row["project_context_paths"] = sorted(contexts.get((row["logical_root_id"], parent), []))
        grouped[group].append(row)

    selected: list[dict[str, Any]] = []
    for group in DEFAULT_GROUPS:
        selected.extend(_select(grouped[group], per_group, group=group))
    selected.sort(
        key=lambda row: (
            DEFAULT_GROUPS.index(_matrix_group(row) or ""),
            _rank(_matrix_group(row) or "", row),
        )
    )

    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(selected):
        group = _matrix_group(row)
        assert group is not None
        input_fingerprint = stable_fingerprint(
            {
                "snapshot_id": "legacy_import_2026_07",
                "file_location_id": row["file_location_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row.get("path_bytes_b64"),
                "size_bytes": int(row["size_bytes"]),
                "mtime_ns": int(row["mtime_ns"]),
            },
            domain="ecad-corpus.normalization.input-stat/v1",
        )
        output_rows.append(
            {
                "matrix_index": index,
                "normalization_input_id": row["normalization_input_id"],
                "file_location_id": row["file_location_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row.get("path_bytes_b64"),
                "size_bytes": int(row["size_bytes"]),
                "mtime_ns": int(row["mtime_ns"]),
                "matrix_group": group,
                "selection_bucket": _bucket(row),
                "legacy_cad_format": row.get("legacy_cad_format"),
                "legacy_status": row.get("legacy_status"),
                "legacy_success": row.get("legacy_success"),
                "legacy_error_class": row.get("legacy_error_class"),
                "legacy_error_message": row.get("legacy_error_message"),
                "project_context_paths": row["project_context_paths"],
                "input_fingerprint": input_fingerprint,
            }
        )

    matrix_fingerprint = stable_fingerprint(
        [
            {key: value for key, value in row.items() if key != "matrix_index"}
            for row in output_rows
        ],
        domain="ecad-corpus.normalization.smoke-matrix/v1",
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    matrix_path = output_directory / "matrix.parquet"
    plan_path = output_directory / "plan.json"
    if matrix_path.exists() or plan_path.exists():
        existing = json.loads(plan_path.read_text()) if plan_path.exists() else {}
        if existing.get("matrix_fingerprint") != matrix_fingerprint or not matrix_path.exists():
            raise FileExistsError(f"refusing to patch existing smoke plan: {output_directory}")
    else:
        sink = pa.BufferOutputStream()
        pq.write_table(
            pa.Table.from_pylist(output_rows, schema=MATRIX_SCHEMA), sink, compression="zstd"
        )
        atomic_write_bytes(matrix_path, sink.getvalue().to_pybytes())
        counts = {
            group: sum(row["matrix_group"] == group for row in output_rows)
            for group in DEFAULT_GROUPS
        }
        plan = {
            "schema_version": MATRIX_SCHEMA_VERSION,
            "planner_version": PLANNER_VERSION,
            "matrix_fingerprint": matrix_fingerprint,
            "row_count": len(output_rows),
            "per_group": per_group,
            "counts_by_group": counts,
            "selection_buckets": {
                bucket: sum(row["selection_bucket"] == bucket for row in output_rows)
                for bucket in sorted({row["selection_bucket"] for row in output_rows})
            },
            "easyeda_probe_status": "skipped_no_safely_identified_unpacked_board_candidate",
            "source_content_read": False,
        }
        atomic_write_bytes(plan_path, (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())
    plan = json.loads(plan_path.read_text())
    return SmokeMatrixSummary(
        matrix_path,
        plan_path,
        matrix_fingerprint,
        len(output_rows),
        dict(plan["counts_by_group"]),
        plan["easyeda_probe_status"],
    )
