"""Bounded prefix-only signature census for deferred CAD candidates."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.schema.paths import relative_path_bytes
from ecad_corpus.storage import atomic_write_bytes

from .routing import SIGNATURE_BYTES

CENSUS_VERSION = "deferred-prefix-signature-census/v1"


@dataclass(frozen=True, slots=True)
class CensusSummary:
    rows: int
    pads_ascii: int
    output_root: Path


def _runtime_path(root: Path, row: dict[str, Any]) -> Path:
    raw = relative_path_bytes(row["relative_path"], row.get("path_bytes_b64"))
    return Path(os.fsdecode(os.path.join(os.fsencode(root), raw)))


def _signature(prefix: bytes) -> tuple[str, str]:
    upper = prefix.decode("latin-1", errors="ignore").lstrip("\ufeff\x00\r\n\t ").upper()
    low = prefix.lower()
    if upper.startswith("!PADS-") or "!PADS-POWERPCB" in upper[:4096]:
        return "pads_ascii", "pads_header"
    if "ACCEL_ASCII" in upper[:4096] or "P-CAD" in upper[:4096]:
        return "pcad_ascii", "pcad_header"
    if "FILEVERSION[" in upper[:8192] and "PCB[" in upper[:8192]:
        return "geda_pcb", "geda_header"
    if upper.startswith("PCBNEW-BOARD VERSION"):
        return "kicad_legacy_brd", "legacy_kicad_header"
    if b"<eagle" in low or (b"<drawing" in low and b"<board" in low):
        return "eagle_xml", "eagle_xml_marker"
    if b"\x00" in prefix:
        return "binary_or_nul_prefix", "nul_byte"
    return "unknown_text", "no_known_header"


def run_deferred_prefix_census(
    *,
    normalization_input: Path,
    source_roots: dict[str, Path],
    output_root: Path,
    workers: int = 8,
    expected_rows: int = 3209,
) -> CensusSummary:
    """Read at most 64 KiB from each deferred row; never stat, hash, or normalize it."""

    if workers not in range(1, 17):
        raise ValueError("workers must be in [1, 16]")
    all_rows = pq.read_table(normalization_input).to_pylist()
    rows = [row for row in all_rows if not row["legacy_candidate"]]
    if len(rows) != expected_rows:
        raise ValueError(f"expected exactly {expected_rows} deferred rows, found {len(rows)}")
    fingerprint = stable_fingerprint(
        [
            (row["file_location_id"], row["normalization_input_id"], int(row["size_bytes"]))
            for row in rows
        ],
        domain="ecad-corpus.deferred-prefix-census.input/v1",
    )
    success_path = output_root / "success.json"
    if success_path.exists():
        prior = json.loads(success_path.read_text())
        if prior["input_fingerprint"] != fingerprint:
            raise ValueError("existing census has a different input fingerprint")
        return CensusSummary(
            prior["rows"], prior["counts_by_signature"].get("pads_ascii", 0), output_root
        )
    output_root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results: list[dict[str, Any]] = []

    def inspect(row: dict[str, Any]) -> dict[str, Any]:
        root = source_roots[row["logical_root_id"]]
        path = _runtime_path(root, row)
        try:
            with path.open("rb") as stream:
                prefix = stream.read(SIGNATURE_BYTES)
            signature, reason = _signature(prefix)
            error = None
        except OSError as exc:
            prefix = b""
            signature, reason, error = "read_error", "source_read_error", repr(exc)
        return {
            "normalization_input_id": row["normalization_input_id"],
            "file_location_id": row["file_location_id"],
            "logical_root_id": row["logical_root_id"],
            "relative_path": row["relative_path"],
            "suffix": Path(row["relative_path"]).suffix.lower(),
            "size_bytes": int(row["size_bytes"]),
            "prefix_bytes_read": len(prefix),
            "signature": signature,
            "signature_reason": reason,
            "error": error,
        }

    with (output_root / "progress.log").open("a", encoding="utf-8", buffering=1) as log:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(inspect, row) for row in rows]
            for index, future in enumerate(as_completed(futures), 1):
                result = future.result()
                results.append(result)
                if index % 100 == 0 or index == len(rows):
                    counts = Counter(row["signature"] for row in results)
                    event = {
                        "completed": index,
                        "planned": len(rows),
                        "pads_ascii": counts["pads_ascii"],
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    log.write(json.dumps(event, sort_keys=True) + "\n")
                    atomic_write_bytes(
                        output_root / "progress.json",
                        (json.dumps(event, indent=2, sort_keys=True) + "\n").encode(),
                        replace=True,
                    )
    results.sort(key=lambda row: row["normalization_input_id"])
    table = pa.Table.from_pylist(results)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    atomic_write_bytes(output_root / "census.parquet", sink.getvalue().to_pybytes())
    counts = Counter(row["signature"] for row in results)
    extensions = Counter(row["suffix"] for row in results)
    summary = {
        "implementation_version": CENSUS_VERSION,
        "input_fingerprint": fingerprint,
        "rows": len(results),
        "prefix_limit_bytes": SIGNATURE_BYTES,
        "total_prefix_bytes_read": sum(row["prefix_bytes_read"] for row in results),
        "counts_by_signature": dict(sorted(counts.items())),
        "counts_by_suffix": dict(sorted(extensions.items())),
        "read_errors": counts["read_error"],
        "source_content_hashed": False,
        "normalized": 0,
        "runtime_seconds": time.monotonic() - started,
        "workers": workers,
    }
    payload = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    atomic_write_bytes(output_root / "summary.json", payload)
    atomic_write_bytes(success_path, payload)
    return CensusSummary(len(results), counts["pads_ascii"], output_root)
