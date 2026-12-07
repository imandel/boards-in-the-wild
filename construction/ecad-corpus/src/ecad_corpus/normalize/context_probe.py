"""Bounded Altium project-context A/B probe."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.schema.paths import relative_path_bytes
from ecad_corpus.storage import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .runner import _export_edges, _isolated_environment
from .validation import finite_positive_svg_viewbox, inspect_kicad_board

PROBE_VERSION = "altium-project-context-probe/v1"


def _path(root: Path, relative: str, encoded: str | None = None) -> Path:
    raw = relative_path_bytes(relative, encoded)
    return Path(os.fsdecode(os.path.join(os.fsencode(root), raw)))


def _version(tool: str) -> str:
    result = subprocess.run([tool, "version"], capture_output=True, text=True, timeout=30)
    return (result.stdout or result.stderr).strip().splitlines()[0]


def run_altium_context_probe(
    *,
    matrix_path: Path,
    source_roots: dict[str, Path],
    output_root: Path,
    scratch_root: Path,
    tools: tuple[str, ...],
    sample_size: int = 4,
    timeout: int = 300,
) -> Path:
    """Compare isolated PcbDoc import with the same file plus recorded PrjPcb siblings."""

    matrix = pq.read_table(matrix_path).to_pylist()
    candidates = [
        row
        for row in matrix
        if row["matrix_group"] == "altium_pcbdoc" and row["project_context_paths"]
    ]
    candidates.sort(key=lambda row: (row["legacy_success"] is not False, row["file_location_id"]))
    failures = [row for row in candidates if row["legacy_success"] is False][: sample_size // 2]
    successes = [row for row in candidates if row["legacy_success"] is True][
        : sample_size - len(failures)
    ]
    selected = failures + successes
    if len(selected) != sample_size:
        raise ValueError(f"could not select {sample_size} context-bearing Altium rows")
    versions = tuple((tool, _version(tool)) for tool in tools)
    fingerprint = stable_fingerprint(
        {
            "implementation": PROBE_VERSION,
            "subjects": [
                (row["file_location_id"], row["input_fingerprint"], row["project_context_paths"])
                for row in selected
            ],
            "tools": [version for _, version in versions],
        },
        domain="ecad-corpus.altium-context-probe/v1",
    )
    if (output_root / "success.json").exists():
        prior = json.loads((output_root / "success.json").read_text())
        if prior["fingerprint"] != fingerprint:
            raise ValueError("existing Altium context probe has another fingerprint")
        return output_root
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    scratch_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        for row in selected:
            root = source_roots[row["logical_root_id"]]
            source = _path(root, row["relative_path"], row.get("path_bytes_b64"))
            for tool, version in versions:
                for mode in ("alone", "with_project_context"):
                    attempt_key = hashlib.sha256(
                        f"{row['file_location_id']}\0{version}\0{mode}".encode()
                    ).hexdigest()[:20]
                    work = scratch_root / attempt_key
                    shutil.rmtree(work, ignore_errors=True)
                    work.mkdir()
                    environment = _isolated_environment(work)
                    staged_source = work / source.name
                    shutil.copy2(source, staged_source)
                    companions: list[dict[str, Any]] = []
                    if mode == "with_project_context":
                        for relative in row["project_context_paths"]:
                            companion_source = _path(root, relative)
                            companion_target = work / Path(relative).name
                            if companion_target == staged_source:
                                continue
                            shutil.copy2(companion_source, companion_target)
                            companions.append(
                                {
                                    "relative_path": relative,
                                    "staged_name": companion_target.name,
                                    "size_bytes": companion_target.stat().st_size,
                                }
                            )
                    output = work / "board.kicad_pcb"
                    report = work / "import_report.json"
                    command = [
                        tool,
                        "pcb",
                        "import",
                        "--format",
                        "altium",
                        "--output",
                        str(output),
                        "--report-format",
                        "json",
                        "--report-file",
                        str(report),
                        str(staged_source),
                    ]
                    attempt_started = time.monotonic()
                    process = subprocess.run(
                        command,
                        cwd=work,
                        env=environment,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                        check=False,
                    )
                    import_ok = (
                        process.returncode == 0 and output.is_file() and output.stat().st_size > 0
                    )
                    validation: dict[str, Any] | None = None
                    success = False
                    reason = "kicad_import_failed"
                    if import_ok:
                        edge, edge_record = _export_edges(
                            tool, output, work, timeout, env=environment
                        )
                        inspected = inspect_kicad_board(output, edge_svg=edge)
                        validation = inspected.to_dict()
                        validation["edge_svg_viewbox_valid"] = bool(
                            edge and finite_positive_svg_viewbox(edge)
                        )
                        success = bool(
                            edge_record["returncode"] == 0
                            and inspected.valid
                            and validation["edge_svg_viewbox_valid"]
                        )
                        reason = "validated" if success else inspected.reason_code
                    result = {
                        "subject_id": row["file_location_id"],
                        "relative_path": row["relative_path"],
                        "legacy_success": row["legacy_success"],
                        "mode": mode,
                        "tool_version": version,
                        "success": success,
                        "reason_code": reason,
                        "returncode": process.returncode,
                        "runtime_seconds": time.monotonic() - attempt_started,
                        "companions": companions,
                        "companion_count": len(companions),
                        "staged_source_size_bytes": staged_source.stat().st_size,
                        "normalized_sha256": hashlib.sha256(output.read_bytes()).hexdigest()
                        if output.is_file()
                        else None,
                        "validation": validation,
                        "stderr": process.stderr[-2000:],
                    }
                    results.append(result)
                    item = staging / "items" / attempt_key
                    item.mkdir(parents=True)
                    (item / "attempt.json").write_text(
                        json.dumps(result, indent=2, sort_keys=True) + "\n"
                    )
                    if output.is_file():
                        shutil.copy2(output, item / "board.kicad_pcb")
                    shutil.rmtree(work, ignore_errors=True)
        flat = [
            {
                **{
                    key: value
                    for key, value in row.items()
                    if key not in {"companions", "validation"}
                },
                "companions_json": json.dumps(row["companions"], sort_keys=True),
                "validation_json": json.dumps(row["validation"], sort_keys=True),
            }
            for row in results
        ]
        sink = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist(flat), sink, compression="zstd")
        (staging / "results.parquet").write_bytes(sink.getvalue().to_pybytes())
        paired_changes = []
        for subject in sorted({row["subject_id"] for row in results}):
            for version in sorted({row["tool_version"] for row in results}):
                pair = {
                    row["mode"]: row
                    for row in results
                    if row["subject_id"] == subject and row["tool_version"] == version
                }
                paired_changes.append(
                    {
                        "subject_id": subject,
                        "tool_version": version,
                        "alone_success": pair["alone"]["success"],
                        "context_success": pair["with_project_context"]["success"],
                        "changed": pair["alone"]["success"]
                        != pair["with_project_context"]["success"],
                    }
                )
        summary = {
            "implementation_version": PROBE_VERSION,
            "fingerprint": fingerprint,
            "subjects": len(selected),
            "attempts": len(results),
            "tool_versions": [version for _, version in versions],
            "paired_changes": paired_changes,
            "context_changed_outcome_count": sum(row["changed"] for row in paired_changes),
            "runtime_seconds": time.monotonic() - started,
            "source_hashing": False,
            "bounded_companions_only": True,
        }
        payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        (staging / "summary.json").write_text(payload)
        (staging / "success.json").write_text(payload)
        promote_directory(staging, output_root)
        return output_root
    except BaseException:
        discard_staging_directory(staging)
        raise
