"""Bounded normalization smoke runner with immutable per-item promotion."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import fingerprint_config, stable_fingerprint
from ecad_corpus.schema.paths import relative_path_bytes
from ecad_corpus.storage import (
    atomic_write_bytes,
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .pcbrnd import (
    PCB_RND_BRIDGE_VERSION,
    PcbRndToolIdentity,
    load_pcbrnd_identity,
    materialize_eagle_binary,
)
from .planning import MATRIX_SCHEMA_VERSION
from .routing import SIGNATURE_BYTES, route_cad_signature
from .transforms import EAGLE_UNDEFINED_LAYER_TRANSFORM, sanitize_eagle_undefined_layers
from .validation import (
    finite_positive_svg_viewbox,
    inspect_kicad_board,
    inspect_legacy_kicad_board,
)

RUNNER_VERSION = "normalization-smoke-v1.2"
RUN_SCHEMA_VERSION = "ecad-corpus.normalization-smoke-run/v1"


@dataclass(frozen=True, slots=True)
class SmokeRunSummary:
    run_root: Path
    run_fingerprint: str
    rows: int
    succeeded: int
    failed: int
    skipped_existing: int


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _tool_version(command: str) -> str:
    result = subprocess.run(
        [command, "version"], capture_output=True, text=True, timeout=30, check=False
    )
    text = (result.stdout or result.stderr).strip()
    if result.returncode != 0 or not text:
        raise RuntimeError(f"cannot query KiCad CLI version: {text or result.returncode}")
    return text.splitlines()[0]


def _source_path(root: Path, row: dict[str, Any]) -> Path:
    raw_relative = relative_path_bytes(row["relative_path"], row.get("path_bytes_b64"))
    raw_path = os.path.join(os.fsencode(root), raw_relative)
    return Path(os.fsdecode(raw_path))


def _run_command(
    command: list[str],
    *,
    timeout: int,
    cwd: Path,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
) -> tuple[int, str, str, float]:
    started = time.monotonic()
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            input=input_text,
            timeout=timeout,
            check=False,
            env=env,
        )
        return (
            result.returncode,
            result.stdout or "",
            result.stderr or "",
            time.monotonic() - started,
        )
    except subprocess.TimeoutExpired as error:
        stdout = (
            error.stdout.decode(errors="replace")
            if isinstance(error.stdout, bytes)
            else (error.stdout or "")
        )
        stderr = (
            error.stderr.decode(errors="replace")
            if isinstance(error.stderr, bytes)
            else (error.stderr or "")
        )
        return 124, stdout, f"{stderr}\ntimeout after {timeout}s", time.monotonic() - started


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, payload: str) -> None:
    atomic_write_bytes(path, payload.encode())


def _isolated_environment(work: Path) -> dict[str, str]:
    environment = os.environ.copy()
    for name, child in (
        ("HOME", "home"),
        ("XDG_CONFIG_HOME", "xdg-config"),
        ("XDG_CACHE_HOME", "xdg-cache"),
        ("XDG_DATA_HOME", "xdg-data"),
        ("TMPDIR", "tmp"),
    ):
        directory = work / child
        directory.mkdir(parents=True, exist_ok=True)
        environment[name] = str(directory)
    return environment


def _export_edges(
    kicad_cli: str,
    board: Path,
    staging: Path,
    timeout: int,
    *,
    env: dict[str, str] | None = None,
) -> tuple[Path | None, dict[str, Any]]:
    validation_dir = staging / "validation"
    validation_dir.mkdir()
    requested = validation_dir / "edge.svg"
    command = [
        kicad_cli,
        "pcb",
        "export",
        "svg",
        "--layers",
        "Edge.Cuts",
        "--black-and-white",
        "--fit-page-to-board",
        "--exclude-drawing-sheet",
        "--mode-single",
        "-o",
        str(requested),
        str(board),
    ]
    returncode, stdout, stderr, runtime = _run_command(
        command, timeout=timeout, cwd=staging, env=env
    )
    _write(validation_dir / "stdout.log", stdout)
    _write(validation_dir / "stderr.log", stderr)
    outputs = sorted(validation_dir.glob("*.svg"))
    edge_svg = outputs[0] if returncode == 0 and outputs else None
    return edge_svg, {
        "command": [*command[:-2], "$BOARD"],
        "returncode": returncode,
        "runtime_seconds": runtime,
    }


def _comparison(legacy_success: bool | None, legacy_status: str | None, success: bool) -> str:
    if legacy_success is True and success:
        return "parity_success"
    if legacy_success is True and not success:
        return "regression_or_stronger_validation"
    if legacy_success is False and success:
        return "recovered_failure"
    if legacy_status == "unsupported" and success:
        return "recovered_unsupported"
    if legacy_success is False and not success:
        return "persistent_failure"
    if legacy_status == "unsupported" and not success:
        return "persistent_unsupported"
    return "new_candidate_success" if success else "new_candidate_failure"


def _attempt_one(
    row: dict[str, Any],
    *,
    source_roots: dict[str, Path],
    run_root: Path,
    kicad_cli: str,
    tool_version: str,
    config_fingerprint: str,
    timeout: int,
    scratch_root: Path,
    pcb_rnd: str | None = None,
    pcb_rnd_identity: PcbRndToolIdentity | None = None,
) -> tuple[dict[str, Any], bool]:
    attempt_id = (
        "normalization_attempt_"
        + stable_fingerprint(
            {
                "subject_id": row["file_location_id"],
                "input": row["input_fingerprint"],
                "config": config_fingerprint,
            },
            domain="ecad-corpus.normalization.attempt/v1",
        )[:32]
    )
    destination = run_root / "items" / attempt_id
    manifest_path = destination / "attempt.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("attempt_id") != attempt_id
            or manifest.get("config_fingerprint") != config_fingerprint
        ):
            raise ValueError(f"existing attempt does not match expected fingerprint: {destination}")
        return manifest, True
    root = source_roots.get(row["logical_root_id"])
    if root is None:
        raise ValueError(f"no runtime source root for {row['logical_root_id']}")
    source = _source_path(root, row)
    staging = create_staging_directory(destination)
    working = scratch_root / attempt_id
    if working.exists():
        shutil.rmtree(working)
    working.mkdir(parents=True)
    environment = _isolated_environment(working)
    started_at = _utc_now()
    started = time.monotonic()
    command_record: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    output_sha256: str | None = None
    artifact_uri: str | None = None
    reason_code = "unknown"
    success = False
    error_type: str | None = None
    error_message: str | None = None
    transform: dict[str, Any] | None = None
    bridge_record: dict[str, Any] | None = None
    try:
        with source.open("rb") as stream:
            prefix = stream.read(SIGNATURE_BYTES)
        route = route_cad_signature(row["relative_path"], prefix)
        board_for_validation: Path | None = None
        if route.detected_format in {"kicad_native", "kicad_legacy_brd"}:
            board_for_validation = source
        elif route.materializer == "pcb_rnd":
            if pcb_rnd is None or pcb_rnd_identity is None:
                reason_code = "pcb_rnd_unavailable"
                error_type = reason_code
                error_message = "Eagle binary route requires configured pcb-rnd provenance"
            else:
                bridge = materialize_eagle_binary(
                    command=pcb_rnd,
                    source=source,
                    working=working,
                    timeout=timeout,
                    run_command=_run_command,
                    environment=environment,
                )
                _write(working / "pcb_rnd_stdout.log", bridge.stdout)
                _write(working / "pcb_rnd_stderr.log", bridge.stderr)
                bridge_record = {
                    "implementation_version": PCB_RND_BRIDGE_VERSION,
                    "status": "succeeded" if bridge.succeeded else "failed",
                    "reason_code": bridge.reason_code,
                    "command": bridge.command,
                    "returncode": bridge.returncode,
                    "runtime_seconds": bridge.runtime_seconds,
                    "kicad_artifact": "board.kicad_pcb" if bridge.board_path else None,
                    "kicad_sha256": _sha256(bridge.board_path) if bridge.board_path else None,
                    "native_artifact": "board.lht" if bridge.native_path else None,
                    "native_sha256": _sha256(bridge.native_path) if bridge.native_path else None,
                }
                command_record = bridge_record
                if not bridge.succeeded:
                    reason_code = bridge.reason_code
                    error_type = bridge.reason_code
                    error_message = (bridge.stderr or bridge.stdout or bridge.reason_code)[-4000:]
                else:
                    board_for_validation = bridge.board_path
        elif route.materializer == "kicad_cli":
            output = working / "board.kicad_pcb"
            report = working / "import_report.json"
            command = [
                kicad_cli,
                "pcb",
                "import",
                "--format",
                str(route.importer_format),
                "--output",
                str(output),
                "--report-format",
                "json",
                "--report-file",
                str(report),
                str(source),
            ]
            returncode, stdout, stderr, command_runtime = _run_command(
                command, timeout=timeout, cwd=working, env=environment
            )
            _write(working / "stdout.log", stdout)
            _write(working / "stderr.log", stderr)
            command_record = {
                "command": [*command[:-1], "$SOURCE"],
                "returncode": returncode,
                "runtime_seconds": command_runtime,
            }
            if returncode != 0:
                reason_code = "import_timeout" if returncode == 124 else "kicad_import_failed"
                error_type = reason_code
                error_message = (stderr or stdout or f"return code {returncode}")[-4000:]
            elif not output.is_file() or output.stat().st_size == 0:
                reason_code = "kicad_import_no_output"
                error_type = reason_code
                error_message = "KiCad returned success without a nonempty board"
            else:
                if route.detected_format == "eagle_xml":
                    transform = sanitize_eagle_undefined_layers(output).to_dict()
                board_for_validation = output
        else:
            reason_code = "unsupported_detected_format"
            error_type = reason_code
            error_message = f"{route.detected_format}: {route.reason}"

        edge_record = None
        if board_for_validation is not None:
            edge_svg, edge_record = _export_edges(
                kicad_cli, board_for_validation, working, timeout, env=environment
            )
            result = (
                inspect_legacy_kicad_board(board_for_validation, edge_svg=edge_svg)
                if route.detected_format == "kicad_legacy_brd"
                else inspect_kicad_board(board_for_validation, edge_svg=edge_svg)
            )
            validation = result.to_dict()
            validation["edge_svg_viewbox_valid"] = bool(
                edge_svg and finite_positive_svg_viewbox(edge_svg)
            )
            if edge_record["returncode"] != 0:
                reason_code = "edge_export_failed"
                error_type = reason_code
                error_message = "KiCad Edge.Cuts export failed"
            elif not validation["edge_svg_viewbox_valid"]:
                reason_code = "edge_export_invalid_svg"
                error_type = reason_code
                error_message = "Edge.Cuts export did not have a finite positive SVG viewBox"
            elif not result.valid:
                reason_code = result.reason_code
                error_type = "post_import_validation_failed"
                error_message = result.reason_code
            else:
                success = True
                reason_code = "validated"
                error_type = None
                error_message = None
                if board_for_validation != source:
                    output_sha256 = _sha256(board_for_validation)
                    artifact_uri = f"ecad-artifact://normalization/{attempt_id}/board.kicad_pcb"
        manifest = {
            "schema_version": RUN_SCHEMA_VERSION,
            "attempt_id": attempt_id,
            "subject_id": row["file_location_id"],
            "implementation": (
                "pcb-rnd-eagle-binary-kicad-bridge"
                if route.materializer == "pcb_rnd"
                else "kicad-cli-signature-routed-smoke"
            ),
            "implementation_version": (
                PCB_RND_BRIDGE_VERSION if route.materializer == "pcb_rnd" else RUNNER_VERSION
            ),
            "input_fingerprint": row["input_fingerprint"],
            "config_fingerprint": config_fingerprint,
            "status": "succeeded" if success else "failed",
            "reason_code": reason_code,
            "error_type": error_type,
            "error_message": error_message,
            "artifact_uri": artifact_uri,
            "created_at": started_at,
            "runtime_seconds": time.monotonic() - started,
            "tool_versions": {
                "kicad-cli": tool_version,
                "python": platform.python_version(),
                **({"pcb-rnd": pcb_rnd_identity.version} if pcb_rnd_identity is not None else {}),
            },
            "runtime_provenance": {
                "hostname": platform.node(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            },
            "source": {
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "size_bytes": row["size_bytes"],
                "mtime_ns": row["mtime_ns"],
                "source_content_sha256": row.get("content_sha256"),
            },
            "matrix_group": row["matrix_group"],
            "selection_bucket": row["selection_bucket"],
            "project_context_paths": row["project_context_paths"],
            "content_location_count": row.get("content_location_count"),
            "route": {
                "detected_format": route.detected_format,
                "importer_format": route.importer_format,
                "confidence": route.confidence,
                "reason": route.reason,
                "materializer": route.materializer,
            },
            "command": command_record,
            "bridge": bridge_record,
            "transform": transform,
            "edge_export": edge_record,
            "validation": validation,
            "normalized_sha256": output_sha256,
            "legacy": {
                "cad_format": row.get("legacy_cad_format"),
                "status": row.get("legacy_status"),
                "success": row.get("legacy_success"),
                "error_class": row.get("legacy_error_class"),
                "error_message": row.get("legacy_error_message"),
            },
            "legacy_comparison": _comparison(
                row.get("legacy_success"), row.get("legacy_status"), success
            ),
            "unsupported_source_copied": False,
            "source_modified": False,
            "isolated_runtime": True,
            "scratch_promoted": False,
        }
        for child in working.iterdir():
            if child.name in {"home", "xdg-config", "xdg-cache", "xdg-data", "tmp"}:
                continue
            target = staging / child.name
            if child.is_dir():
                shutil.copytree(child, target)
            else:
                shutil.copy2(child, target)
        _write(staging / "attempt.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        shutil.rmtree(working, ignore_errors=True)
        return manifest, False
    except BaseException:
        discard_staging_directory(staging)
        shutil.rmtree(working, ignore_errors=True)
        raise


def _attempt_table(rows: list[dict[str, Any]]) -> pa.Table:
    flattened = []
    for row in rows:
        validation = row.get("validation") or {}
        route = row["route"]
        flattened.append(
            {
                "attempt_id": row["attempt_id"],
                "subject_id": row["subject_id"],
                "matrix_group": row["matrix_group"],
                "selection_bucket": row["selection_bucket"],
                "detected_format": route["detected_format"],
                "route_confidence": route["confidence"],
                "importer_format": route["importer_format"],
                "status": row["status"],
                "reason_code": row["reason_code"],
                "runtime_seconds": row["runtime_seconds"],
                "legacy_status": row["legacy"]["status"],
                "legacy_success": row["legacy"]["success"],
                "legacy_comparison": row["legacy_comparison"],
                "artifact_uri": row["artifact_uri"],
                "normalized_sha256": row["normalized_sha256"],
                "materializer": route.get("materializer"),
                "materialization_status": (row.get("bridge") or {}).get("status"),
                "materialization_reason_code": (row.get("bridge") or {}).get("reason_code"),
                "bridge_kicad_sha256": (row.get("bridge") or {}).get("kicad_sha256"),
                "bridge_native_sha256": (row.get("bridge") or {}).get("native_sha256"),
                "transform_version": (row.get("transform") or {}).get("transform"),
                "transform_patch_count": (row.get("transform") or {}).get("patch_count"),
                "transform_pre_sha256": (row.get("transform") or {}).get("pre_sha256"),
                "transform_post_sha256": (row.get("transform") or {}).get("post_sha256"),
                "footprint_count": validation.get("footprint_count"),
                "pad_count": validation.get("pad_count"),
                "edge_primitive_count": validation.get("edge_primitive_count"),
                "outline_component_count": validation.get("outline_component_count"),
                "panelization_label": validation.get("panelization_label"),
                "tool_version": row["tool_versions"]["kicad-cli"],
            }
        )
    return pa.Table.from_pylist(sorted(flattened, key=lambda value: value["attempt_id"]))


def _render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Normalization smoke report",
        "",
        f"- Run fingerprint: `{summary['run_fingerprint']}`",
        f"- Tool: KiCad CLI `{summary['tool_versions']['kicad-cli']}`",
        f"- Outcomes: {summary['succeeded']} succeeded / {summary['failed']} failed / {summary['rows']} total",
        f"- Recommendation: **{summary['recommendation']['decision']}** — {summary['recommendation']['reason']}",
        "",
        "## Outcomes by planned group",
        "",
        "| Group | Succeeded | Failed |",
        "|---|---:|---:|",
    ]
    for group, counts in summary["counts_by_group"].items():
        lines.append(f"| {group} | {counts.get('succeeded', 0)} | {counts.get('failed', 0)} |")
    lines.extend(["", "## Legacy comparison", ""])
    for comparison, count in summary["legacy_comparisons"].items():
        lines.append(f"- `{comparison}`: {count}")
    lines.extend(["", "## Detected formats", ""])
    for detected_format, count in summary["counts_by_detected_format"].items():
        lines.append(f"- `{detected_format}`: {count}")
    lines.extend(
        [
            "",
            "## Safety",
            "",
            "The run was hard-bounded to 160 rows, did not hash source content, did not copy unsupported",
            "inputs, did not modify source files, and retained panelization only as a non-destructive label.",
            "",
        ]
    )
    return "\n".join(lines)


def run_smoke_matrix(
    *,
    matrix_path: Path,
    run_root: Path,
    source_roots: dict[str, Path],
    kicad_cli: str,
    timeout: int = 300,
    workers: int = 1,
    scratch_root: Path | None = None,
    pcb_rnd: str | None = None,
    pcb_rnd_package_manifest: Path | None = None,
) -> SmokeRunSummary:
    """Run exactly the supplied bounded matrix, resuming immutable item attempts."""

    matrix = pq.read_table(matrix_path)
    metadata = matrix.schema.metadata or {}
    if metadata.get(b"ecad_corpus.schema", b"").decode() != MATRIX_SCHEMA_VERSION:
        raise ValueError("unexpected or missing normalization smoke matrix schema")
    rows = matrix.to_pylist()
    if not rows or len(rows) > 160:
        raise ValueError("smoke matrix must contain 1..160 rows; refusing an unbounded run")
    if workers not in range(1, 9):
        raise ValueError("workers must be in [1, 8]")
    if scratch_root is None:
        raise ValueError("an explicit node-local scratch_root is required")
    scratch_root.mkdir(parents=True, exist_ok=True)
    tool_version = _tool_version(kicad_cli)
    if (pcb_rnd is None) != (pcb_rnd_package_manifest is None):
        raise ValueError("pcb_rnd and pcb_rnd_package_manifest must be configured together")
    pcb_rnd_identity = (
        load_pcbrnd_identity(pcb_rnd, pcb_rnd_package_manifest)
        if pcb_rnd is not None and pcb_rnd_package_manifest is not None
        else None
    )
    config_fingerprint = fingerprint_config(
        {
            "stage": "normalization",
            "implementation_version": RUNNER_VERSION,
            "tool": {"name": "kicad-cli", "version": tool_version},
            "timeout_seconds": timeout,
            "signature_bytes": SIGNATURE_BYTES,
            "validation": "kicad-structure-edge-svg-v2-with-legacy-kicad",
            "transforms": [EAGLE_UNDEFINED_LAYER_TRANSFORM],
            "optional_bridges": (
                {
                    "implementation": PCB_RND_BRIDGE_VERSION,
                    "tool": pcb_rnd_identity.to_dict(),
                }
                if pcb_rnd_identity is not None
                else None
            ),
            "isolated_node_local_scratch": True,
            "unsupported_copy": False,
        }
    )
    matrix_fingerprint = stable_fingerprint(
        [{key: value for key, value in row.items() if key != "matrix_index"} for row in rows],
        domain="ecad-corpus.normalization.smoke-matrix/v1",
    )
    run_fingerprint = stable_fingerprint(
        {"matrix_fingerprint": matrix_fingerprint, "config_fingerprint": config_fingerprint},
        domain="ecad-corpus.normalization.smoke-run/v1",
    )
    success_path = run_root / "success.json"
    if success_path.exists():
        prior = json.loads(success_path.read_text())
        if prior.get("run_fingerprint") != run_fingerprint:
            raise ValueError("run root already contains a different completed fingerprint")
        return SmokeRunSummary(
            run_root,
            run_fingerprint,
            prior["rows"],
            prior["succeeded"],
            prior["failed"],
            prior["rows"],
        )
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "items").mkdir(exist_ok=True)
    run_started = time.monotonic()
    manifests: list[dict[str, Any]] = []
    skipped = 0
    progress_log = (run_root / "progress.log").open("a", encoding="utf-8", buffering=1)
    events_log = (run_root / "progress.events.jsonl").open("a", encoding="utf-8", buffering=1)

    def record_completion(row: dict[str, Any], manifest: dict[str, Any], was_skipped: bool) -> None:
        nonlocal skipped
        manifests.append(manifest)
        skipped += int(was_skipped)
        counts = Counter(value["status"] for value in manifests)
        event = {
            "completed": len(manifests),
            "planned": len(rows),
            "subject_id": row["file_location_id"],
            "matrix_group": row["matrix_group"],
            "status": manifest["status"],
            "reason_code": manifest["reason_code"],
            "runtime_seconds": manifest["runtime_seconds"],
            "skipped_existing": was_skipped,
            "updated_at": _utc_now(),
        }
        line = (
            f"{event['updated_at']} [{len(manifests)}/{len(rows)}] {row['matrix_group']} "
            f"{manifest['status']} {manifest['reason_code']} subject={row['file_location_id']}"
        )
        progress_log.write(line + "\n")
        events_log.write(json.dumps(event, sort_keys=True) + "\n")
        progress = {
            "planned": len(rows),
            "completed": len(manifests),
            "succeeded": counts["succeeded"],
            "failed": counts["failed"],
            "skipped_existing": skipped,
            "current_subject_id": row["file_location_id"],
            "workers": workers,
            "updated_at": event["updated_at"],
        }
        atomic_write_bytes(
            run_root / "progress.json",
            (json.dumps(progress, indent=2, sort_keys=True) + "\n").encode(),
            replace=True,
        )
        print(line, flush=True)

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _attempt_one,
                    row,
                    source_roots=source_roots,
                    run_root=run_root,
                    kicad_cli=kicad_cli,
                    tool_version=tool_version,
                    config_fingerprint=config_fingerprint,
                    timeout=timeout,
                    scratch_root=scratch_root,
                    pcb_rnd=pcb_rnd,
                    pcb_rnd_identity=pcb_rnd_identity,
                ): row
                for row in rows
            }
            for future in as_completed(futures):
                manifest, was_skipped = future.result()
                record_completion(futures[future], manifest, was_skipped)
    finally:
        progress_log.close()
        events_log.close()

    table = _attempt_table(manifests)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    atomic_write_bytes(run_root / "attempts.parquet", sink.getvalue().to_pybytes())
    comparisons = Counter(row["legacy_comparison"] for row in manifests)
    reasons = Counter(row["reason_code"] for row in manifests)
    statuses = Counter(row["status"] for row in manifests)
    formats = Counter(row["route"]["detected_format"] for row in manifests)
    runtimes = [float(row["runtime_seconds"]) for row in manifests]
    by_group: dict[str, dict[str, int]] = {}
    for group in sorted({row["matrix_group"] for row in manifests}):
        group_counts = Counter(row["status"] for row in manifests if row["matrix_group"] == group)
        by_group[group] = dict(sorted(group_counts.items()))
    regression_count = comparisons["regression_or_stronger_validation"]
    lock_warnings = 0
    for log_path in (run_root / "items").glob("*/**/*.log"):
        text = log_path.read_text(encoding="utf-8", errors="replace").lower()
        lock_warnings += sum(text.count(token) for token in ("lock warning", "failed to lock"))
    recommendation = {
        "decision": "hold_full_run",
        "reason": (
            f"adjudicate {regression_count} legacy-success regressions and review format-specific "
            "validation failures before expanding beyond this bounded smoke"
            if regression_count
            else "review the bounded format-specific failures before expanding beyond this smoke"
        ),
    }
    summary = {
        "schema_version": RUN_SCHEMA_VERSION,
        "run_fingerprint": run_fingerprint,
        "matrix_fingerprint": matrix_fingerprint,
        "config_fingerprint": config_fingerprint,
        "rows": len(rows),
        "succeeded": statuses["succeeded"],
        "failed": statuses["failed"],
        "counts_by_reason": dict(sorted(reasons.items())),
        "counts_by_detected_format": dict(sorted(formats.items())),
        "counts_by_group": by_group,
        "legacy_comparisons": dict(sorted(comparisons.items())),
        "tool_versions": {
            "kicad-cli": tool_version,
            "python": platform.python_version(),
            **({"pcb-rnd": pcb_rnd_identity.version} if pcb_rnd_identity else {}),
        },
        "runtime_seconds": {
            "wall": time.monotonic() - run_started,
            "total_item_seconds": sum(runtimes),
            "mean": sum(runtimes) / len(runtimes),
            "max": max(runtimes),
            "throughput_items_per_second": len(rows) / (time.monotonic() - run_started),
        },
        "executor": {
            "workers": workers,
            "scratch_mode": "node_local_per_attempt",
            "isolated_home_xdg_tmp": True,
            "child_max_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "lock_warning_count": lock_warnings,
        },
        "recommendation": recommendation,
        "safety": {
            "bounded_max_rows": 160,
            "source_content_hashing": False,
            "unsupported_source_copies": False,
            "source_modification": False,
            "panelization_labels_destructive": False,
        },
        "completed_at": _utc_now(),
    }
    atomic_write_bytes(
        run_root / "summary.json", (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    )
    atomic_write_bytes(run_root / "report.md", _render_report(summary).encode())
    atomic_write_bytes(
        run_root / "success.json", (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    )
    return SmokeRunSummary(
        run_root, run_fingerprint, len(rows), statuses["succeeded"], statuses["failed"], skipped
    )
