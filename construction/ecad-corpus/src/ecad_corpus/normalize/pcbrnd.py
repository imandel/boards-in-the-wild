"""Versioned pcb-rnd bridge for pre-Eagle-6 binary board files.

The bridge is deliberately narrow: callers must signature-route a source as Eagle binary,
and the generated KiCad board still passes the ordinary KiCad structural and Edge.Cuts
validation. pcb-rnd warnings never constitute success by themselves.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

PCB_RND_BRIDGE_VERSION = "pcb-rnd-eagle-binary-to-kicad/v1"
_LOAD_FAILURE_MARKERS = (
    "FAILED TO LOAD",
    "IO error during load pcb",
    "unknown/invalid file format",
)


@dataclass(frozen=True, slots=True)
class PcbRndToolIdentity:
    version: str
    executable_sha256: str
    package_manifest_sha256: str
    package_manifest: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PcbRndBridgeResult:
    succeeded: bool
    reason_code: str
    returncode: int
    runtime_seconds: float
    command: list[str]
    stdout: str
    stderr: str
    board_path: Path | None
    native_path: Path | None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pcbrnd_identity(command: str, package_manifest_path: Path) -> PcbRndToolIdentity:
    """Preflight pcb-rnd and load a path-independent, checksummed package manifest."""

    manifest_bytes = package_manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "ecad-tool/v1":
        raise ValueError("pcb-rnd package manifest must use ecad-tool/v1")
    if manifest.get("tool") != "pcb-rnd":
        raise ValueError("pcb-rnd package manifest has the wrong tool identity")
    result = subprocess.run(
        [command, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    version = (result.stdout or result.stderr).strip().splitlines()
    if result.returncode != 0 or not version:
        raise RuntimeError(f"cannot query pcb-rnd version: {result.returncode}")
    expected = str(manifest.get("version") or "")
    if expected and expected not in version[0]:
        raise ValueError(f"pcb-rnd version mismatch: expected {expected!r}, got {version[0]!r}")
    executable = Path(command)
    if not executable.is_file():
        raise ValueError(f"pcb-rnd command must be a regular file for provenance: {command}")
    return PcbRndToolIdentity(
        version=version[0],
        executable_sha256=_sha256(executable),
        package_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        package_manifest=manifest,
    )


def materialize_eagle_binary(
    *,
    command: str,
    source: Path,
    working: Path,
    timeout: int,
    run_command: Callable[..., tuple[int, str, str, float]],
    environment: dict[str, str] | None = None,
) -> PcbRndBridgeResult:
    """Convert one signature-confirmed Eagle binary board through pcb-rnd.

    pcb-rnd batch mode may return zero and save an empty default board after a load error.
    Therefore explicit load-error markers and both nonempty outputs are required.
    """

    board = working / "board.kicad_pcb"
    native = working / "board.lht"
    batch = (
        "SaveTo(LayoutAs, board.kicad_pcb, kicad)\nSaveTo(LayoutAs, board.lht, lihata)\nquit()\n"
    )
    argv = [command, "--hid", "batch", str(source)]
    started = time.monotonic()
    returncode, stdout, stderr, runtime = run_command(
        argv,
        timeout=timeout,
        cwd=working,
        env=environment,
        input_text=batch,
    )
    runtime = max(runtime, time.monotonic() - started)
    combined = f"{stdout}\n{stderr}"
    load_failed = any(marker in combined for marker in _LOAD_FAILURE_MARKERS)
    board_ok = board.is_file() and board.stat().st_size > 0
    native_ok = native.is_file() and native.stat().st_size > 0
    if returncode == 124:
        reason = "pcb_rnd_timeout"
    elif returncode != 0:
        reason = "pcb_rnd_failed"
    elif load_failed:
        reason = "pcb_rnd_load_failed"
    elif not board_ok or not native_ok:
        reason = "pcb_rnd_conversion_no_output"
    else:
        reason = "pcb_rnd_materialized"
    succeeded = reason == "pcb_rnd_materialized"
    if not succeeded:
        # pcb-rnd may save its empty default board after a failed load. Keep logs and
        # structured failure evidence, but never promote those files as artifacts.
        board.unlink(missing_ok=True)
        native.unlink(missing_ok=True)
    return PcbRndBridgeResult(
        succeeded=succeeded,
        reason_code=reason,
        returncode=returncode,
        runtime_seconds=runtime,
        command=[command, "--hid", "batch", "$SOURCE"],
        stdout=stdout,
        stderr=stderr,
        board_path=board if succeeded else None,
        native_path=native if succeeded else None,
    )
