"""Machine-readable durable progress snapshots and append-only observations."""

from __future__ import annotations

import errno
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .atomic import PromotionRefusedError, atomic_write_bytes, fsync_directory
from .serialization import canonical_json_bytes


class ProgressConflictError(PromotionRefusedError):
    """An append-only observation was given a conflicting duplicate identity."""


def write_progress_snapshot(path: Path, snapshot: Mapping[str, Any]) -> None:
    """Atomically replace a complete JSON progress snapshot, never a partial file."""

    atomic_write_bytes(path, canonical_json_bytes(dict(snapshot)), replace=True)


def append_progress_observation(path: Path, observation: Mapping[str, Any]) -> None:
    """Append one JSONL observation with a single ``O_APPEND`` write then fsync.

    This is appropriate for an owned local file.  Multi-host append ordering and
    object-store append behavior are intentionally outside this local backend's
    guarantee; callers needing those semantics should use a coordinator/backend.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json_bytes(dict(observation)) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        offset = 0
        while offset < len(line):
            written = os.write(descriptor, line[offset:])
            if written == 0:
                raise OSError(errno.EIO, "zero-byte append write")
            offset += written
        try:
            os.fsync(descriptor)
        except OSError as error:
            if error.errno not in {errno.EINVAL, errno.ENOTSUP, errno.EROFS}:
                raise
    finally:
        os.close(descriptor)
    fsync_directory(path.parent)
