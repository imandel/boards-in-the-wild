"""Runtime-only logical-root bindings for manifest-bound photo experiments."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any


def parse_root_bindings(values: Iterable[str]) -> dict[str, Path]:
    """Parse repeated ``logical_root_id=/runtime/path`` CLI values."""

    roots: dict[str, Path] = {}
    for value in values:
        logical_root_id, separator, raw_path = value.partition("=")
        if not separator or not logical_root_id or not raw_path:
            raise ValueError(f"invalid root binding {value!r}; expected LOGICAL_ID=/path")
        if logical_root_id in roots:
            raise ValueError(f"duplicate logical root binding: {logical_root_id}")
        roots[logical_root_id] = Path(raw_path)
    if not roots:
        raise ValueError("at least one logical root binding is required")
    return roots


def _safe_relative_path(value: Any) -> PurePosixPath:
    relative = PurePosixPath(str(value))
    if relative.is_absolute() or not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"unsafe catalog relative path: {value!r}")
    return relative


def lexical_source_path(
    row: Mapping[str, Any],
    roots: Mapping[str, Path],
    *,
    path_field: str = "source_photo_path",
) -> Path:
    """Resolve one manifested row without discovering or resolving adjacent paths."""

    logical_root_id = str(row["logical_root_id"])
    root = roots.get(logical_root_id)
    if root is None:
        raise RuntimeError(f"unconfigured logical root: {logical_root_id}")
    relative = _safe_relative_path(row["relative_path"])
    expected = root.joinpath(*relative.parts)
    recorded = row.get(path_field)
    if recorded not in (None, "") and Path(str(recorded)) != expected:
        raise RuntimeError(f"lexical containment mismatch: {recorded}")
    return expected


def validate_catalog_source(
    row: Mapping[str, Any],
    roots: Mapping[str, Path],
    *,
    path_field: str = "source_photo_path",
) -> Path:
    """Validate one exact manifested regular file against its catalog stat fingerprint."""

    source = lexical_source_path(row, roots, path_field=path_field)
    metadata = os.stat(source, follow_symlinks=False)
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"not a regular file: {source}")
    if metadata.st_size != int(row["catalog_size_bytes"]):
        raise RuntimeError(f"catalog size drift: {source}")
    if metadata.st_mtime_ns != int(row["catalog_mtime_ns"]):
        raise RuntimeError(f"catalog mtime drift: {source}")
    return source


def split_registered_path(value: str | Path, roots: Mapping[str, Path]) -> tuple[str, str]:
    """Crosswalk a legacy absolute claim through explicitly supplied root bindings."""

    source = Path(value)
    matches: list[tuple[int, str, Path]] = []
    for logical_root_id, root in roots.items():
        try:
            relative = source.relative_to(root)
        except ValueError:
            continue
        if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
            continue
        matches.append((len(root.parts), logical_root_id, relative))
    if not matches:
        raise ValueError(f"outside configured logical roots: {source}")
    _, logical_root_id, relative = max(matches)
    return logical_root_id, PurePosixPath(*relative.parts).as_posix()
