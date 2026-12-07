"""Local-filesystem atomic write and promotion primitives.

These primitives deliberately support only a caller-provided local directory (a path or
``file:`` URI).  Object stores and remote URI schemes need backend-specific commit
protocols; treating them as POSIX rename targets would be an unsafe promise.

A file is written to a sibling temporary path, flushed, and then promoted.  ``replace``
uses ``os.replace``; no-replace promotion uses a hard link and therefore refuses an
existing destination atomically on filesystems that support hard links.  Directory
promotion uses same-parent ``rename`` after an absence check.  On portable POSIX this
is atomic for visibility, but cannot provide a universal concurrent no-clobber
primitive; callers must own the destination namespace.  The capability report makes
that limit explicit.
"""

from __future__ import annotations

import errno
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import unquote, urlsplit
from uuid import uuid4


class StorageError(RuntimeError):
    """Base exception for local storage contract violations."""


class UnsupportedStorageURI(StorageError):
    """The URI cannot be implemented with local POSIX filesystem primitives."""


class PromotionRefusedError(StorageError):
    """A completed or pre-existing destination must never be patched."""


@dataclass(frozen=True, slots=True)
class AtomicCapabilities:
    """What this local backend can and cannot promise."""

    same_filesystem_required: bool = True
    file_no_replace_atomic: bool = True
    directory_visibility_atomic: bool = True
    directory_no_replace_requires_owned_namespace: bool = True
    file_fsync_attempted: bool = True
    directory_fsync_attempted: bool = True


LOCAL_ATOMIC_CAPABILITIES: Final = AtomicCapabilities()


def local_path_from_uri(root: str | Path) -> Path:
    """Convert a caller-provided path or local ``file:`` URI to a ``Path``.

    Network hosts in a file URI and all non-file schemes are rejected rather than
    silently mapped to a machine-specific path.
    """

    if isinstance(root, Path):
        return root
    parsed = urlsplit(root)
    if not parsed.scheme:
        return Path(root)
    if parsed.scheme != "file":
        raise UnsupportedStorageURI(
            f"local storage supports paths and file: URIs, not {parsed.scheme!r}"
        )
    if parsed.netloc not in {"", "localhost"}:
        raise UnsupportedStorageURI("remote file URI hosts are not portable local storage")
    return Path(unquote(parsed.path))


def fsync_file(path: Path) -> bool:
    """Best-effort file durability flush; return whether this platform supported it."""

    try:
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    except OSError as error:
        if error.errno in {errno.EINVAL, errno.ENOTSUP, errno.EROFS}:
            return False
        raise
    return True


def fsync_directory(path: Path) -> bool:
    """Best-effort directory metadata flush; return false when unsupported."""

    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as error:
        if error.errno in {errno.EINVAL, errno.ENOTSUP, errno.EROFS}:
            return False
        raise
    try:
        try:
            os.fsync(descriptor)
        except OSError as error:
            if error.errno in {errno.EINVAL, errno.ENOTSUP, errno.EROFS}:
                return False
            raise
    finally:
        os.close(descriptor)
    return True


def _temporary_sibling(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination.parent / f".{destination.name}.tmp-{uuid4().hex}"


def atomic_write_bytes(
    destination: Path,
    payload: bytes,
    *,
    replace: bool = False,
) -> AtomicCapabilities:
    """Write ``payload`` durably where supported, then atomically promote it.

    A no-replace write never overwrites a prior file.  Repeated calls therefore need an
    explicit equality check at the contract layer before choosing to treat an existing
    file as an idempotent success.
    """

    temporary = _temporary_sibling(destination)
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError as error:
                if error.errno not in {errno.EINVAL, errno.ENOTSUP, errno.EROFS}:
                    raise
        if replace:
            os.replace(temporary, destination)
        else:
            try:
                os.link(temporary, destination)
            except FileExistsError as error:
                raise PromotionRefusedError(f"destination already exists: {destination}") from error
            except OSError as error:
                if error.errno == errno.EXDEV:
                    raise StorageError(
                        "temporary and destination must share a filesystem"
                    ) from error
                raise
            temporary.unlink()
        fsync_directory(destination.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return LOCAL_ATOMIC_CAPABILITIES


def create_staging_directory(destination: Path) -> Path:
    """Create an empty sibling directory that is invisible at the final path."""

    temporary = _temporary_sibling(destination)
    temporary.mkdir()
    return temporary


def promote_directory(staging_directory: Path, destination: Path) -> AtomicCapabilities:
    """Atomically make a fully written sibling directory visible at ``destination``.

    This refuses any existing destination.  It is safe for an owned output namespace;
    portable POSIX offers no universal directory equivalent of file hard-link
    no-replace semantics for hostile concurrent writers.
    """

    if staging_directory.parent != destination.parent:
        raise StorageError("directory promotion requires sibling staging and destination paths")
    if destination.exists() or destination.is_symlink():
        raise PromotionRefusedError(f"destination already exists: {destination}")
    fsync_directory(staging_directory)
    try:
        os.rename(staging_directory, destination)
    except FileExistsError as error:
        raise PromotionRefusedError(f"destination already exists: {destination}") from error
    fsync_directory(destination.parent)
    return LOCAL_ATOMIC_CAPABILITIES


def discard_staging_directory(path: Path) -> None:
    """Remove an unpromoted staging directory after a handled failure."""

    if path.exists():
        shutil.rmtree(path)
