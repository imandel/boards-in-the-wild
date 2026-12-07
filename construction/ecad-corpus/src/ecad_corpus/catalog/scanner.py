"""Safe streaming ``os.scandir`` traversal for the Stage 1 raw catalog.

The scanner only reads directory metadata.  In particular, it does not open regular
files, hash bytes, parse CAD, decode images, or inspect archive contents.  Traversal is
anchored to a directory file descriptor and opens descendant directories with
``O_NOFOLLOW``.  Symlink targets are classified by a separate lstat/readlink graph walk;
the OS is never asked to follow a symlink while scanning or classifying it.
"""

from __future__ import annotations

import errno as errno_module
import hashlib
import os
import stat as stat_module
from collections.abc import Iterator
from dataclasses import dataclass
from os import PathLike
from typing import Protocol

from ecad_corpus.schema import basename_from_relative_path, suffix_from_relative_path

from .identity import LocationIdentityAdapter, make_file_location_id
from .models import (
    CatalogBatch,
    CatalogIssue,
    CatalogRecord,
    CatalogShard,
    EntryType,
    ScanCheckpoint,
    ScanProgress,
    ShardKind,
    ShardPlan,
    StatStatus,
    SymlinkTargetKind,
    display_path_bytes,
    display_relative_path_bytes,
)

PathInput = str | bytes | PathLike[str] | PathLike[bytes]


class RootSafetyError(RuntimeError):
    """The configured root itself is unsafe to use as a traversal boundary."""


class DirectoryCheckpointReader(Protocol):
    """Optional durable checkpoint lookup supplied by an execution/storage layer."""

    def is_directory_complete(
        self,
        *,
        snapshot_id: str,
        logical_root_id: str,
        shard_id: str,
        relative_path_bytes: bytes,
    ) -> bool:
        """Return true only after all rows before that directory marker were committed."""


@dataclass(frozen=True, slots=True)
class ScanConfig:
    """Runtime root binding plus identity values that remain portable in output rows."""

    root: PathInput
    snapshot_id: str
    logical_root_id: str
    batch_size: int = 1_000
    identity_adapter: LocationIdentityAdapter | None = None

    def __post_init__(self) -> None:
        if not self.snapshot_id:
            raise ValueError("snapshot_id must not be empty")
        if not self.logical_root_id:
            raise ValueError("logical_root_id must not be empty")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least one")


@dataclass(frozen=True, slots=True)
class _DirectoryCompleted:
    relative_path_bytes: bytes


@dataclass(slots=True)
class _Frame:
    fd: int
    relative_path_bytes: bytes
    names: list[bytes]
    index: int = 0


@dataclass(frozen=True, slots=True)
class _TargetResult:
    kind: SymlinkTargetKind
    issue: CatalogIssue | None = None


def _as_bytes_path(path: PathInput) -> bytes:
    value = os.fspath(path)
    return value if isinstance(value, bytes) else os.fsencode(value)


def _join_relative(parent: bytes, name: bytes) -> bytes:
    return name if not parent else parent + b"/" + name


def _components(relative_path_bytes: bytes) -> tuple[bytes, ...]:
    if not relative_path_bytes:
        return ()
    parts = tuple(relative_path_bytes.split(b"/"))
    if any(not part or part in {b".", b".."} for part in parts):
        raise ValueError("relative paths must be normalized nonempty components")
    return parts


def _display_relative_path_bytes(value: bytes) -> tuple[str, str | None]:
    """Display a catalog-relative path, with a root-only empty-path exception."""

    if not value:
        return "", None
    return display_relative_path_bytes(value)


def _entry_type(mode: int) -> EntryType:
    if stat_module.S_ISREG(mode):
        return EntryType.FILE
    if stat_module.S_ISDIR(mode):
        return EntryType.DIRECTORY
    if stat_module.S_ISLNK(mode):
        return EntryType.SYMLINK
    return EntryType.OTHER


def _lstat_at(directory_fd: int, name: bytes) -> os.stat_result:
    """Stat one entry without following its final symlink."""

    return os.stat(name, dir_fd=directory_fd, follow_symlinks=False)


def _readlink_at(directory_fd: int, name: bytes) -> bytes:
    target = os.readlink(name, dir_fd=directory_fd)
    return target if isinstance(target, bytes) else os.fsencode(target)


def _directory_open_flags() -> int:
    flags = os.O_RDONLY
    flags |= getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    # This scanner's safety contract depends on a no-follow directory open.
    if not hasattr(os, "O_NOFOLLOW"):
        raise RootSafetyError("this platform does not support O_NOFOLLOW")
    flags |= os.O_NOFOLLOW
    return flags


def _open_child_directory(directory_fd: int, name: bytes) -> int:
    return os.open(name, _directory_open_flags(), dir_fd=directory_fd)


def _issue(
    config: ScanConfig,
    relative_path_bytes: bytes,
    *,
    operation: str,
    reason_code: str,
    error: BaseException | None = None,
) -> CatalogIssue:
    relative_path, path_bytes_b64 = _display_relative_path_bytes(relative_path_bytes)
    return CatalogIssue(
        snapshot_id=config.snapshot_id,
        logical_root_id=config.logical_root_id,
        relative_path=relative_path,
        path_bytes_b64=path_bytes_b64,
        operation=operation,
        reason_code=reason_code,
        error_type=type(error).__name__ if error is not None else None,
        errno=getattr(error, "errno", None) if error is not None else None,
        message=str(error) if error is not None else None,
    )


def _open_root(config: ScanConfig) -> tuple[int | None, CatalogIssue | None]:
    """Open a final, non-symlink directory boundary without resolving descendants."""

    root = _as_bytes_path(config.root)
    try:
        root_stat = os.lstat(root)
    except OSError as error:
        return None, _issue(
            config,
            b"",
            operation="lstat_root",
            reason_code="root_stat_failed",
            error=error,
        )
    if stat_module.S_ISLNK(root_stat.st_mode):
        raise RootSafetyError("catalog root must not itself be a symlink")
    if not stat_module.S_ISDIR(root_stat.st_mode):
        raise RootSafetyError("catalog root must be a directory")
    try:
        return os.open(root, _directory_open_flags()), None
    except OSError as error:
        return None, _issue(
            config,
            b"",
            operation="open_root",
            reason_code="root_open_failed",
            error=error,
        )


def _read_directory_names(directory_fd: int) -> tuple[list[bytes] | None, OSError | None]:
    """Read and byte-sort one directory, retaining no paths from other directories.

    ``os.scandir`` takes ownership of an fd on some Python/platform combinations, so a
    duplicate is passed to it and the traversal frame retains its original safe fd.
    """

    try:
        scan_fd = os.dup(directory_fd)
    except OSError as error:
        return None, error
    try:
        try:
            iterator = os.scandir(scan_fd)
        except OSError as error:
            return None, error
        try:
            with iterator:
                names = [
                    entry.name if isinstance(entry.name, bytes) else os.fsencode(entry.name)
                    for entry in iterator
                ]
        except OSError as error:
            return None, error
    finally:
        # os.scandir(fd) never owns the caller's descriptor. The iterator closes its
        # internal directory stream, but the duplicated fd must always be closed here.
        os.close(scan_fd)
    names.sort()
    return names, None


def _lstat_relative(root_fd: int, relative_path_bytes: bytes) -> os.stat_result:
    """Safely lstat a normalized internal path without following any component."""

    parts = _components(relative_path_bytes)
    if not parts:
        raise ValueError("the root has no relative lstat target")
    fd = os.dup(root_fd)
    try:
        for index, part in enumerate(parts):
            metadata = _lstat_at(fd, part)
            if index == len(parts) - 1:
                return metadata
            if not stat_module.S_ISDIR(metadata.st_mode):
                raise NotADirectoryError(errno_module.ENOTDIR, "not a directory", part)
            next_fd = _open_child_directory(fd, part)
            os.close(fd)
            fd = next_fd
    finally:
        os.close(fd)
    raise AssertionError("unreachable")


def _open_relative_directory(root_fd: int, relative_path_bytes: bytes) -> int:
    """Open an internal directory a component at a time, always with O_NOFOLLOW."""

    fd = os.dup(root_fd)
    try:
        for part in _components(relative_path_bytes):
            next_fd = _open_child_directory(fd, part)
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _configured_root_absolute_bytes(config: ScanConfig) -> bytes:
    """Normalize the configured root lexically, without resolving any symlink."""

    root = _as_bytes_path(config.root)
    if not os.path.isabs(root):
        root = os.path.abspath(root)
    return os.path.normpath(root)


def _normalize_link_target(
    parent_parts: tuple[bytes, ...],
    target: bytes,
    *,
    root_absolute_bytes: bytes,
) -> tuple[bytes, ...] | None:
    """Lexically resolve a target, returning None when it lies outside the root."""

    if target.startswith(b"/"):
        normalized_target = os.path.normpath(target)
        if normalized_target == root_absolute_bytes:
            return ()
        root_prefix = (
            b"/" if root_absolute_bytes == b"/" else root_absolute_bytes.rstrip(b"/") + b"/"
        )
        if not normalized_target.startswith(root_prefix):
            return None
        relative_target = normalized_target[len(root_prefix) :]
        return tuple(part for part in relative_target.split(b"/") if part)

    normalized = list(parent_parts)
    for component in target.split(b"/"):
        if component in {b"", b"."}:
            continue
        if component == b"..":
            if not normalized:
                return None
            normalized.pop()
        else:
            normalized.append(component)
    return tuple(normalized)


def _classify_symlink_target(
    config: ScanConfig,
    root_fd: int,
    link_relative_path_bytes: bytes,
    target: bytes,
) -> _TargetResult:
    """Classify a target using descriptor-relative lstat/readlink only.

    This is a logical link-graph walk.  It never passes a symlink-containing path to an
    operation that follows symlinks, and immediately labels lexical escapes as external
    without statting the external target.
    """

    link_parts = _components(link_relative_path_bytes)
    root_absolute_bytes = _configured_root_absolute_bytes(config)
    pending = _normalize_link_target(
        link_parts[:-1], target, root_absolute_bytes=root_absolute_bytes
    )
    if pending is None:
        return _TargetResult(SymlinkTargetKind.EXTERNAL)

    seen_links: set[tuple[bytes, ...]] = set()
    while True:
        if not pending:
            return _TargetResult(SymlinkTargetKind.INTERNAL)

        fd = os.dup(root_fd)
        current: tuple[bytes, ...] = ()
        restart = False
        try:
            for index, component in enumerate(pending):
                try:
                    metadata = _lstat_at(fd, component)
                except OSError as error:
                    if error.errno in {errno_module.ENOENT, errno_module.ENOTDIR}:
                        return _TargetResult(SymlinkTargetKind.BROKEN)
                    return _TargetResult(
                        SymlinkTargetKind.UNRESOLVED,
                        _issue(
                            config,
                            link_relative_path_bytes,
                            operation="classify_symlink_target",
                            reason_code="symlink_target_stat_failed",
                            error=error,
                        ),
                    )

                candidate = current + (component,)
                if stat_module.S_ISLNK(metadata.st_mode):
                    if candidate in seen_links:
                        return _TargetResult(SymlinkTargetKind.CYCLE)
                    seen_links.add(candidate)
                    try:
                        next_target = _readlink_at(fd, component)
                    except OSError as error:
                        return _TargetResult(
                            SymlinkTargetKind.UNRESOLVED,
                            _issue(
                                config,
                                link_relative_path_bytes,
                                operation="classify_symlink_target",
                                reason_code="symlink_target_read_failed",
                                error=error,
                            ),
                        )
                    normalized = _normalize_link_target(
                        current, next_target, root_absolute_bytes=root_absolute_bytes
                    )
                    if normalized is None:
                        return _TargetResult(SymlinkTargetKind.EXTERNAL)
                    pending = normalized + pending[index + 1 :]
                    restart = True
                    break

                if index == len(pending) - 1:
                    return _TargetResult(SymlinkTargetKind.INTERNAL)
                if not stat_module.S_ISDIR(metadata.st_mode):
                    return _TargetResult(SymlinkTargetKind.BROKEN)
                try:
                    next_fd = _open_child_directory(fd, component)
                except OSError as error:
                    if error.errno in {errno_module.ENOENT, errno_module.ENOTDIR}:
                        return _TargetResult(SymlinkTargetKind.BROKEN)
                    return _TargetResult(
                        SymlinkTargetKind.UNRESOLVED,
                        _issue(
                            config,
                            link_relative_path_bytes,
                            operation="classify_symlink_target",
                            reason_code="symlink_target_open_failed",
                            error=error,
                        ),
                    )
                os.close(fd)
                fd = next_fd
                current = candidate
        finally:
            os.close(fd)
        if not restart:
            raise AssertionError("symlink target resolver exhausted unexpectedly")


def _record_from_stat(
    config: ScanConfig,
    relative_path_bytes: bytes,
    metadata: os.stat_result,
    *,
    symlink_target: bytes | None = None,
    symlink_target_kind: SymlinkTargetKind | None = None,
) -> CatalogRecord:
    relative_path, path_bytes_b64 = _display_relative_path_bytes(relative_path_bytes)
    basename = basename_from_relative_path(relative_path_bytes)
    target_display: str | None = None
    target_bytes_b64: str | None = None
    if symlink_target is not None:
        target_display, target_bytes_b64 = display_path_bytes(symlink_target)
    return CatalogRecord(
        file_location_id=make_file_location_id(
            config.identity_adapter,
            snapshot_id=config.snapshot_id,
            logical_root_id=config.logical_root_id,
            relative_path_bytes=relative_path_bytes,
        ),
        snapshot_id=config.snapshot_id,
        logical_root_id=config.logical_root_id,
        relative_path=relative_path,
        path_bytes_b64=path_bytes_b64,
        basename=basename,
        suffix=suffix_from_relative_path(relative_path_bytes),
        entry_type=_entry_type(metadata.st_mode),
        symlink_target=target_display,
        symlink_target_bytes_b64=target_bytes_b64,
        symlink_target_kind=symlink_target_kind,
        size_bytes=metadata.st_size,
        mtime_ns=metadata.st_mtime_ns,
        mode=stat_module.S_IMODE(metadata.st_mode),
        uid=metadata.st_uid,
        gid=metadata.st_gid,
        inode=metadata.st_ino,
        device=metadata.st_dev,
        nlink=metadata.st_nlink,
        stat_status=StatStatus.OK,
    )


def _stat_error_record(config: ScanConfig, relative_path_bytes: bytes) -> CatalogRecord:
    relative_path, path_bytes_b64 = _display_relative_path_bytes(relative_path_bytes)
    basename = basename_from_relative_path(relative_path_bytes)
    return CatalogRecord(
        file_location_id=make_file_location_id(
            config.identity_adapter,
            snapshot_id=config.snapshot_id,
            logical_root_id=config.logical_root_id,
            relative_path_bytes=relative_path_bytes,
        ),
        snapshot_id=config.snapshot_id,
        logical_root_id=config.logical_root_id,
        relative_path=relative_path,
        path_bytes_b64=path_bytes_b64,
        basename=basename,
        suffix=suffix_from_relative_path(relative_path_bytes),
        entry_type=EntryType.UNKNOWN,
        symlink_target=None,
        symlink_target_bytes_b64=None,
        symlink_target_kind=None,
        size_bytes=None,
        mtime_ns=None,
        mode=None,
        uid=None,
        gid=None,
        inode=None,
        device=None,
        nlink=None,
        stat_status=StatStatus.ERROR,
    )


def _is_checkpointed(
    reader: DirectoryCheckpointReader | None,
    config: ScanConfig,
    shard: CatalogShard,
    relative_path_bytes: bytes,
) -> bool:
    return reader is not None and reader.is_directory_complete(
        snapshot_id=config.snapshot_id,
        logical_root_id=config.logical_root_id,
        shard_id=shard.shard_id,
        relative_path_bytes=relative_path_bytes,
    )


def _events_for_scope(
    config: ScanConfig,
    root_fd: int,
    *,
    shard: CatalogShard,
    start_relative_path_bytes: bytes,
    include_start_directory: bool,
    descend: bool,
    checkpoint_reader: DirectoryCheckpointReader | None,
) -> Iterator[CatalogRecord | CatalogIssue | _DirectoryCompleted]:
    """Yield records/issues for one safe directory scope without retaining all paths."""

    if _is_checkpointed(checkpoint_reader, config, shard, start_relative_path_bytes):
        return

    if start_relative_path_bytes:
        try:
            start_metadata = _lstat_relative(root_fd, start_relative_path_bytes)
        except OSError as error:
            yield _stat_error_record(config, start_relative_path_bytes)
            yield _issue(
                config,
                start_relative_path_bytes,
                operation="lstat_shard_directory",
                reason_code="shard_directory_stat_failed",
                error=error,
            )
            return
        if not stat_module.S_ISDIR(start_metadata.st_mode):
            yield _record_from_stat(config, start_relative_path_bytes, start_metadata)
            yield _issue(
                config,
                start_relative_path_bytes,
                operation="open_shard_directory",
                reason_code="shard_prefix_not_directory",
            )
            return
        if include_start_directory:
            yield _record_from_stat(config, start_relative_path_bytes, start_metadata)
        try:
            start_fd = _open_relative_directory(root_fd, start_relative_path_bytes)
        except OSError as error:
            yield _issue(
                config,
                start_relative_path_bytes,
                operation="open_shard_directory",
                reason_code="shard_directory_open_failed",
                error=error,
            )
            yield _DirectoryCompleted(start_relative_path_bytes)
            return
    else:
        start_fd = os.dup(root_fd)

    names, scan_error = _read_directory_names(start_fd)
    if scan_error is not None:
        yield _issue(
            config,
            start_relative_path_bytes,
            operation="scandir",
            reason_code="directory_read_failed",
            error=scan_error,
        )
        os.close(start_fd)
        yield _DirectoryCompleted(start_relative_path_bytes)
        return

    frames: list[_Frame] = [
        _Frame(
            fd=start_fd,
            relative_path_bytes=start_relative_path_bytes,
            names=names if names is not None else [],
        )
    ]
    while frames:
        frame = frames[-1]
        if frame.index == len(frame.names):
            frames.pop()
            os.close(frame.fd)
            yield _DirectoryCompleted(frame.relative_path_bytes)
            continue

        name = frame.names[frame.index]
        frame.index += 1
        relative_path_bytes = _join_relative(frame.relative_path_bytes, name)
        try:
            metadata = _lstat_at(frame.fd, name)
        except OSError as error:
            yield _stat_error_record(config, relative_path_bytes)
            yield _issue(
                config,
                relative_path_bytes,
                operation="lstat",
                reason_code="entry_stat_failed",
                error=error,
            )
            continue

        entry_type = _entry_type(metadata.st_mode)
        if entry_type is EntryType.DIRECTORY:
            # Root-entry shards intentionally leave directory rows to their corresponding
            # tree shards, which makes all planned scopes disjoint.
            if not descend:
                continue
            if _is_checkpointed(checkpoint_reader, config, shard, relative_path_bytes):
                continue
            yield _record_from_stat(config, relative_path_bytes, metadata)
            try:
                child_fd = _open_child_directory(frame.fd, name)
            except OSError as error:
                yield _issue(
                    config,
                    relative_path_bytes,
                    operation="open_directory",
                    reason_code="directory_open_failed",
                    error=error,
                )
                yield _DirectoryCompleted(relative_path_bytes)
                continue
            child_names, child_scan_error = _read_directory_names(child_fd)
            if child_scan_error is not None:
                yield _issue(
                    config,
                    relative_path_bytes,
                    operation="scandir",
                    reason_code="directory_read_failed",
                    error=child_scan_error,
                )
                os.close(child_fd)
                yield _DirectoryCompleted(relative_path_bytes)
                continue
            frames.append(
                _Frame(
                    fd=child_fd,
                    relative_path_bytes=relative_path_bytes,
                    names=child_names if child_names is not None else [],
                )
            )
            continue

        if entry_type is EntryType.SYMLINK:
            try:
                target = _readlink_at(frame.fd, name)
            except OSError as error:
                yield _record_from_stat(
                    config,
                    relative_path_bytes,
                    metadata,
                    symlink_target_kind=SymlinkTargetKind.READ_ERROR,
                )
                yield _issue(
                    config,
                    relative_path_bytes,
                    operation="readlink",
                    reason_code="symlink_read_failed",
                    error=error,
                )
                continue
            target_result = _classify_symlink_target(config, root_fd, relative_path_bytes, target)
            yield _record_from_stat(
                config,
                relative_path_bytes,
                metadata,
                symlink_target=target,
                symlink_target_kind=target_result.kind,
            )
            if target_result.issue is not None:
                yield target_result.issue
            continue

        yield _record_from_stat(config, relative_path_bytes, metadata)


def iter_catalog_events(
    config: ScanConfig,
    *,
    shard: CatalogShard | None = None,
    checkpoint_reader: DirectoryCheckpointReader | None = None,
) -> Iterator[CatalogRecord | CatalogIssue | _DirectoryCompleted]:
    """Stream metadata events for one whole root or one deterministic shard.

    The private completion event is intentionally exposed only as an implementation
    detail of :func:`scan_batches`; callers should consume batches to obey checkpoint
    commit ordering.
    """

    if shard is None:
        shard = CatalogShard(
            shard_id="whole-root-v1",
            kind=ShardKind.DIRECTORY_TREE,
            relative_prefix_bytes=b"",
        )
    root_fd, root_issue = _open_root(config)
    if root_issue is not None:
        yield root_issue
        return
    assert root_fd is not None
    try:
        if shard.kind is ShardKind.ROOT_ENTRIES:
            yield from _events_for_scope(
                config,
                root_fd,
                shard=shard,
                start_relative_path_bytes=b"",
                include_start_directory=False,
                descend=False,
                checkpoint_reader=checkpoint_reader,
            )
        elif shard.kind is ShardKind.DIRECTORY_TREE:
            yield from _events_for_scope(
                config,
                root_fd,
                shard=shard,
                start_relative_path_bytes=shard.relative_prefix_bytes,
                include_start_directory=bool(shard.relative_prefix_bytes),
                descend=True,
                checkpoint_reader=checkpoint_reader,
            )
        else:  # defensive against an enum extension with no scanning semantics yet
            raise ValueError(f"unsupported shard kind: {shard.kind}")
    finally:
        os.close(root_fd)


def _progress(
    *,
    entries_seen: int,
    directories_seen: int,
    regular_files_seen: int,
    represented_bytes: int,
    stat_failures: int,
    issues_seen: int,
    current_relative_path_bytes: bytes,
) -> ScanProgress:
    current_relative_path, current_path_b64 = _display_relative_path_bytes(
        current_relative_path_bytes
    )
    return ScanProgress(
        entries_seen=entries_seen,
        directories_seen=directories_seen,
        regular_files_seen=regular_files_seen,
        represented_bytes=represented_bytes,
        stat_failures=stat_failures,
        issues_seen=issues_seen,
        current_relative_path=current_relative_path,
        current_relative_path_bytes_b64=current_path_b64,
    )


def scan_batches(
    config: ScanConfig,
    *,
    shard: CatalogShard | None = None,
    checkpoint_reader: DirectoryCheckpointReader | None = None,
) -> Iterator[CatalogBatch]:
    """Yield bounded data batches separated from post-directory checkpoint barriers.

    A writer should atomically commit every data batch, then persist a checkpoint only
    when receiving its checkpoint-only batch.  A resumed execution can supply a
    ``DirectoryCheckpointReader``; production storage should key rows by
    ``file_location_id`` as the final idempotency guard for crashes between commits.
    """

    active_shard = shard or CatalogShard(
        shard_id="whole-root-v1",
        kind=ShardKind.DIRECTORY_TREE,
        relative_prefix_bytes=b"",
    )
    records: list[CatalogRecord] = []
    issues: list[CatalogIssue] = []
    entries_seen = 0
    directories_seen = 0
    regular_files_seen = 0
    represented_bytes = 0
    stat_failures = 0
    issues_seen = 0
    current_relative_path_bytes = b""

    def current_progress() -> ScanProgress:
        return _progress(
            entries_seen=entries_seen,
            directories_seen=directories_seen,
            regular_files_seen=regular_files_seen,
            represented_bytes=represented_bytes,
            stat_failures=stat_failures,
            issues_seen=issues_seen,
            current_relative_path_bytes=current_relative_path_bytes,
        )

    def data_batch() -> CatalogBatch:
        return CatalogBatch(
            records=tuple(records), issues=tuple(issues), progress=current_progress()
        )

    for event in iter_catalog_events(
        config, shard=active_shard, checkpoint_reader=checkpoint_reader
    ):
        if isinstance(event, _DirectoryCompleted):
            if records or issues:
                yield data_batch()
                records.clear()
                issues.clear()
            display, raw_b64 = _display_relative_path_bytes(event.relative_path_bytes)
            current_relative_path_bytes = event.relative_path_bytes
            yield CatalogBatch(
                records=(),
                issues=(),
                progress=current_progress(),
                checkpoint=ScanCheckpoint(
                    snapshot_id=config.snapshot_id,
                    logical_root_id=config.logical_root_id,
                    shard_id=active_shard.shard_id,
                    completed_directory=display,
                    completed_directory_bytes_b64=raw_b64,
                    records_emitted=entries_seen,
                    issues_emitted=issues_seen,
                ),
            )
            continue

        if isinstance(event, CatalogRecord):
            records.append(event)
            entries_seen += 1
            current_relative_path_bytes = _record_raw_relative_path(event)
            if event.entry_type is EntryType.DIRECTORY:
                directories_seen += 1
            if event.entry_type is EntryType.FILE:
                regular_files_seen += 1
                represented_bytes += event.size_bytes or 0
            if event.stat_status is StatStatus.ERROR:
                stat_failures += 1
        else:
            issues.append(event)
            issues_seen += 1
            current_relative_path_bytes = _issue_raw_relative_path(event)

        if len(records) + len(issues) >= config.batch_size:
            yield data_batch()
            records.clear()
            issues.clear()

    if records or issues:
        yield data_batch()


def _record_raw_relative_path(record: CatalogRecord) -> bytes:
    if record.path_bytes_b64 is not None:
        from .models import bytes_from_b64

        return bytes_from_b64(record.path_bytes_b64)
    return record.relative_path.encode("utf-8")


def _issue_raw_relative_path(issue: CatalogIssue) -> bytes:
    if issue.path_bytes_b64 is not None:
        from .models import bytes_from_b64

        return bytes_from_b64(issue.path_bytes_b64)
    return issue.relative_path.encode("utf-8")


def _shard_id_for_directory(relative_path_bytes: bytes) -> str:
    # This is a path-partition identifier, not a file-content hash or canonical ID.
    token = hashlib.sha256(b"catalog-shard-v1\x00" + relative_path_bytes).hexdigest()[:24]
    return f"directory-tree-v1-{token}"


def _plan_id(snapshot_id: str, logical_root_id: str, shards: tuple[CatalogShard, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(b"catalog-shard-plan-v1\x00")
    for value in (snapshot_id.encode("utf-8"), logical_root_id.encode("utf-8")):
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    for shard in shards:
        digest.update(shard.kind.value.encode("ascii") + b"\x00")
        digest.update(len(shard.relative_prefix_bytes).to_bytes(8, "big"))
        digest.update(shard.relative_prefix_bytes)
    return f"catalog_plan_v1_{digest.hexdigest()}"


def build_top_level_shard_plan(config: ScanConfig) -> ShardPlan:
    """Plan a disjoint root-entry shard plus one tree shard per top-level directory.

    Planning reads only the configured root directory and uses no extension filters.
    The returned object intentionally excludes ``config.root`` so it can be stored or
    sent to another executor without embedding an absolute machine-specific path.
    """

    root_entries = CatalogShard(
        shard_id="root-entries-v1",
        kind=ShardKind.ROOT_ENTRIES,
        relative_prefix_bytes=b"",
    )
    root_fd, root_issue = _open_root(config)
    if root_issue is not None:
        shards = (root_entries,)
        return ShardPlan(
            plan_id=_plan_id(config.snapshot_id, config.logical_root_id, shards),
            snapshot_id=config.snapshot_id,
            logical_root_id=config.logical_root_id,
            shards=shards,
            issues=(root_issue,),
        )
    assert root_fd is not None
    issues: list[CatalogIssue] = []
    directories: list[bytes] = []
    try:
        names, scan_error = _read_directory_names(root_fd)
        if scan_error is not None:
            issues.append(
                _issue(
                    config,
                    b"",
                    operation="scandir",
                    reason_code="plan_root_read_failed",
                    error=scan_error,
                )
            )
        else:
            for name in names if names is not None else []:
                try:
                    metadata = _lstat_at(root_fd, name)
                except OSError as error:
                    issues.append(
                        _issue(
                            config,
                            name,
                            operation="lstat",
                            reason_code="plan_entry_stat_failed",
                            error=error,
                        )
                    )
                    continue
                if stat_module.S_ISDIR(metadata.st_mode):
                    directories.append(name)
    finally:
        os.close(root_fd)

    shards = (root_entries,) + tuple(
        CatalogShard(
            shard_id=_shard_id_for_directory(directory),
            kind=ShardKind.DIRECTORY_TREE,
            relative_prefix_bytes=directory,
        )
        for directory in directories
    )
    return ShardPlan(
        plan_id=_plan_id(config.snapshot_id, config.logical_root_id, shards),
        snapshot_id=config.snapshot_id,
        logical_root_id=config.logical_root_id,
        shards=shards,
        issues=tuple(issues),
    )
