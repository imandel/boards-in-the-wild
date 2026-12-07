"""Versioned canonical ID derivation.

The ID protocol deliberately accepts logical identifiers and raw bytes rather than
filesystem paths.  For a file location the exact v1 preimage is a length-prefixed byte
sequence containing, in order:

1. the fixed domain marker ``ecad-corpus/id/v1``;
2. the namespace ``file_location``;
3. ``snapshot_id`` encoded as UTF-8;
4. ``logical_root_id`` encoded as UTF-8; and
5. the unmodified relative-path bytes.

Each part is prefixed by an unsigned eight-byte big-endian length, making the encoding
unambiguous.  SHA-256 of that preimage is lowercase unpadded Base32 and is emitted as
``file_location_v1_<digest>``.  A snapshot ID is included because locations are
snapshot-scoped; neither an absolute root nor any other machine location is accepted.

Do not change this module's constants or byte layout in place.  A future incompatible
protocol must use a new namespace/version and preserve this implementation for existing
records.
"""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Final

from .paths import validate_relative_path_bytes

ID_PROTOCOL_VERSION: Final = "v1"
ID_DOMAIN: Final = b"ecad-corpus/id/v1"
_ID_RE: Final = re.compile(r"^[A-Za-z][A-Za-z0-9._:-]{0,255}$")
_NAMESPACE_RE: Final = re.compile(r"^[a-z][a-z0-9_]*$")


def validate_canonical_id(value: str, *, field_name: str = "id") -> str:
    """Validate an opaque canonical identifier or reference.

    IDs are intentionally opaque.  The grammar rejects path separators, whitespace,
    and leading punctuation while allowing namespaced IDs from source adapters.
    """

    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not _ID_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a portable opaque identifier")
    return value


def _length_prefixed(part: bytes) -> bytes:
    return len(part).to_bytes(8, "big") + part


def derive_id(namespace: str, *parts: bytes) -> str:
    """Derive an opaque v1 ID from a namespace and explicitly supplied bytes."""

    if not isinstance(namespace, str) or not _NAMESPACE_RE.fullmatch(namespace):
        raise ValueError("namespace must contain lowercase letters, digits, and underscores")
    if any(not isinstance(part, bytes) for part in parts):
        raise TypeError("ID components must be bytes")

    preimage = b"".join(
        _length_prefixed(part) for part in (ID_DOMAIN, namespace.encode("ascii"), *parts)
    )
    digest = hashlib.sha256(preimage).digest()
    encoded_digest = base64.b32encode(digest).decode("ascii").lower().rstrip("=")
    return f"{namespace}_{ID_PROTOCOL_VERSION}_{encoded_digest}"


def file_location_id(snapshot_id: str, logical_root_id: str, raw_relative_path: bytes) -> str:
    """Derive the canonical snapshot-scoped file-location ID.

    ``raw_relative_path`` must be source-root-relative raw bytes.  This function is the
    only location-ID derivation protocol; callers must not substitute a decoded string
    or an absolute filesystem path.
    """

    validate_canonical_id(snapshot_id, field_name="snapshot_id")
    validate_canonical_id(logical_root_id, field_name="logical_root_id")
    validate_relative_path_bytes(raw_relative_path)
    return derive_id(
        "file_location",
        snapshot_id.encode("utf-8"),
        logical_root_id.encode("utf-8"),
        raw_relative_path,
    )


def file_stat_fingerprint(
    snapshot_id: str,
    logical_root_id: str,
    raw_relative_path: bytes,
    *,
    entry_type: str,
    size_bytes: int,
    mtime_ns: int,
) -> str:
    """Derive the initial static-import fingerprint for a successfully stated file."""

    if not isinstance(entry_type, str) or not entry_type:
        raise ValueError("entry_type must be a non-empty string")
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
        raise ValueError("size_bytes must be a non-negative integer")
    if isinstance(mtime_ns, bool) or not isinstance(mtime_ns, int):
        raise ValueError("mtime_ns must be an integer")

    validate_canonical_id(snapshot_id, field_name="snapshot_id")
    validate_canonical_id(logical_root_id, field_name="logical_root_id")
    validate_relative_path_bytes(raw_relative_path)
    return derive_id(
        "file_stat",
        snapshot_id.encode("utf-8"),
        logical_root_id.encode("utf-8"),
        raw_relative_path,
        entry_type.encode("utf-8"),
        str(size_bytes).encode("ascii"),
        str(mtime_ns).encode("ascii"),
    )
