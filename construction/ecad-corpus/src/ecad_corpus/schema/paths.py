"""Lossless, portable representation of source-root-relative path bytes.

``relative_path`` is a canonical, display-oriented escape representation.  It preserves
printable UTF-8 characters, reserves ``/`` as the component separator, and writes a
literal percent sign or any non-printable/invalid byte as uppercase ``%HH``.  The
representation is intentionally canonical: accepting only values produced by
:func:`escape_relative_path` prevents multiple strings from denoting the same bytes.

``path_bytes_b64`` is standard padded Base64.  It is omitted for clean UTF-8 paths and
is required for paths containing invalid UTF-8.  In either case,
:func:`relative_path_bytes` recovers the exact original bytes.
"""

from __future__ import annotations

import base64
import re
import unicodedata
from typing import Final

_HEX: Final = frozenset("0123456789ABCDEF")
_WINDOWS_ABSOLUTE: Final = re.compile(rb"^[A-Za-z]:[\\/]")


def validate_relative_path_bytes(raw_path: bytes) -> bytes:
    """Validate and return canonical source-root-relative path bytes.

    The identity protocol is POSIX-separator based.  Empty paths, parent traversal,
    NUL bytes, POSIX absolute paths, and Windows-drive absolute spellings are rejected.
    This validation happens before any ID derivation, so a source-root prefix can never
    accidentally become part of canonical identity.
    """

    if not isinstance(raw_path, bytes):
        raise TypeError("raw_path must be bytes")
    if not raw_path:
        raise ValueError("relative path must not be empty")
    if b"\x00" in raw_path:
        raise ValueError("relative path must not contain NUL")
    if raw_path.startswith((b"/", b"\\")) or _WINDOWS_ABSOLUTE.match(raw_path):
        raise ValueError("relative path must not be absolute")

    components = raw_path.split(b"/")
    if any(component in (b"", b".", b"..") for component in components):
        raise ValueError("relative path must not contain empty, '.' or '..' components")
    return raw_path


def _escape_bytes(raw_bytes: bytes) -> str:
    """Escape arbitrary bytes without applying path-component validation."""

    decoded = raw_bytes.decode("utf-8", errors="surrogateescape")
    result: list[str] = []
    for char in decoded:
        codepoint = ord(char)
        if 0xDC80 <= codepoint <= 0xDCFF:
            result.append(f"%{codepoint - 0xDC00:02X}")
        elif char == "%":
            result.append("%25")
        elif unicodedata.category(char).startswith("C"):
            result.extend(f"%{byte:02X}" for byte in char.encode("utf-8"))
        else:
            result.append(char)
    return "".join(result)


def escape_relative_path(raw_path: bytes) -> str:
    """Return the canonical human-readable representation of ``raw_path``."""

    validate_relative_path_bytes(raw_path)
    return _escape_bytes(raw_path)


def _unescape_path(escaped_path: str) -> bytes:
    output = bytearray()
    index = 0
    while index < len(escaped_path):
        char = escaped_path[index]
        if char != "%":
            output.extend(char.encode("utf-8"))
            index += 1
            continue
        if index + 2 >= len(escaped_path):
            raise ValueError("path escape must contain two hexadecimal digits")
        pair = escaped_path[index + 1 : index + 3]
        if any(digit not in _HEX for digit in pair):
            raise ValueError("path escapes must use uppercase hexadecimal digits")
        output.append(int(pair, 16))
        index += 3
    return bytes(output)


def unescape_relative_path(escaped_path: str) -> bytes:
    """Decode a canonical escaped relative path and reject non-canonical spellings."""

    if not isinstance(escaped_path, str):
        raise TypeError("relative_path must be a string")
    raw_path = _unescape_path(escaped_path)
    validate_relative_path_bytes(raw_path)
    if _escape_bytes(raw_path) != escaped_path:
        raise ValueError("relative_path is not in canonical escape representation")
    return raw_path


def path_bytes_b64(raw_path: bytes) -> str:
    """Return canonical standard padded Base64 for exact path bytes."""

    validate_relative_path_bytes(raw_path)
    return base64.b64encode(raw_path).decode("ascii")


def decode_path_bytes_b64(encoded_path: str) -> bytes:
    """Decode canonical standard padded Base64 path bytes."""

    if not isinstance(encoded_path, str):
        raise TypeError("path_bytes_b64 must be a string")
    try:
        raw_path = base64.b64decode(encoded_path.encode("ascii"), validate=True)
    except (UnicodeEncodeError, ValueError) as error:
        raise ValueError("path_bytes_b64 must be valid standard Base64") from error
    if base64.b64encode(raw_path).decode("ascii") != encoded_path:
        raise ValueError("path_bytes_b64 must use canonical padded Base64")
    return validate_relative_path_bytes(raw_path)


def has_clean_utf8(raw_path: bytes) -> bool:
    """Whether ``raw_path`` can be represented without its Base64 fallback."""

    validate_relative_path_bytes(raw_path)
    try:
        raw_path.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def relative_path_bytes(relative_path: str, path_bytes_b64: str | None) -> bytes:
    """Recover path bytes and validate the display/fallback representation together."""

    escaped_bytes = unescape_relative_path(relative_path)
    if path_bytes_b64 is None:
        if not has_clean_utf8(escaped_bytes):
            raise ValueError("non-UTF-8 relative paths require path_bytes_b64")
        return escaped_bytes

    raw_path = decode_path_bytes_b64(path_bytes_b64)
    if has_clean_utf8(raw_path):
        raise ValueError("path_bytes_b64 must be null for clean UTF-8 relative paths")
    if escape_relative_path(raw_path) != relative_path:
        raise ValueError("relative_path does not match path_bytes_b64")
    return raw_path


def basename_from_relative_path(raw_path: bytes) -> str:
    """Return the escaped basename for validated source-root-relative path bytes."""

    validate_relative_path_bytes(raw_path)
    return _escape_bytes(raw_path.rsplit(b"/", 1)[-1])


def suffix_from_relative_path(raw_path: bytes) -> str:
    """Return the escaped final suffix using pathlib-like leading-dot semantics."""

    validate_relative_path_bytes(raw_path)
    basename = raw_path.rsplit(b"/", 1)[-1]
    separator = basename.rfind(b".")
    if separator <= 0:
        return ""
    return _escape_bytes(basename[separator:])
