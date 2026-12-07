"""Canonical serialization and fingerprints for executor-independent contracts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any


class CanonicalizationError(ValueError):
    """Raised when a value cannot safely participate in a canonical fingerprint."""


def _normalize(value: Any) -> Any:
    """Return a JSON-compatible value with deliberately strict input types.

    Paths, arbitrary objects, and unordered sets are rejected rather than silently
    becoming machine-dependent strings. Callers must supply logical identifiers and
    normalized configuration, never runtime locations or executor facts.
    """

    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError("non-finite floats are not canonical")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise CanonicalizationError("canonical mapping keys must be strings")
            normalized[key] = _normalize(child)
        return normalized
    if isinstance(value, (tuple, list)):
        return [_normalize(child) for child in value]
    raise CanonicalizationError(
        f"{type(value).__name__} is not a canonical JSON value; normalize it first"
    )


def canonical_json(value: Any) -> str:
    """Serialize normalized JSON deterministically without lossy ASCII escaping."""

    return json.dumps(
        _normalize(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def stable_fingerprint(value: Any, *, domain: str) -> str:
    """Return a domain-separated SHA-256 digest of canonical JSON."""

    if not domain:
        raise ValueError("fingerprint domain must be non-empty")
    encoded = canonical_json(value).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(domain.encode("utf-8"))
    digest.update(b"\0")
    digest.update(encoded)
    return digest.hexdigest()


def fingerprint_config(config: Mapping[str, Any]) -> str:
    """Fingerprint a stage's canonical (not executor) configuration."""

    return stable_fingerprint(config, domain="ecad-corpus.execution.config/v1")


def fingerprint_inputs(items: Iterable[tuple[str, str]]) -> str:
    """Fingerprint item IDs and their input fingerprints in canonical ID order."""

    normalized = sorted(
        (canonical_id, input_fingerprint) for canonical_id, input_fingerprint in items
    )
    ids = [canonical_id for canonical_id, _ in normalized]
    if any(not isinstance(value, str) or not value for pair in normalized for value in pair):
        raise ValueError("input IDs and fingerprints must be non-empty strings")
    if len(ids) != len(set(ids)):
        raise ValueError("input IDs must be unique")
    return stable_fingerprint(normalized, domain="ecad-corpus.execution.inputs/v1")
