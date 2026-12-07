"""Narrow adapter boundary for schema-owned file-location identities.

The catalog stage owns traversal, but the schema package owns the canonical ID protocol.
Keeping the protocol in one place prevents independently valid-looking catalog rows from
receiving IDs that cannot join canonical ``FileLocation`` records.
"""

from __future__ import annotations

from typing import Protocol

from ecad_corpus.schema import file_location_id as _schema_file_location_id


class LocationIdentityAdapter(Protocol):
    """Optional stage adapter for a future schema-version migration."""

    def file_location_id(
        self,
        *,
        snapshot_id: str,
        logical_root_id: str,
        relative_path_bytes: bytes,
    ) -> str:
        """Return a deterministic snapshot-scoped location identifier."""


def default_file_location_id(
    *,
    snapshot_id: str,
    logical_root_id: str,
    relative_path_bytes: bytes,
) -> str:
    """Use the canonical schema v1 ID protocol for a catalog location."""

    return _schema_file_location_id(
        snapshot_id,
        logical_root_id,
        relative_path_bytes,
    )


def make_file_location_id(
    adapter: LocationIdentityAdapter | None,
    *,
    snapshot_id: str,
    logical_root_id: str,
    relative_path_bytes: bytes,
) -> str:
    """Call an explicitly supplied migration adapter, or the canonical schema v1."""

    if adapter is not None:
        return adapter.file_location_id(
            snapshot_id=snapshot_id,
            logical_root_id=logical_root_id,
            relative_path_bytes=relative_path_bytes,
        )
    return default_file_location_id(
        snapshot_id=snapshot_id,
        logical_root_id=logical_root_id,
        relative_path_bytes=relative_path_bytes,
    )
