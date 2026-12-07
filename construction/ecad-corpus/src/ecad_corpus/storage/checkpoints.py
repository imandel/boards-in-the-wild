"""Durable directory checkpoint records for the catalog scanner protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ecad_corpus.catalog import (
    CATALOG_SCOPE_CHECKPOINT_PROTOCOL,
    CatalogRunPlan,
    ScanCheckpoint,
)
from ecad_corpus.schema import relative_path_bytes

from .atomic import PromotionRefusedError, atomic_write_bytes, local_path_from_uri
from .serialization import canonical_json_bytes


class CheckpointConflictError(PromotionRefusedError):
    """A directory marker exists but does not describe the same committed boundary."""


def _checkpoint_key(
    *, snapshot_id: str, logical_root_id: str, shard_id: str, relative_path_bytes: bytes
) -> str:
    digest = hashlib.sha256(b"ecad-corpus.storage.directory-checkpoint/v1\0")
    for value in (
        snapshot_id.encode("utf-8"),
        logical_root_id.encode("utf-8"),
        shard_id.encode("utf-8"),
    ):
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    digest.update(len(relative_path_bytes).to_bytes(8, "big"))
    digest.update(relative_path_bytes)
    return digest.hexdigest()


def _checkpoint_relative_bytes(checkpoint: ScanCheckpoint) -> bytes:
    if checkpoint.completed_directory == "" and checkpoint.completed_directory_bytes_b64 is None:
        return b""
    return relative_path_bytes(
        checkpoint.completed_directory,
        checkpoint.completed_directory_bytes_b64,
    )


class DirectoryCheckpointStore:
    """Immutable checkpoint records and a ``DirectoryCheckpointReader`` implementation.

    The caller must atomically commit all rows preceding a scanner checkpoint before
    calling :meth:`record`.  This store then writes one immutable record for that exact
    directory boundary.  The scanner can pass this object directly as
    ``checkpoint_reader`` on a resumed traversal.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = local_path_from_uri(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(
        self,
        *,
        snapshot_id: str,
        logical_root_id: str,
        shard_id: str,
        relative_path_bytes: bytes,
    ) -> Path:
        key = _checkpoint_key(
            snapshot_id=snapshot_id,
            logical_root_id=logical_root_id,
            shard_id=shard_id,
            relative_path_bytes=relative_path_bytes,
        )
        return self.root / f"{key}.json"

    def record(self, checkpoint: ScanCheckpoint) -> Path:
        """Persist one post-commit checkpoint; exact repeats are no-ops."""

        relative_path_bytes = _checkpoint_relative_bytes(checkpoint)
        path = self._path(
            snapshot_id=checkpoint.snapshot_id,
            logical_root_id=checkpoint.logical_root_id,
            shard_id=checkpoint.shard_id,
            relative_path_bytes=relative_path_bytes,
        )
        payload = canonical_json_bytes(checkpoint.to_mapping())
        if path.exists():
            if path.read_bytes() == payload:
                return path
            raise CheckpointConflictError(f"checkpoint would patch an existing record: {path}")
        try:
            atomic_write_bytes(path, payload)
        except PromotionRefusedError as error:
            if path.exists() and path.read_bytes() == payload:
                return path
            raise CheckpointConflictError(
                f"checkpoint would patch an existing record: {path}"
            ) from error
        return path

    def is_directory_complete(
        self,
        *,
        snapshot_id: str,
        logical_root_id: str,
        shard_id: str,
        relative_path_bytes: bytes,
    ) -> bool:
        """Implement the scanner's reader protocol using immutable marker contents."""

        path = self._path(
            snapshot_id=snapshot_id,
            logical_root_id=logical_root_id,
            shard_id=shard_id,
            relative_path_bytes=relative_path_bytes,
        )
        if not path.is_file():
            return False
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        identity_matches = (
            value.get("snapshot_id") == snapshot_id
            and value.get("logical_root_id") == logical_root_id
            and value.get("shard_id") == shard_id
        )
        if not identity_matches:
            return False
        try:
            if relative_path_bytes == b"":
                stored_relative_path = (
                    b""
                    if value.get("completed_directory") == ""
                    and value.get("completed_directory_bytes_b64") is None
                    else None
                )
            else:
                stored_relative_path = relative_path_bytes_from_fields(
                    value.get("completed_directory"),
                    value.get("completed_directory_bytes_b64"),
                )
        except (TypeError, ValueError):
            return False
        return stored_relative_path == relative_path_bytes


def relative_path_bytes_from_fields(relative_path: object, encoded: object) -> bytes:
    """Decode stored checkpoint path fields through the canonical schema protocol."""

    if not isinstance(relative_path, str):
        raise TypeError("completed_directory must be a string")
    if encoded is not None and not isinstance(encoded, str):
        raise TypeError("completed_directory_bytes_b64 must be a string or null")
    return relative_path_bytes(relative_path, encoded)


def _catalog_scope_checkpoint_key(
    *,
    plan_fingerprint: str,
    snapshot_id: str,
    logical_root_id: str,
    catalog_shard_id: str,
    relative_path_bytes: bytes,
) -> str:
    """Return the immutable key for one plan-bound catalog directory barrier."""

    digest = hashlib.sha256(b"ecad-corpus.storage.catalog-scope-checkpoint/v1\0")
    for value in (
        plan_fingerprint.encode("utf-8"),
        snapshot_id.encode("utf-8"),
        logical_root_id.encode("utf-8"),
        catalog_shard_id.encode("utf-8"),
    ):
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    digest.update(len(relative_path_bytes).to_bytes(8, "big"))
    digest.update(relative_path_bytes)
    return digest.hexdigest()


class CatalogScopeCheckpointStore:
    """Plan-bound directory checkpoints for the unified catalog-run contract.

    Checkpoints are keyed by the catalog run fingerprint, snapshot/root identity,
    stable catalog-scope ID, and raw completed-directory bytes. This prevents a batch
    or implementation/configuration change from accidentally reusing barriers from an
    earlier plan. The store implements the scanner's ``DirectoryCheckpointReader``
    protocol directly for the one bound plan.
    """

    def __init__(self, root: str | Path, plan: CatalogRunPlan) -> None:
        if not isinstance(plan, CatalogRunPlan):
            raise TypeError("CatalogScopeCheckpointStore requires a core CatalogRunPlan")
        self.root = local_path_from_uri(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.plan = plan
        self._catalog_shard_ids = {
            assignment.catalog_shard.shard_id for assignment in plan.scope_assignments
        }

    def _path(
        self,
        *,
        snapshot_id: str,
        logical_root_id: str,
        catalog_shard_id: str,
        relative_path_bytes: bytes,
    ) -> Path:
        key = _catalog_scope_checkpoint_key(
            plan_fingerprint=self.plan.plan_fingerprint,
            snapshot_id=snapshot_id,
            logical_root_id=logical_root_id,
            catalog_shard_id=catalog_shard_id,
            relative_path_bytes=relative_path_bytes,
        )
        return self.root / f"{key}.json"

    def _validate_checkpoint_scope(self, checkpoint: ScanCheckpoint) -> None:
        if (
            checkpoint.snapshot_id != self.plan.snapshot_id
            or checkpoint.logical_root_id != self.plan.logical_root_id
        ):
            raise CheckpointConflictError("checkpoint does not belong to this catalog run plan")
        if checkpoint.shard_id not in self._catalog_shard_ids:
            raise CheckpointConflictError("checkpoint does not name a catalog scope in this plan")

    def record(self, checkpoint: ScanCheckpoint) -> Path:
        """Persist one post-commit scope checkpoint; exact repeats are no-ops."""

        self._validate_checkpoint_scope(checkpoint)
        completed_bytes = _checkpoint_relative_bytes(checkpoint)
        path = self._path(
            snapshot_id=checkpoint.snapshot_id,
            logical_root_id=checkpoint.logical_root_id,
            catalog_shard_id=checkpoint.shard_id,
            relative_path_bytes=completed_bytes,
        )
        payload = canonical_json_bytes(
            {
                "checkpoint_protocol": CATALOG_SCOPE_CHECKPOINT_PROTOCOL,
                "catalog_run_plan_fingerprint": self.plan.plan_fingerprint,
                "checkpoint": checkpoint.to_mapping(),
            }
        )
        if path.exists():
            if path.read_bytes() == payload:
                return path
            raise CheckpointConflictError(f"checkpoint would patch an existing record: {path}")
        try:
            atomic_write_bytes(path, payload)
        except PromotionRefusedError as error:
            if path.exists() and path.read_bytes() == payload:
                return path
            raise CheckpointConflictError(
                f"checkpoint would patch an existing record: {path}"
            ) from error
        return path

    def is_directory_complete(
        self,
        *,
        snapshot_id: str,
        logical_root_id: str,
        shard_id: str,
        relative_path_bytes: bytes,
    ) -> bool:
        """Return true only for an exact plan-bound catalog-scope checkpoint."""

        if (
            snapshot_id != self.plan.snapshot_id
            or logical_root_id != self.plan.logical_root_id
            or shard_id not in self._catalog_shard_ids
        ):
            return False
        path = self._path(
            snapshot_id=snapshot_id,
            logical_root_id=logical_root_id,
            catalog_shard_id=shard_id,
            relative_path_bytes=relative_path_bytes,
        )
        if not path.is_file():
            return False
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            checkpoint_value = value["checkpoint"]
            if not isinstance(checkpoint_value, dict):
                return False
            checkpoint = ScanCheckpoint(
                snapshot_id=str(checkpoint_value["snapshot_id"]),
                logical_root_id=str(checkpoint_value["logical_root_id"]),
                shard_id=str(checkpoint_value["shard_id"]),
                completed_directory=str(checkpoint_value["completed_directory"]),
                completed_directory_bytes_b64=checkpoint_value.get("completed_directory_bytes_b64"),
                records_emitted=int(checkpoint_value["records_emitted"]),
                issues_emitted=int(checkpoint_value["issues_emitted"]),
            )
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return False
        if (
            value.get("checkpoint_protocol") != CATALOG_SCOPE_CHECKPOINT_PROTOCOL
            or value.get("catalog_run_plan_fingerprint") != self.plan.plan_fingerprint
            or checkpoint.snapshot_id != snapshot_id
            or checkpoint.logical_root_id != logical_root_id
            or checkpoint.shard_id != shard_id
        ):
            return False
        try:
            return _checkpoint_relative_bytes(checkpoint) == relative_path_bytes
        except (TypeError, ValueError):
            return False
