"""Resumable S3-compatible publication of a verified immutable release build."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.storage import atomic_write_bytes

from .build import RELEASE_BUILD_VERSION
from .r2 import R2_PREFLIGHT_VERSION, _r2_client
from .spec import load_release_spec

RELEASE_PUBLISH_VERSION = "ecad-corpus.release-publish/v1"
DEFAULT_MULTIPART_THRESHOLD = 64 * 1024 * 1024
DEFAULT_PART_SIZE = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ReleasePublishSummary:
    output_root: Path
    objects: int
    uploaded: int
    skipped: int
    failed: int
    fingerprint: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object_key(digest: str) -> str:
    return f"objects/sha256/{digest[:2]}/{digest}"


def _load_build(build_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    success = json.loads((build_root / "success.json").read_text())
    if success.get("implementation_version") != RELEASE_BUILD_VERSION:
        raise ValueError("release build has unsupported implementation version")
    for name, expected in success.get("artifact_checksums", {}).items():
        if _sha256_file(build_root / name) != expected:
            raise ValueError(f"release build artifact checksum mismatch: {name}")
    manifest = json.loads((build_root / "public" / "release-manifest.json").read_text())
    if manifest.get("build_fingerprint") != success.get("build_fingerprint"):
        raise ValueError("release manifest does not match local build")
    return success, manifest


def _load_preflight(preflight_path: Path, *, build_fingerprint: str) -> dict[str, Any]:
    preflight = json.loads(preflight_path.read_text())
    if (
        preflight.get("schema_version") != R2_PREFLIGHT_VERSION
        or preflight.get("status") != "ready_for_resumable_publish"
        or preflight.get("release_build_fingerprint") != build_fingerprint
    ):
        raise ValueError("R2 preflight does not authorize this release build")
    safety = preflight.get("safety", {})
    if safety.get("remote_object_writes") or safety.get("remote_object_deletes"):
        raise ValueError("R2 preflight safety declaration is invalid")
    return preflight


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=60, check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS objects (
            object_key TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            source_path TEXT NOT NULL,
            content_type TEXT NOT NULL,
            phase INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            upload_id TEXT,
            detail TEXT,
            updated_at REAL NOT NULL
        )"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS parts (
            object_key TEXT NOT NULL,
            part_number INTEGER NOT NULL,
            etag TEXT NOT NULL,
            checksum_sha256 TEXT NOT NULL,
            PRIMARY KEY (object_key, part_number)
        )"""
    )
    return connection


def _metadata(record: dict[str, Any], *, build_fingerprint: str) -> dict[str, str]:
    return {
        "sha256": record["sha256"],
        "size-bytes": str(record["size_bytes"]),
        "release-build": build_fingerprint,
    }


def _head_matches(client: Any, *, bucket: str, record: dict[str, Any]) -> bool:
    from botocore.exceptions import ClientError

    try:
        response = client.head_object(Bucket=bucket, Key=record["object_key"])
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise
    metadata = {key.lower(): value for key, value in response.get("Metadata", {}).items()}
    if response.get("ContentLength") != int(record["size_bytes"]):
        raise ValueError(f"remote object has conflicting size: {record['object_key']}")
    if metadata.get("sha256") != record["sha256"]:
        raise ValueError(f"remote object has conflicting SHA-256 metadata: {record['object_key']}")
    return True


def _read_existing_parts(
    client: Any, *, bucket: str, key: str, upload_id: str
) -> dict[int, dict[str, Any]]:
    parts: dict[int, dict[str, Any]] = {}
    marker: int | None = None
    while True:
        arguments: dict[str, Any] = {"Bucket": bucket, "Key": key, "UploadId": upload_id}
        if marker is not None:
            arguments["PartNumberMarker"] = marker
        response = client.list_parts(**arguments)
        for part in response.get("Parts", []):
            parts[int(part["PartNumber"])] = part
        if not response.get("IsTruncated"):
            return parts
        marker = int(response["NextPartNumberMarker"])


def _upload_multipart(
    *,
    client: Any,
    connection: sqlite3.Connection,
    lock: Lock,
    bucket: str,
    record: dict[str, Any],
    build_fingerprint: str,
    part_size: int,
) -> None:
    key = record["object_key"]
    with lock:
        row = connection.execute(
            "SELECT upload_id FROM objects WHERE object_key = ?", (key,)
        ).fetchone()
    upload_id = row[0] if row else None
    if not upload_id:
        response = client.create_multipart_upload(
            Bucket=bucket,
            Key=key,
            ContentType=record["content_type"],
            Metadata=_metadata(record, build_fingerprint=build_fingerprint),
        )
        upload_id = response["UploadId"]
        with lock:
            connection.execute(
                "UPDATE objects SET upload_id = ?, updated_at = ? WHERE object_key = ?",
                (upload_id, time.time(), key),
            )
            connection.commit()
    remote_parts = _read_existing_parts(client, bucket=bucket, key=key, upload_id=upload_id)
    local_parts: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    with Path(record["source_path"]).open("rb") as stream:
        number = 1
        while True:
            body = stream.read(part_size)
            if not body:
                break
            digest.update(body)
            checksum = base64.b64encode(hashlib.sha256(body).digest()).decode()
            remote = remote_parts.get(number)
            if remote is None:
                response = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=number,
                    Body=body,
                    ContentLength=len(body),
                )
                remote = {
                    "PartNumber": number,
                    "ETag": response["ETag"],
                    "ChecksumSHA256": checksum,
                }
                with lock:
                    connection.execute(
                        "INSERT OR REPLACE INTO parts(object_key, part_number, etag, checksum_sha256) VALUES (?, ?, ?, ?)",
                        (key, number, remote["ETag"], checksum),
                    )
                    connection.commit()
            local_parts.append({"PartNumber": number, "ETag": remote["ETag"]})
            number += 1
    if digest.hexdigest() != record["sha256"]:
        client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        raise ValueError(f"local multipart source SHA-256 changed: {key}")
    client.complete_multipart_upload(
        Bucket=bucket,
        Key=key,
        UploadId=upload_id,
        MultipartUpload={"Parts": local_parts},
    )


def _upload_one(
    *,
    client: Any,
    connection: sqlite3.Connection,
    lock: Lock,
    bucket: str,
    record: dict[str, Any],
    build_fingerprint: str,
    multipart_threshold: int,
    part_size: int,
) -> str:
    source = Path(record["source_path"])
    if not source.is_file() or source.stat().st_size != int(record["size_bytes"]):
        raise ValueError(f"local upload source changed or is missing: {source}")
    if _head_matches(client, bucket=bucket, record=record):
        return "skipped"
    if int(record["size_bytes"]) >= multipart_threshold:
        _upload_multipart(
            client=client,
            connection=connection,
            lock=lock,
            bucket=bucket,
            record=record,
            build_fingerprint=build_fingerprint,
            part_size=part_size,
        )
    else:
        checksum = base64.b64encode(bytes.fromhex(record["sha256"])).decode()
        with source.open("rb") as body:
            client.put_object(
                Bucket=bucket,
                Key=record["object_key"],
                Body=body,
                ContentLength=int(record["size_bytes"]),
                ContentType=record["content_type"],
                Metadata=_metadata(record, build_fingerprint=build_fingerprint),
                ChecksumSHA256=checksum,
            )
    if not _head_matches(client, bucket=bucket, record=record):
        raise ValueError(f"remote object verification failed: {record['object_key']}")
    return "uploaded"


def _record(*, source: Path, object_key: str, content_type: str, phase: int) -> dict[str, Any]:
    return {
        "object_key": object_key,
        "sha256": _sha256_file(source),
        "size_bytes": source.stat().st_size,
        "source_path": str(source),
        "content_type": content_type,
        "phase": phase,
    }


def publish_release(
    *,
    spec_path: Path,
    build_root: Path,
    preflight_path: Path,
    output_root: Path,
    workers: int = 4,
    multipart_threshold: int = DEFAULT_MULTIPART_THRESHOLD,
    part_size: int = DEFAULT_PART_SIZE,
) -> ReleasePublishSummary:
    """Resume-safe publish: objects first, browser assets next, release manifest last."""

    if workers < 1 or multipart_threshold < 5 * 1024 * 1024 or part_size < 5 * 1024 * 1024:
        raise ValueError("workers and multipart thresholds must be valid")
    spec = load_release_spec(spec_path)
    build, manifest = _load_build(build_root)
    preflight = _load_preflight(preflight_path, build_fingerprint=build["build_fingerprint"])
    if preflight["target"]["bucket"] != spec.publish.bucket:
        raise ValueError("R2 preflight bucket does not match release spec")
    account_id = preflight["target"]["account_id"]
    client = _r2_client(account_id=account_id)
    fingerprint = stable_fingerprint(
        {
            "implementation": RELEASE_PUBLISH_VERSION,
            "build_fingerprint": build["build_fingerprint"],
            "preflight_fingerprint": preflight["r2_preflight_fingerprint"],
            "workers": workers,
            "multipart_threshold": multipart_threshold,
            "part_size": part_size,
        },
        domain="ecad-corpus.release-publish/v1",
    )
    success_path = output_root / "success.json"
    if success_path.exists():
        existing = json.loads(success_path.read_text())
        if (
            existing.get("schema_version") == "ecad-corpus.release-publish-receipt/v1"
            and existing.get("status") == "succeeded"
            and existing.get("publish_fingerprint") == fingerprint
        ):
            return ReleasePublishSummary(
                output_root,
                existing["objects"],
                existing["uploaded"],
                existing["skipped"],
                0,
                fingerprint,
            )
        raise ValueError("existing publish root has a conflicting success receipt")
    output_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "publish-manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing.get("publish_fingerprint") != fingerprint:
            raise ValueError("existing publish root has another input fingerprint")
    else:
        atomic_write_bytes(
            manifest_path,
            (
                json.dumps(
                    {
                        "schema_version": RELEASE_PUBLISH_VERSION,
                        "release_id": spec.release_id,
                        "build_fingerprint": build["build_fingerprint"],
                        "preflight_fingerprint": preflight["r2_preflight_fingerprint"],
                        "publish_fingerprint": fingerprint,
                        "bucket": spec.publish.bucket,
                        "release_prefix": spec.publish.release_prefix,
                        "multipart_threshold": multipart_threshold,
                        "part_size": part_size,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            ).encode(),
        )
    connection = _connect(output_root / "progress.sqlite")
    lock = Lock()
    try:
        sources = pq.read_table(build_root / "upload_sources.parquet").to_pylist()
        records = [
            {
                "object_key": row["object_key"],
                "sha256": row["sha256"],
                "size_bytes": int(row["size_bytes"]),
                "source_path": row["source_path"],
                "content_type": row["content_type"],
                "phase": 0,
            }
            for row in sources
        ]
        inventory_path = build_root / "objects.parquet"
        records.append(
            _record(
                source=inventory_path,
                object_key=manifest["object_inventory"]["object_key"],
                content_type="application/vnd.apache.parquet",
                phase=0,
            )
        )
        public = build_root / "public"
        prefix = spec.publish.release_prefix.rstrip("/")
        records.extend(
            [
                _record(
                    source=public / "index.html",
                    object_key=f"{prefix}/index.html",
                    content_type="text/html; charset=utf-8",
                    phase=1,
                ),
                _record(
                    source=public / "browse-index.json",
                    object_key=f"{prefix}/browse-index.json",
                    content_type="application/json",
                    phase=1,
                ),
                _record(
                    source=public / "release-manifest.json",
                    object_key=f"{prefix}/release-manifest.json",
                    content_type="application/json",
                    phase=2,
                ),
            ]
        )
        if len({row["object_key"] for row in records}) != len(records):
            raise ValueError("release publisher found duplicate remote object keys")
        now = time.time()
        with lock:
            connection.executemany(
                """INSERT OR IGNORE INTO objects(object_key, sha256, size_bytes, source_path, content_type, phase, status, updated_at)
                   VALUES (:object_key, :sha256, :size_bytes, :source_path, :content_type, :phase, 'pending', :updated_at)""",
                [{**row, "updated_at": now} for row in records],
            )
            connection.commit()
        for phase in (0, 1, 2):
            pending = [row for row in records if row["phase"] == phase]
            with lock:
                terminal = {
                    row[0]: row[1]
                    for row in connection.execute(
                        "SELECT object_key, status FROM objects"
                    ).fetchall()
                }
            pending = [
                row
                for row in pending
                if terminal.get(row["object_key"]) not in {"uploaded", "skipped"}
            ]
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _upload_one,
                        client=client,
                        connection=connection,
                        lock=lock,
                        bucket=spec.publish.bucket,
                        record=row,
                        build_fingerprint=build["build_fingerprint"],
                        multipart_threshold=multipart_threshold,
                        part_size=part_size,
                    ): row
                    for row in pending
                }
                for index, future in enumerate(as_completed(futures), 1):
                    row = futures[future]
                    try:
                        status = future.result()
                        detail = None
                    except BaseException as error:
                        status = "failed"
                        detail = str(error)[:1000]
                    with lock:
                        connection.execute(
                            "UPDATE objects SET status = ?, detail = ?, updated_at = ? WHERE object_key = ?",
                            (status, detail, time.time(), row["object_key"]),
                        )
                        connection.commit()
                    if status == "failed":
                        raise RuntimeError(f"publish failed for {row['object_key']}: {detail}")
                    if index % 1000 == 0 or index == len(pending):
                        print(f"published phase {phase} {index}/{len(pending)}", flush=True)
        counts = dict(
            connection.execute("SELECT status, COUNT(*) FROM objects GROUP BY status").fetchall()
        )
        receipt = {
            "schema_version": "ecad-corpus.release-publish-receipt/v1",
            "status": "succeeded",
            "release_id": spec.release_id,
            "build_fingerprint": build["build_fingerprint"],
            "preflight_fingerprint": preflight["r2_preflight_fingerprint"],
            "publish_fingerprint": fingerprint,
            "objects": len(records),
            "uploaded": counts.get("uploaded", 0),
            "skipped": counts.get("skipped", 0),
            "remote_validation": "every object head-verified for length and sha256 metadata",
            "safety": {"legacy_source_files_opened": False, "remote_object_deletes": False},
        }
        atomic_write_bytes(
            output_root / "success.json",
            (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode(),
        )
        return ReleasePublishSummary(
            output_root,
            len(records),
            counts.get("uploaded", 0),
            counts.get("skipped", 0),
            0,
            fingerprint,
        )
    finally:
        connection.close()
