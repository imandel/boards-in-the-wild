"""Read-only Cloudflare R2 preflight for a completed local release build."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.storage import atomic_write_bytes

from .build import RELEASE_BUILD_VERSION
from .spec import load_release_spec

R2_PREFLIGHT_VERSION = "ecad-corpus.release-r2-preflight/v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_build(build_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    success_path = build_root / "success.json"
    success = json.loads(success_path.read_text())
    if success.get("implementation_version") != RELEASE_BUILD_VERSION:
        raise ValueError("release build has unsupported implementation version")
    for name, expected in success.get("artifact_checksums", {}).items():
        if _sha256_file(build_root / name) != expected:
            raise ValueError(f"release build artifact checksum mismatch: {name}")
    release_manifest = json.loads((build_root / "public" / "release-manifest.json").read_text())
    if release_manifest.get("build_fingerprint") != success.get("build_fingerprint"):
        raise ValueError("release manifest does not match local build")
    return success, release_manifest


def _r2_client(*, account_id: str):
    try:
        import boto3
    except ImportError as error:  # pragma: no cover - dependency group preflight
        raise RuntimeError("R2 preflight requires the project publish dependency group") from error
    access_key = os.environ.get("R2_ACCESS_KEY_ID")
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        raise RuntimeError(
            "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY must be runtime environment variables"
        )
    return boto3.client(
        "s3",
        region_name="auto",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )


def _normal_cors_rules(value: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [
            {
                "AllowedOrigins": sorted(rule.get("AllowedOrigins", [])),
                "AllowedMethods": sorted(rule.get("AllowedMethods", [])),
                "AllowedHeaders": sorted(rule.get("AllowedHeaders", [])),
                "ExposeHeaders": sorted(rule.get("ExposeHeaders", [])),
                "MaxAgeSeconds": rule.get("MaxAgeSeconds"),
            }
            for rule in value
        ],
        key=lambda rule: json.dumps(rule, sort_keys=True),
    )


def _expected_cors_rules(path: Path) -> list[dict[str, Any]]:
    config = json.loads(path.read_text())
    rules = config.get("rules")
    if not isinstance(rules, list):
        raise ValueError("R2 CORS configuration must contain a rules list")
    return _normal_cors_rules(
        [
            {
                "AllowedOrigins": rule.get("allowed", {}).get("origins", []),
                "AllowedMethods": rule.get("allowed", {}).get("methods", []),
                "AllowedHeaders": rule.get("allowed", {}).get("headers", []),
                "ExposeHeaders": rule.get("exposeHeaders", []),
                "MaxAgeSeconds": rule.get("maxAgeSeconds"),
            }
            for rule in rules
        ]
    )


def _verify_public_endpoint(base_url: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/__ecad_corpus_preflight_missing_object__"
    request = Request(
        url,
        headers={
            "Origin": base_url,
            # The zone's bot rule rejects Python's default urllib UA (Cloudflare 1010),
            # whereas normal browser traffic is permitted. This explicit identifier is
            # accepted by the zone and keeps the check representative of browser access.
            "User-Agent": "ecad-corpus-release-preflight/1.0",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:
            status = response.status
            headers = response.headers
    except HTTPError as error:
        status = error.code
        headers = error.headers
    if status != 404:
        raise ValueError(f"public R2 endpoint returned {status}, expected a missing-object 404")
    allowed_origin = headers.get("Access-Control-Allow-Origin")
    if allowed_origin != base_url:
        raise ValueError("public R2 endpoint does not return the expected CORS allow-origin header")
    return {"url": url, "missing_object_status": status, "cors_allow_origin": allowed_origin}


def preflight_r2(
    *,
    spec_path: Path,
    build_root: Path,
    cors_config: Path,
    output: Path,
    account_id: str | None = None,
    sample_objects: int = 16,
) -> Path:
    """Verify a target without uploading, creating, changing, or deleting remote objects."""

    if sample_objects < 0:
        raise ValueError("sample_objects must be nonnegative")
    spec = load_release_spec(spec_path)
    build, manifest = _load_build(build_root)
    if build.get("release_id") != spec.release_id or manifest.get("release_id") != spec.release_id:
        raise ValueError("release build and spec release IDs differ")
    if build.get("spec_checksum") != _sha256_file(spec_path):
        raise ValueError("release build was not created from this spec")
    if not spec.publish.public_base_url:
        raise ValueError("R2 browser preflight requires publish.public_base_url")
    configured_account = account_id or os.environ.get("R2_ACCOUNT_ID")
    if not configured_account:
        raise RuntimeError("R2_ACCOUNT_ID must be a runtime environment variable or --account-id")

    client = _r2_client(account_id=configured_account)
    from botocore.exceptions import ClientError

    # Every remote operation below is read-only.
    client.head_bucket(Bucket=spec.publish.bucket)
    existing_release = client.list_objects_v2(
        Bucket=spec.publish.bucket,
        Prefix=spec.publish.release_prefix.rstrip("/") + "/",
        MaxKeys=1,
    )
    if existing_release.get("KeyCount", 0):
        raise ValueError("immutable release prefix already contains an object")
    actual_cors = _normal_cors_rules(
        client.get_bucket_cors(Bucket=spec.publish.bucket)["CORSRules"]
    )
    expected_cors = _expected_cors_rules(cors_config)
    if actual_cors != expected_cors:
        raise ValueError("R2 bucket CORS policy does not match the Git-tracked configuration")

    inventory = pq.read_table(build_root / "objects.parquet").to_pylist()
    sample = sorted(inventory, key=lambda row: row["sha256"])[:sample_objects]
    existing_objects = []
    for row in sample:
        try:
            response = client.head_object(Bucket=spec.publish.bucket, Key=row["object_key"])
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            if code not in {"404", "NoSuchKey", "NotFound"}:
                raise
            continue
        if response.get("ContentLength") != int(row["size_bytes"]):
            raise ValueError(
                f"remote content-addressed object has a conflicting size: {row['object_key']}"
            )
        existing_objects.append(row["object_key"])
    endpoint = _verify_public_endpoint(spec.publish.public_base_url)

    fingerprint = stable_fingerprint(
        {
            "implementation": R2_PREFLIGHT_VERSION,
            "build_fingerprint": build["build_fingerprint"],
            "bucket": spec.publish.bucket,
            "account_id": configured_account,
            "public_base_url": spec.publish.public_base_url,
            "cors_checksum": _sha256_file(cors_config),
            "sample_objects": sample_objects,
        },
        domain="ecad-corpus.release-r2-preflight/v1",
    )
    payload = {
        "schema_version": R2_PREFLIGHT_VERSION,
        "status": "ready_for_resumable_publish",
        "release_id": spec.release_id,
        "release_build_fingerprint": build["build_fingerprint"],
        "r2_preflight_fingerprint": fingerprint,
        "target": {
            "account_id": configured_account,
            "bucket": spec.publish.bucket,
            "endpoint": f"https://{configured_account}.r2.cloudflarestorage.com",
            "public_base_url": spec.publish.public_base_url,
            "release_prefix": spec.publish.release_prefix,
        },
        "checks": {
            "bucket_access": "succeeded",
            "release_prefix_empty": True,
            "cors_matches_git_config": True,
            "public_endpoint": endpoint,
            "sample_objects_checked": len(sample),
            "sample_objects_already_present": existing_objects,
        },
        "safety": {
            "remote_object_writes": False,
            "remote_object_deletes": False,
            "legacy_source_files_opened": False,
            "legacy_directories_enumerated": False,
            "credentials_recorded": False,
        },
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    if output.exists():
        if output.read_bytes() != encoded:
            raise ValueError("existing R2 preflight receipt differs")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(output, encoded)
    return output
