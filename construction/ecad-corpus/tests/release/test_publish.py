from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

from ecad_corpus.release.publish import publish_release


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class _S3:
    def __init__(self) -> None:
        self.objects: dict[str, dict] = {}

    def head_object(self, *, Bucket: str, Key: str) -> dict:
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return self.objects[Key]

    def put_object(self, *, Key: str, Body, ContentLength: int, Metadata: dict, **_kwargs) -> dict:
        body = Body.read()
        assert len(body) == ContentLength
        self.objects[Key] = {"ContentLength": len(body), "Metadata": Metadata}
        return {}


class ReleasePublishTest(unittest.TestCase):
    def test_publish_orders_objects_before_manifest_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / "release.toml"
            spec.write_text(
                """schema_version = "ecad-corpus.release-spec/v1"
release_id = "fixture"
snapshot_id = "snapshot"
normalization_version_id = "normalization"
required_tables = ["fixture"]
[expectations]
board_candidates = 1
processed_candidate_locations = 1
normalization_rows = 1
effective_materializations = 1
[asset_policy]
mode = "ecad-only-v1"
include_asset_roles = ["cad"]
exclude_asset_roles = ["archive", "image"]
include_claim_roles = ["board_file", "license_file", "schematic_file"]
include_extensions = [".pcb"]
include_filename_prefixes = ["license"]
[scope]
include_all_board_candidates = true
include_complete_project_assets = true
include_rejected_candidates = true
include_unattempted_candidates = true
[bundles]
types = ["board-only"]
[publish]
provider = "r2"
bucket = "fixture-bucket"
object_prefix = "objects/sha256"
release_prefix = "releases/fixture"
storage_class = "Standard"
public_base_url = "https://corpus.example"
"""
            )
            build = root / "build"
            public = build / "public"
            public.mkdir(parents=True)
            source = root / "source.bin"
            source.write_bytes(b"source")
            digest = sha(source.read_bytes())
            inventory = build / "objects.parquet"
            pq.write_table(
                pa.Table.from_pylist([], schema=pa.schema([("sha256", pa.string())])), inventory
            )
            inventory_digest = sha(inventory.read_bytes())
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "sha256": digest,
                            "object_key": f"objects/sha256/{digest[:2]}/{digest}",
                            "size_bytes": 6,
                            "source_path": str(source),
                            "content_type": "application/octet-stream",
                        }
                    ]
                ),
                build / "upload_sources.parquet",
            )
            (public / "index.html").write_text("index")
            (public / "browse-index.json").write_text("{}")
            (public / "release-manifest.json").write_text(
                json.dumps(
                    {
                        "release_id": "fixture",
                        "build_fingerprint": "build",
                        "object_inventory": {
                            "object_key": f"objects/sha256/{inventory_digest[:2]}/{inventory_digest}"
                        },
                    }
                )
            )
            (build / "success.json").write_text(
                json.dumps(
                    {
                        "implementation_version": "ecad-corpus.release-build/v1",
                        "release_id": "fixture",
                        "build_fingerprint": "build",
                        "spec_checksum": sha(spec.read_bytes()),
                        "artifact_checksums": {},
                    }
                )
            )
            preflight = root / "preflight.json"
            preflight.write_text(
                json.dumps(
                    {
                        "schema_version": "ecad-corpus.release-r2-preflight/v1",
                        "status": "ready_for_resumable_publish",
                        "release_build_fingerprint": "build",
                        "r2_preflight_fingerprint": "preflight",
                        "target": {"bucket": "fixture-bucket", "account_id": "account"},
                        "safety": {"remote_object_writes": False, "remote_object_deletes": False},
                    }
                )
            )
            client = _S3()
            output = root / "publish"
            with patch("ecad_corpus.release.publish._r2_client", return_value=client):
                first = publish_release(
                    spec_path=spec,
                    build_root=build,
                    preflight_path=preflight,
                    output_root=output,
                    workers=2,
                )
                second = publish_release(
                    spec_path=spec,
                    build_root=build,
                    preflight_path=preflight,
                    output_root=output,
                    workers=2,
                )
            self.assertEqual(first.objects, 5)
            self.assertEqual(first.uploaded, 5)
            self.assertEqual(second.skipped, 0)
            self.assertIn("releases/fixture/release-manifest.json", client.objects)
            self.assertTrue((output / "success.json").is_file())


if __name__ == "__main__":
    unittest.main()
