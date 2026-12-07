from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.release.r2 import preflight_r2


class _Client:
    def __init__(self) -> None:
        self.head_bucket_calls = 0

    def head_bucket(self, **_kwargs) -> dict:
        self.head_bucket_calls += 1
        return {}

    def list_objects_v2(self, **_kwargs) -> dict:
        return {"KeyCount": 0}

    def get_bucket_cors(self, **_kwargs) -> dict:
        return {
            "CORSRules": [
                {
                    "AllowedOrigins": ["https://docorpus.example"],
                    "AllowedMethods": ["GET", "HEAD"],
                    "AllowedHeaders": ["Range"],
                    "ExposeHeaders": ["ETag"],
                    "MaxAgeSeconds": 3600,
                }
            ]
        }


class R2PreflightTest(unittest.TestCase):
    def test_read_only_preflight_writes_a_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / "release.toml"
            spec.write_text(
                """schema_version = "ecad-corpus.release-spec/v1"
release_id = "fixture-v1"
snapshot_id = "fixture-snapshot"
normalization_version_id = "normalization-v2"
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
include_extensions = [".kicad_pcb"]
include_filename_prefixes = ["license", "readme"]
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
release_prefix = "releases/fixture-v1"
storage_class = "Standard"
public_base_url = "https://docorpus.example"
"""
            )
            build = root / "build"
            public = build / "public"
            public.mkdir(parents=True)
            pq.write_table(
                pa.Table.from_pylist([], schema=pa.schema([("sha256", pa.string())])),
                build / "objects.parquet",
            )
            manifest = {"release_id": "fixture-v1", "build_fingerprint": "build-fingerprint"}
            (public / "release-manifest.json").write_text(json.dumps(manifest))
            (build / "success.json").write_text(
                json.dumps(
                    {
                        "implementation_version": "ecad-corpus.release-build/v1",
                        "release_id": "fixture-v1",
                        "build_fingerprint": "build-fingerprint",
                        "spec_checksum": __import__("hashlib")
                        .sha256(spec.read_bytes())
                        .hexdigest(),
                        "artifact_checksums": {},
                    }
                )
            )
            cors = root / "cors.json"
            cors.write_text(
                json.dumps(
                    {
                        "rules": [
                            {
                                "allowed": {
                                    "origins": ["https://docorpus.example"],
                                    "methods": ["GET", "HEAD"],
                                    "headers": ["Range"],
                                },
                                "exposeHeaders": ["ETag"],
                                "maxAgeSeconds": 3600,
                            }
                        ]
                    }
                )
            )
            client = _Client()
            output = root / "preflight.json"
            with (
                patch("ecad_corpus.release.r2._r2_client", return_value=client),
                patch(
                    "ecad_corpus.release.r2._verify_public_endpoint",
                    return_value={"missing_object_status": 404},
                ),
                patch.dict(os.environ, {"R2_ACCOUNT_ID": "account"}, clear=False),
            ):
                preflight_r2(
                    spec_path=spec,
                    build_root=build,
                    cors_config=cors,
                    output=output,
                    sample_objects=0,
                )
                preflight_r2(
                    spec_path=spec,
                    build_root=build,
                    cors_config=cors,
                    output=output,
                    sample_objects=0,
                )
            receipt = json.loads(output.read_text())
            self.assertEqual(receipt["status"], "ready_for_resumable_publish")
            self.assertTrue(receipt["checks"]["cors_matches_git_config"])
            self.assertEqual(client.head_bucket_calls, 2)


if __name__ == "__main__":
    unittest.main()
