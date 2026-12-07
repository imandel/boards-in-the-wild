"""Synthetic-only tests for the canonical Stage 1 Parquet serializer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from ecad_corpus.storage import (
    CANONICAL_PARQUET_FORMAT_VERSION,
    ParquetTableSerializer,
    TableArtifact,
    TableSerializationError,
    canonical_schema,
)


def record(location_id: str, relative_path: str) -> dict[str, object]:
    basename = relative_path.rsplit("/", 1)[-1]
    return {
        "file_location_id": location_id,
        "snapshot_id": "parquet-fixture-snapshot",
        "logical_root_id": "parquet-fixture-root",
        "relative_path": relative_path,
        "path_bytes_b64": None,
        "basename": basename,
        "suffix": ".bin",
        "entry_type": "file",
        "symlink_target": None,
        "symlink_target_bytes_b64": None,
        "symlink_target_kind": None,
        "size_bytes": 1,
        "mtime_ns": 0,
        "mode": 0o600,
        "uid": 1,
        "gid": 1,
        "inode": 1,
        "device": 1,
        "nlink": 1,
        "stat_status": "ok",
        "content_sha256": None,
        "classification_status": "unclassified",
    }


class ParquetTableSerializerTests(unittest.TestCase):
    def test_records_are_schema_pinned_sorted_checksums_and_round_trip(self) -> None:
        serializer = ParquetTableSerializer()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            artifact = serializer.write_table(
                directory,
                "records",
                (record("location-b", "b.bin"), record("location-a", "a.bin")),
                sort_key=lambda row: str(row["file_location_id"]),
            )
            self.assertTrue(artifact.canonical)
            self.assertEqual(artifact.relative_uri, "records.parquet")
            self.assertEqual(artifact.schema_version, "ecad-corpus.catalog.records/v1")
            self.assertEqual(artifact.row_count, 2)
            self.assertEqual(len(artifact.content_sha256), 64)

            parquet_schema = pq.read_schema(directory / artifact.relative_uri)
            self.assertTrue(parquet_schema.equals(canonical_schema("records"), check_metadata=True))
            self.assertEqual(
                parquet_schema.metadata[b"ecad_corpus.format"],
                CANONICAL_PARQUET_FORMAT_VERSION.encode("ascii"),
            )
            self.assertEqual(
                [row["file_location_id"] for row in serializer.read_table(directory, artifact)],
                ["location-a", "location-b"],
            )

    def test_strict_schema_and_checksum_validation_reject_invalid_artifacts(self) -> None:
        serializer = ParquetTableSerializer()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            valid = record("location-a", "a.bin")
            with self.assertRaisesRegex(TableSerializationError, "unknown"):
                serializer.write_table(
                    directory,
                    "records",
                    ({**valid, "unexpected": "not canonical"},),
                    sort_key=lambda row: str(row["file_location_id"]),
                )
            missing = dict(valid)
            del missing["inode"]
            with self.assertRaisesRegex(TableSerializationError, "missing"):
                serializer.write_table(
                    directory,
                    "records",
                    (missing,),
                    sort_key=lambda row: str(row["file_location_id"]),
                )

            artifact = serializer.write_table(
                directory,
                "records",
                (valid,),
                sort_key=lambda row: str(row["file_location_id"]),
            )
            with self.assertRaisesRegex(TableSerializationError, "safe filename"):
                TableArtifact.from_mapping({**artifact.to_mapping(), "relative_uri": ".."})

            path = directory / artifact.relative_uri
            payload = bytearray(path.read_bytes())
            payload[-1] ^= 1
            path.write_bytes(payload)
            with self.assertRaisesRegex(TableSerializationError, "checksum"):
                serializer.read_table(directory, artifact)


if __name__ == "__main__":
    unittest.main()
