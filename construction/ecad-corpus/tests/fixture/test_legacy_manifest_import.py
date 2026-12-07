"""Synthetic legacy-manifest evidence import test."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.sources.legacy_manifest_import import LegacyRootBinding, import_legacy_manifest


class LegacyManifestImportTest(unittest.TestCase):
    def test_manifest_is_evidence_and_paths_are_crosswalked_without_filtering_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            output.mkdir()
            board = source / "board.kicad_pcb"
            board.write_bytes(b"fixture")
            catalog = root / "records.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [{"file_location_id": "location-1", "relative_path": "board.kicad_pcb"}],
                    schema=pa.schema(
                        [
                            pa.field("file_location_id", pa.string(), False),
                            pa.field("relative_path", pa.string(), False),
                        ]
                    ),
                ),
                catalog,
            )
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "source_dataset",
                        "source_format",
                        "source_design",
                        "source_board_file",
                        "board_file",
                        "photo_paths",
                        "import_format",
                        "notes",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "source_dataset": "fixture",
                        "source_board_file": str(board),
                        "board_file": str(board),
                        "photo_paths": "/outside/photo.jpg",
                    }
                )

            result = import_legacy_manifest(
                snapshot_id="fixture-snapshot",
                manifest_csv=manifest,
                roots=(LegacyRootBinding("fixture-root", source, catalog),),
                output_root=output,
            )
            rerun = import_legacy_manifest(
                snapshot_id="fixture-snapshot",
                manifest_csv=manifest,
                roots=(LegacyRootBinding("fixture-root", source, catalog),),
                output_root=output,
            )
            self.assertEqual(result.directory, rerun.directory)
            self.assertEqual(result.row_count, 1)
            self.assertEqual(result.claim_count, 3)
            self.assertEqual(result.matched_claim_count, 2)
            self.assertEqual(result.issue_count, 1)
            rows = pq.read_table(result.directory / "legacy_manifest_rows.parquet").to_pylist()
            self.assertEqual(rows[0]["evidence_type"], "legacy_manifest_relation")


if __name__ == "__main__":
    unittest.main()
