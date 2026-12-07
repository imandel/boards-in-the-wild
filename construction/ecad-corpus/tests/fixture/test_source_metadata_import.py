"""Synthetic source-native metadata import and catalog-crosswalk test."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.sources.metadata_import import AcceptedCatalog, import_source_metadata


class SourceMetadataImportTest(unittest.TestCase):
    def test_flattens_records_crosswalks_claims_and_preserves_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hardware = root / "hardware"
            oshwa = root / "oshwa"
            output = root / "output"
            (hardware / "vendor").mkdir(parents=True)
            oshwa.mkdir()
            output.mkdir()
            (hardware / "vendor" / "catalog.json").write_text(
                json.dumps(
                    {
                        "source": "vendor",
                        "scraped_at": "fixture",
                        "designs": [
                            {
                                "id": "design-1",
                                "title": "Fixture",
                                "url": "https://example.invalid/design-1",
                                "files": [
                                    {"local_path": "vendor/files/board.kicad_pcb"},
                                    {"local_path": "vendor/files/missing.pdf"},
                                ],
                            },
                            {
                                "id": "design-1",
                                "title": "Duplicate native ID must remain a distinct row",
                                "files": [],
                            },
                        ],
                    }
                )
            )
            (oshwa / "oshwa.json").write_text(
                json.dumps([{"oshwaUid": "US000001", "projectName": "Fixture"}])
            )
            (oshwa / "repos.json").write_text(
                json.dumps([{"owner": "owner", "repo": "repo", "source": ["oshwa"]}])
            )
            (oshwa / "trees.json").write_text(
                json.dumps(
                    [
                        {
                            "owner": "owner",
                            "repo": "repo",
                            "oshwa_uid": "US000001",
                            "license_files": [],
                            "boards": [{"board_file": "board.kicad_pcb"}],
                            "images": ["missing.png"],
                            "docs": [],
                        }
                    ]
                )
            )
            hw_catalog = root / "hw.parquet"
            oshwa_catalog = root / "oshwa.parquet"
            schema = pa.schema(
                [
                    pa.field("file_location_id", pa.string(), False),
                    pa.field("relative_path", pa.string(), False),
                    pa.field("entry_type", pa.string(), False),
                ]
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "file_location_id": "hw-location",
                            "relative_path": "vendor/files/board.kicad_pcb",
                            "entry_type": "file",
                        }
                    ],
                    schema=schema,
                ),
                hw_catalog,
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "file_location_id": "oshwa-location",
                            "relative_path": "owner/repo/board.kicad_pcb",
                            "entry_type": "file",
                        }
                    ],
                    schema=schema,
                ),
                oshwa_catalog,
            )

            result = import_source_metadata(
                snapshot_id="fixture-snapshot",
                hardware_root=hardware,
                oshwa_root=oshwa,
                accepted_catalogs=(
                    AcceptedCatalog("legacy_hw", hw_catalog),
                    AcceptedCatalog("legacy_oshwa", oshwa_catalog),
                ),
                output_root=output,
            )
            rerun = import_source_metadata(
                snapshot_id="fixture-snapshot",
                hardware_root=hardware,
                oshwa_root=oshwa,
                accepted_catalogs=(
                    AcceptedCatalog("legacy_hw", hw_catalog),
                    AcceptedCatalog("legacy_oshwa", oshwa_catalog),
                ),
                output_root=output,
            )

            self.assertEqual(result.directory, rerun.directory)
            self.assertEqual(result.source_count, 3)
            self.assertEqual(result.record_count, 5)
            self.assertEqual(result.claim_count, 4)
            self.assertEqual(result.matched_claim_count, 2)
            self.assertEqual(result.issue_count, 2)
            claims = pq.read_table(result.directory / "file_claims.parquet").to_pylist()
            self.assertEqual(
                sorted(row["match_status"] for row in claims),
                ["matched", "matched", "missing", "missing"],
            )
            relations = pq.read_table(
                result.directory / "source_record_relations.parquet"
            ).to_pylist()
            self.assertEqual(
                sorted(row["relation_type"] for row in relations),
                ["associated_oshwa_project", "describes_repository"],
            )


if __name__ == "__main__":
    unittest.main()
