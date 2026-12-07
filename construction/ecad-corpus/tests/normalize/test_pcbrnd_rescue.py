from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.normalize.pcbrnd_rescue import build_pcbrnd_rescue_plan
from ecad_corpus.normalize.planning import MATRIX_SCHEMA_VERSION


class PcbRndRescuePlanTests(unittest.TestCase):
    def test_plan_deduplicates_contents_and_is_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rejection = root / "rejections.parquet"
            work = root / "work.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "legacy_row_id": "legacy-a",
                            "content_sha256": "a" * 64,
                            "classification_reason": "eagle_source_preservation_fallback",
                        },
                        {
                            "legacy_row_id": "legacy-a-alias",
                            "content_sha256": "a" * 64,
                            "classification_reason": "eagle_source_preservation_fallback",
                        },
                        {
                            "legacy_row_id": "legacy-b",
                            "content_sha256": "b" * 64,
                            "classification_reason": "eagle_source_preservation_fallback",
                        },
                        {
                            "legacy_row_id": "not-target",
                            "content_sha256": "c" * 64,
                            "classification_reason": "correctly_rejected",
                        },
                    ]
                ),
                rejection,
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "content_sha256": content,
                            "representative_file_location_id": f"location-{content[0]}",
                            "logical_root_id": "fixture",
                            "relative_path": f"{content[0]}.brd",
                            "path_bytes_b64": None,
                            "size_bytes": 100,
                            "mtime_ns": 123,
                            "input_fingerprint": f"fingerprint-{content[0]}",
                        }
                        for content in ("a" * 64, "b" * 64)
                    ]
                ),
                work,
            )
            output = root / "plan"
            first = build_pcbrnd_rescue_plan(
                rejection_classifications=rejection,
                production_work_items=work,
                output_root=output,
                expected_unique_contents=2,
                expected_legacy_rows=3,
            )
            self.assertEqual((first.unique_contents, first.legacy_rows), (2, 3))
            table = pq.read_table(first.matrix_path)
            self.assertEqual(
                (table.schema.metadata or {})[b"ecad_corpus.schema"].decode(),
                MATRIX_SCHEMA_VERSION,
            )
            self.assertEqual(table.num_rows, 2)
            self.assertEqual(
                [row["normalization_input_id"] for row in table.to_pylist()],
                [f"pcbrnd_rescue_{'a' * 64}", f"pcbrnd_rescue_{'b' * 64}"],
            )
            matrix_before = first.matrix_path.read_bytes()
            second = build_pcbrnd_rescue_plan(
                rejection_classifications=rejection,
                production_work_items=work,
                output_root=output,
                expected_unique_contents=2,
                expected_legacy_rows=3,
            )
            self.assertEqual(first.plan_fingerprint, second.plan_fingerprint)
            self.assertEqual((output / "matrix.parquet").read_bytes(), matrix_before)


if __name__ == "__main__":
    unittest.main()
