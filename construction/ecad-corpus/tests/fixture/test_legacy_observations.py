from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from ecad_corpus.sources.legacy_observations import ObservationInput, import_legacy_observations


class LegacyObservationTest(unittest.TestCase):
    def test_preserves_task_origin_and_payload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "labels.json"
            p.write_text(json.dumps({"photo-a": "yes", "photo-b": "no"}))
            out = root / "out"
            out.mkdir()
            result = import_legacy_observations(
                snapshot_id="fixture",
                inputs=(ObservationInput("labels", "image_is_usable_candidate", p),),
                output_root=out,
            )
            self.assertEqual(
                result,
                import_legacy_observations(
                    snapshot_id="fixture",
                    inputs=(ObservationInput("labels", "image_is_usable_candidate", p),),
                    output_root=out,
                ),
            )
            rows = pq.read_table(result / "observations.parquet").to_pylist()
            self.assertEqual(len(rows), 2)
            self.assertTrue(
                all(
                    r["origin"] == "legacy_import" and r["task"] == "image_is_usable_candidate"
                    for r in rows
                )
            )


if __name__ == "__main__":
    unittest.main()
