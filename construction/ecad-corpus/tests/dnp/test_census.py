import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.dnp import build_dnp_census


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_census_is_immutable_idempotent_and_preserves_drift(tmp_path: Path) -> None:
    inputs = tmp_path / "normalized"
    inputs.mkdir()
    good = b'''(kicad_pcb (footprint "R" (layer "F.Cu") (at 1 2)
      (property "Reference" "R1") (attr dnp)
      (pad "1" smd rect (at 0 0) (size 1 2) (layers "F.Cu"))))'''
    good_path = inputs / "good.kicad_pcb"
    good_path.write_bytes(good)
    drift_path = inputs / "drift.kicad_pcb"
    drift_path.write_bytes(b"(kicad_pcb)")
    table_path = tmp_path / "normalized.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "success": True,
                    "normalized_board_row_id": "row-good",
                    "normalized_board_id": "board-good",
                    "cad_asset_id": "cad-good",
                    "design_id": "design-good",
                    "source_dataset": "fixture",
                    "source_format": "kicad",
                    "canonical_format": "kicad_pcb",
                    "normalized_board_path": str(good_path),
                    "normalized_size_bytes": len(good),
                    "normalized_sha256": sha(good),
                },
                {
                    "success": True,
                    "normalized_board_row_id": "row-drift",
                    "normalized_board_id": "board-drift",
                    "cad_asset_id": "cad-drift",
                    "design_id": "design-drift",
                    "source_dataset": "fixture",
                    "source_format": "kicad",
                    "canonical_format": "kicad_pcb",
                    "normalized_board_path": str(drift_path),
                    "normalized_size_bytes": len(drift_path.read_bytes()),
                    "normalized_sha256": "0" * 64,
                },
            ]
        ),
        table_path,
    )
    output = tmp_path / "output"
    result = build_dnp_census(
        normalized_boards=table_path, allow_root=inputs, output_directory=output, workers=2
    )
    assert result["parse_successes"] == 1
    assert result["parse_failures"] == 1
    assert result["unique_dnp_components"] == 1
    assert result["geometry_valid_components"] == 1
    attempts = pq.read_table(output / "attempts.parquet").to_pylist()
    failure = next(row for row in attempts if row["status"] == "failure")
    assert failure["reason_code"] == "sha256_mismatch"
    before = (output / "dnp_components.parquet").read_bytes()
    rerun = build_dnp_census(
        normalized_boards=table_path, allow_root=inputs, output_directory=output, workers=1
    )
    assert rerun["config_fingerprint"] == result["config_fingerprint"]
    assert (output / "dnp_components.parquet").read_bytes() == before
    assert json.loads((output / "success.json").read_text())["unique_dnp_components"] == 1
