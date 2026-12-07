"""Generate bounded orthographic KiCad 3D render candidates for registration experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def _order(row: dict[str, Any]) -> str:
    return hashlib.sha256(f"kicad-3d-pilot/v1:{row['benchmark_row_id']}".encode()).hexdigest()


def run(
    *, cohort_path: Path, executable: Path, output_dir: Path, limit: int = 24
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    for row in pq.read_table(cohort_path).to_pylist():
        if (
            row["evidence_tier"] in {"accepted_75_150", "accepted_150_plus"}
            and Path(row["normalized_board_path"]).suffix == ".kicad_pcb"
        ):
            candidates.setdefault((row["normalized_board_id"], row["side"]), row)
    selected = sorted(candidates.values(), key=_order)[:limit]
    version = subprocess.run(
        [str(executable), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "renders"
    media.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, row in enumerate(selected):
        source = Path(row["normalized_board_path"])
        name = f"{index:04d}_{row['normalized_board_id']}_{row['side']}_orthographic.png"
        temporary_output = media / name
        command = [
            str(executable),
            "pcb",
            "render",
            str(source),
            "--output",
            str(temporary_output),
            "--width",
            "1200",
            "--height",
            "1200",
            "--side",
            "top" if row["side"] == "F" else "bottom",
            "--background",
            "transparent",
            "--quality",
            "high",
        ]
        before = time.monotonic()
        completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
        succeeded = completed.returncode == 0 and temporary_output.is_file()
        records.append(
            {
                "benchmark_row_id": row["benchmark_row_id"],
                "normalized_board_id": row["normalized_board_id"],
                "side": row["side"],
                "source_format": row["source_format"],
                "normalized_board_path": str(source),
                "normalized_board_sha256": sha256_file(source),
                "legacy_render_path": row["experiment_render_path"],
                "legacy_h_raw_json": row["legacy_h_raw_json"],
                "photo_file_location_id": row["photo_file_location_id"],
                "photo_path": row["photo_path"],
                "output_path": str(output_dir / "renders" / name) if succeeded else "",
                "output_sha256": sha256_file(temporary_output) if succeeded else "",
                "status": "succeeded" if succeeded else "failed",
                "reason_code": "rendered" if succeeded else "kicad_render_failed",
                "returncode": completed.returncode,
                "runtime_seconds": time.monotonic() - before,
                "stdout": completed.stdout[-4000:],
                "stderr": completed.stderr[-4000:],
            }
        )
        print(f"[{index + 1}/{len(selected)}] {records[-1]['status']}", flush=True)
    records_path = stage / "records.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    summary = {
        "schema_version": "kicad-orthographic-3d-render-pilot/v1",
        "planned": len(selected),
        "succeeded": sum(row["status"] == "succeeded" for row in records),
        "failed": sum(row["status"] != "succeeded" for row in records),
        "runtime_seconds": time.monotonic() - started,
        "tool": str(executable),
        "tool_version": version,
        "cohort_sha256": sha256_file(cohort_path),
        "configuration": {
            "width": 1200,
            "height": 1200,
            "view": "side_top_or_bottom",
            "projection": "orthographic",
            "background": "transparent",
            "quality": "high",
        },
        "limitations": [
            "3D model dependencies are resolved by KiCad and not yet captured as release objects",
            "3D-render pixels do not share the legacy 2D render coordinate frame until a bridge transform is estimated",
        ],
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "kicad-orthographic-3d-render-pilot-success/v1",
        "records_sha256": sha256_file(records_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=24)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                cohort_path=args.cohort,
                executable=args.executable,
                output_dir=args.output_dir,
                limit=args.limit,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
