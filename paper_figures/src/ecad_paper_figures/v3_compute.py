"""Camera-ready v3 compute: the completion run's GPU hours and feature counts from its receipts.

Sums ``runtime_seconds`` over the completion run's shard summaries (the same basis as the
v2 compute table: per-shard runtimes, not job wall time) and counts unique LoMa-R feature
assets in the frozen and completion feature records.

    python -m ecad_paper_figures.v3_compute --config configs/camera_ready_compute_v3.json \
        --output /data/ecad-corpus-runs/paper-cr-v3-compute-v1
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .cr_common import code_revision, promote, write_json, write_macros

VERSION = "paper-cr-v3-compute/v1"


def _manifest(files: list[str]) -> dict[str, str]:
    return {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}


def compute(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    run = config["completion_run_main"]
    frozen = config["frozen_pipeline_root"]
    v2 = json.loads(Path(config["v2_compute_summary"]).read_text())["rows"]
    steps = {"loma_features": 16, "loma_attempts": 128, "roma_attempts": 320}
    out: dict[str, Any] = {"steps": {}}
    files: list[str] = []
    for step, expected in steps.items():
        summaries = sorted(glob.glob(f"{run}/{step}/shard_*/summary.json"))
        if len(summaries) != expected:
            raise ValueError(f"{step}: {len(summaries)} shard summaries, expected {expected}")
        files += summaries
        data = [json.loads(Path(f).read_text()) for f in summaries]
        out["steps"][step] = {
            "shards": len(data),
            "runtime_seconds": sum(float(d["runtime_seconds"]) for d in data),
            "planned": sum(int(d.get("planned", d.get("planned_pairs", 0))) for d in data),
        }
    frozen_records = sorted(glob.glob(f"{frozen}/loma_features_batch*_v1/shard_*/records.parquet"))
    completion_records = sorted(glob.glob(f"{run}/loma_features/shard_*/records.parquet"))
    files += frozen_records + completion_records
    frozen_ids = [r for f in frozen_records for r in pq.read_table(f, columns=["asset_id"]).column(0).to_pylist()]
    completion_ids = [r for f in completion_records for r in pq.read_table(f, columns=["asset_id"]).column(0).to_pylist()]
    out["features"] = {
        "frozen_extractions": len(frozen_ids),
        "frozen_unique": len(set(frozen_ids)),
        "completion_extractions": len(completion_ids),
        "completion_unique": len(set(completion_ids)),
        "union_unique": len(set(frozen_ids) | set(completion_ids)),
        "overlap": len(set(frozen_ids) & set(completion_ids)),
    }
    if out["features"]["frozen_extractions"] != int(v2["loma_feature_items"]):
        raise ValueError("frozen feature extractions do not match the v2 compute table")
    h = {k: out["steps"][k]["runtime_seconds"] / 3600 for k in steps}
    out["gpu_hours"] = {
        "completion_features": h["loma_features"],
        "completion_loma_matching": h["loma_attempts"],
        "completion_roma": h["roma_attempts"],
        "completion_total": sum(h.values()),
        "all_features": v2["loma_feature_gpu_hours"] + h["loma_features"],
        "all_loma_matching": v2["loma_match_gpu_hours"] + h["loma_attempts"],
        "all_roma": v2["roma_gpu_hours"] + h["roma_attempts"],
        "all_total": v2["gpu_hours_total"] + sum(h.values()),
    }
    g, f = out["gpu_hours"], out["features"]
    macros = {
        "fGpuHoursLomaFeaturesCompletion": f"{g['completion_features']:.1f}",
        "fGpuHoursLomaMatchingCompletion": f"{g['completion_loma_matching']:.1f}",
        "fGpuHoursRomaCompletion": f"{g['completion_roma']:.1f}",
        "fGpuHoursCompletion": f"{g['completion_total']:.1f}",
        "fGpuHoursLomaFeaturesAll": f"{g['all_features']:.1f}",
        "fGpuHoursLomaMatchingAll": f"{g['all_loma_matching']:.1f}",
        "fGpuHoursRomaAll": f"{g['all_roma']:.1f}",
        "fGpuHoursTotalAll": f"{g['all_total']:.1f}",
        "nLomaFeatureImagesFrozenUnique": f"{f['frozen_unique']:,}",
        "nLomaFeatureImagesCompletion": f"{f['completion_unique']:,}",
        "nLomaFeatureImagesAll": f"{f['union_unique']:,}",
    }
    out["input_manifest_sha256"] = hashlib.sha256(json.dumps(_manifest(files), sort_keys=True).encode()).hexdigest()
    return out, macros


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    result, macros = compute(config)
    request = {"schema_version": VERSION, "config": config, "input_manifest_sha256": result["input_manifest_sha256"]}

    def build(tmp: Path) -> dict[str, Any]:
        write_json(tmp / "v3_compute.json", result)
        write_macros(tmp / "numbers_v3_compute.tex", macros, f"Generated by {VERSION}; per-shard runtime sums.")
        return {"code_revision": code_revision(Path(__file__).parent), **result["gpu_hours"], **result["features"]}

    print(json.dumps(promote(args.output, request, build), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
