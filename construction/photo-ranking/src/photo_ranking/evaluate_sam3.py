"""Merge and evaluate SAM 3.1 predictions on grouped photo candidates."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "ecad-sam3.1-representative-evaluation/v1"


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def recall_at_k(groups: dict[str, list[dict[str, Any]]], score: Callable[[dict[str, Any]], float], k: int) -> float:
    hits = 0
    for candidates in groups.values():
        ranked = sorted(candidates, key=lambda row: (-score(row), row["example_id"]))
        hits += any(row["is_accepted_reference"] for row in ranked[:k])
    return hits / len(groups)


def finite(value: Any, default: float = -1e30) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate-groups", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--expected-shards", type=int, required=True)
    parser.add_argument("--grounding-dino", type=Path, required=True)
    parser.add_argument("--siglip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    shard_paths = sorted(args.prediction_dir.glob("*.parquet"))
    if len(shard_paths) != args.expected_shards:
        raise RuntimeError(f"expected {args.expected_shards} shards, got {len(shard_paths)}")
    raw = [row for path in shard_paths for row in pq.read_table(path).to_pylist()]
    keys = [(row["example_id"], row["prompt"]) for row in raw]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate example/prompt predictions")
    manifest_rows = pq.read_table(args.manifest).to_pylist()
    manifest = {row["example_id"]: row for row in manifest_rows}
    if len(manifest) != len(manifest_rows):
        raise RuntimeError("duplicate manifest example IDs")
    prediction_ids = {row["example_id"] for row in raw}
    if prediction_ids != set(manifest):
        raise RuntimeError("predictions do not exactly cover manifest IDs")
    prompts = sorted({row["prompt"] for row in raw if row["status"] == "ok"})
    by_example: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    errors: dict[str, str] = {}
    for row in raw:
        if row["status"] == "ok":
            by_example[row["example_id"]][row["prompt"]] = row
        else:
            errors[row["example_id"]] = row["error"]
    observations = []
    for example_id in sorted(manifest):
        source = manifest[example_id]
        prediction_map = by_example.get(example_id, {})
        if example_id not in errors and set(prediction_map) != set(prompts):
            raise RuntimeError(f"incomplete prompts for {example_id}")
        row: dict[str, Any] = {
            "example_id": example_id,
            "file_location_id": source["file_location_id"],
            "status": "error" if example_id in errors else "ok",
            "error": errors.get(example_id, ""),
        }
        for prompt in prompts:
            prediction = prediction_map.get(prompt)
            prefix = f"sam3_{slug(prompt)}"
            row[f"{prefix}_max_score"] = finite(prediction.get("max_score"), 0.0) if prediction else 0.0
            row[f"{prefix}_instance_count"] = int(prediction.get("instance_count", 0)) if prediction else 0
            row[f"{prefix}_score_sum"] = finite(prediction.get("score_sum"), 0.0) if prediction else 0.0
            areas = prediction.get("mask_area_fractions", []) if prediction else []
            row[f"{prefix}_max_mask_area_fraction"] = max(areas, default=0.0)
            row[f"{prefix}_mask_union_area_fraction"] = finite(prediction.get("mask_union_area_fraction"), 0.0) if prediction else 0.0
            row[f"{prefix}_top_boxes_xyxy_normalized"] = prediction.get("boxes_xyxy_normalized", []) if prediction else []
        row["sam3_population_margin"] = row.get("sam3_populated_circuit_board_max_score", 0.0) - row.get(
            "sam3_bare_printed_circuit_board_max_score", 0.0
        )
        row["sam3_component_family_max_sum"] = sum(
            row.get(f"sam3_{name}_max_score", 0.0)
            for name in ("electronic_component", "integrated_circuit", "connector", "capacitor", "resistor")
        )
        row["sam3_component_family_instance_count"] = sum(
            row.get(f"sam3_{name}_instance_count", 0)
            for name in ("electronic_component", "integrated_circuit", "connector", "capacitor", "resistor")
        )
        observations.append(row)
    grounding = {row["example_id"]: row for row in pq.read_table(args.grounding_dino).to_pylist()}
    siglip = {row["example_id"]: row for row in pq.read_table(args.siglip).to_pylist()}
    observation_map = {row["example_id"]: row for row in observations}
    candidates = pq.read_table(args.candidate_groups).to_pylist()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing = 0
    for candidate in candidates:
        observation = observation_map.get(candidate["example_id"])
        if observation is None:
            missing += 1
            continue
        gdino = grounding.get(candidate["example_id"], {})
        old_siglip = siglip.get(candidate["example_id"], {})
        groups[candidate["group_id"]].append(
            {
                **candidate,
                **observation,
                "grounding_dino_board_score": finite(gdino.get("board_score"), 0.0),
                "grounding_dino_component_evidence": finite(gdino.get("component_evidence"), 0.0),
                "grounding_dino_component_count": int(gdino.get("component_count", 0) or 0),
                "legacy_siglip_score": finite(old_siglip.get("legacy_siglip_keep_score"), 0.0),
            }
        )
    if missing or len(groups) != len({row["group_id"] for row in candidates}):
        raise RuntimeError(f"candidate join incomplete: missing={missing}")
    signals = {
        "legacy_siglip_score": "legacy_siglip_score",
        "grounding_dino_board_score": "grounding_dino_board_score",
        "grounding_dino_component_evidence": "grounding_dino_component_evidence",
        "sam3_population_margin": "sam3_population_margin",
        "sam3_component_family_max_sum": "sam3_component_family_max_sum",
        "sam3_component_family_instance_count": "sam3_component_family_instance_count",
    }
    for prompt in prompts:
        prefix = f"sam3_{slug(prompt)}"
        signals[f"{prefix}_max_score"] = f"{prefix}_max_score"
        signals[f"{prefix}_instance_count"] = f"{prefix}_instance_count"
        signals[f"{prefix}_score_sum"] = f"{prefix}_score_sum"
    metrics = {}
    for name, field in signals.items():
        metrics[name] = {
            f"recall_at_{k}": recall_at_k(groups, lambda row, field=field: finite(row.get(field)), k)
            for k in (1, 3, 5, 8, 16)
        }
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_unpromoted",
        "manifest_images": len(manifest),
        "technical_image_errors": len(errors),
        "prediction_rows": len(raw),
        "prompts": prompts,
        "candidate_pair_rows": len(candidates),
        "cad_side_groups": len(groups),
        "metrics": metrics,
    }
    args.out.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(sorted(raw, key=lambda row: (row["example_id"], row["prompt"]))), args.out / "sam3_raw_predictions.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(observations), args.out / "sam3_photo_observations.parquet", compression="zstd")
    (args.out / "evaluation.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    temporary = args.out / "success.json.partial"
    temporary.write_text(json.dumps({"status": "experimental_unpromoted", "rows": len(observations)}, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.out / "success.json")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
