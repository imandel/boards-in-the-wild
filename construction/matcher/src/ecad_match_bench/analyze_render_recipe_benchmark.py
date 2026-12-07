"""Analyze Edge.Cuts render recipes on calibration, negatives, and held-out positives."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.geometry import normalized_corner_delta

COORDINATE_PRESERVING = {
    "v3_base",
    "v3_base_edge_native",
    "v3_base_edge_bold",
    "v3_mask_silk_edge_native",
    "v3_silk_edge_native",
    "v3_edge_only",
}


def _gate(row: dict[str, Any], prefix: str = "") -> bool:
    def value(key: str) -> Any:
        return row[prefix + key]

    return bool(
        value("status") == "succeeded"
        and value("inlier_count") >= 8
        and value("inlier_ratio") >= 0.1
        and min(value("source_grid_coverage"), value("target_grid_coverage")) >= 0.125
        and (value("symmetric_error_median") or 999) <= 8
        and 0.001 <= (value("projected_area_ratio") or -1) <= 2
        and (value("projected_in_frame_fraction") or 0) >= 0.3
        and value("orientation_preserved")
    )


def _load_rows(paths: list[Path]) -> dict[str, dict[str, Any]]:
    output = {}
    for path in paths:
        for row in pq.read_table(path).to_pylist():
            output[row["pair_id"]] = row
    return output


def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
    return sum(bool(row[key]) for row in rows) / len(rows) if rows else None


def _close_rate(rows: list[dict[str, Any]], key: str, threshold: float) -> float | None:
    return (
        sum(row[key] is not None and row[key] <= threshold for row in rows) / len(rows)
        if rows
        else None
    )


def _calibration_metrics(
    *,
    pairs_path: Path,
    loma_path: Path,
    roma_paths: list[Path],
    input_hash_paths: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    loma = {row["pair_id"]: row for row in pq.read_table(loma_path).to_pylist()}
    roma = _load_rows(roma_paths)
    input_hashes = {}
    for path in input_hash_paths:
        for row in pq.read_table(path).to_pylist():
            input_hashes[row["file_location_id"]] = row
    records = []
    for pair_id, pair in pairs.items():
        if pair_id not in roma:
            continue
        loma_row = loma[pair_id]
        roma_row = roma[pair_id]
        agreement = roma_row["loma_roma_corner_delta"]
        record = {
            "pair_id": pair_id,
            "reference_subject_id": pair["reference_subject_id"],
            "recipe_variant": pair["recipe_variant"],
            "cohort": pair["cohort"],
            "loma_gate": _gate(loma_row),
            "roma_gate": _gate(roma_row, "q75_"),
            "consensus_2pct": bool(
                _gate(loma_row)
                and _gate(roma_row, "q75_")
                and agreement is not None
                and agreement <= 0.02
            ),
            "loma_corner_delta_to_legacy": None,
            "roma_corner_delta_to_legacy": None,
        }
        if pair["legacy_h_raw_json"] and pair["recipe_variant"] in COORDINATE_PRESERVING:
            dimensions = input_hashes[pair["photo_file_location_id"]]
            target_size = (dimensions["decode_width"], dimensions["decode_height"])
            legacy = np.asarray(json.loads(pair["legacy_h_raw_json"]), dtype=np.float64)
            if loma_row["homography_json"]:
                record["loma_corner_delta_to_legacy"] = normalized_corner_delta(
                    np.asarray(json.loads(loma_row["homography_json"]), dtype=np.float64),
                    legacy,
                    source_size=(1200, 1200),
                    target_size=target_size,
                )
            if roma_row["q75_homography_json"]:
                record["roma_corner_delta_to_legacy"] = normalized_corner_delta(
                    np.asarray(json.loads(roma_row["q75_homography_json"]), dtype=np.float64),
                    legacy,
                    source_size=(1200, 1200),
                    target_size=target_size,
                )
        records.append(record)
    edge_subjects = {
        row["reference_subject_id"]
        for row in records
        if row["recipe_variant"] == "v3_base_edge_native"
    }
    if not edge_subjects:
        edge_subjects = {row["reference_subject_id"] for row in records}
    metrics = []
    for variant in sorted({row["recipe_variant"] for row in records}):
        for cohort in sorted({row["cohort"] for row in records}):
            rows = [
                row
                for row in records
                if row["recipe_variant"] == variant
                and row["cohort"] == cohort
                and row["reference_subject_id"] in edge_subjects
            ]
            if not rows:
                continue
            metrics.append(
                {
                    "recipe_variant": variant,
                    "cohort": cohort,
                    "subjects": len(rows),
                    "loma_gate_rate": _rate(rows, "loma_gate"),
                    "roma_gate_rate": _rate(rows, "roma_gate"),
                    "consensus_2pct_rate": _rate(rows, "consensus_2pct"),
                    "loma_close_to_legacy_2pct_rate": _close_rate(
                        rows, "loma_corner_delta_to_legacy", 0.02
                    ),
                    "roma_close_to_legacy_2pct_rate": _close_rate(
                        rows, "roma_corner_delta_to_legacy", 0.02
                    ),
                }
            )
    return records, metrics


def _heldout_metrics(
    *,
    edge_pairs_path: Path,
    edge_loma_path: Path,
    edge_roma_path: Path,
    edge_input_hashes_path: Path,
    baseline_loma_path: Path,
    baseline_roma_path: Path,
    baseline_input_hashes_path: Path,
    candidate_variant: str,
) -> list[dict[str, Any]]:
    pairs = {row["pair_id"]: row for row in pq.read_table(edge_pairs_path).to_pylist()}
    edge_loma = {row["pair_id"]: row for row in pq.read_table(edge_loma_path).to_pylist()}
    edge_roma = {row["pair_id"]: row for row in pq.read_table(edge_roma_path).to_pylist()}
    baseline_loma = {
        row["benchmark_row_id"]: row for row in pq.read_table(baseline_loma_path).to_pylist()
    }
    baseline_roma = {
        row["benchmark_row_id"]: row
        for row in pq.read_table(baseline_roma_path).to_pylist()
        if row["method_id"] == "romav2_certainty_q75"
    }
    edge_hashes = {
        row["file_location_id"]: row for row in pq.read_table(edge_input_hashes_path).to_pylist()
    }
    baseline_hashes = {
        row["file_location_id"]: row
        for row in pq.read_table(baseline_input_hashes_path).to_pylist()
    }
    records: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for pair_id, pair in pairs.items():
        reference = pair["reference_subject_id"]
        if reference not in baseline_loma:
            continue
        legacy = np.asarray(json.loads(pair["legacy_h_raw_json"]), dtype=np.float64)
        edge_dimensions = edge_hashes[pair["photo_file_location_id"]]
        target_size = (edge_dimensions["decode_width"], edge_dimensions["decode_height"])
        variants = {
            "v3_base": (baseline_loma[reference], baseline_roma[reference]),
            candidate_variant: (edge_loma[pair_id], edge_roma[pair_id]),
        }
        for variant, (loma_row, roma_row) in variants.items():
            if variant == "v3_base":
                loma_h = loma_row["homography_json"]
                roma_h = roma_row["homography_json"]
                agreement = None
                if loma_h and roma_h:
                    baseline_dimensions = baseline_hashes[pair["photo_file_location_id"]]
                    agreement = normalized_corner_delta(
                        np.asarray(json.loads(loma_h), dtype=np.float64),
                        np.asarray(json.loads(roma_h), dtype=np.float64),
                        source_size=(1200, 1200),
                        target_size=(
                            baseline_dimensions["decode_width"],
                            baseline_dimensions["decode_height"],
                        ),
                    )
                roma_gate = _gate(roma_row)
                roma_json = roma_h
            else:
                loma_h = loma_row["homography_json"]
                roma_json = roma_row["q75_homography_json"]
                agreement = roma_row["loma_roma_corner_delta"]
                roma_gate = _gate(roma_row, "q75_")
            loma_gate = _gate(loma_row)
            loma_delta = (
                normalized_corner_delta(
                    np.asarray(json.loads(loma_h), dtype=np.float64),
                    legacy,
                    source_size=(1200, 1200),
                    target_size=target_size,
                )
                if loma_h
                else None
            )
            roma_delta = (
                normalized_corner_delta(
                    np.asarray(json.loads(roma_json), dtype=np.float64),
                    legacy,
                    source_size=(1200, 1200),
                    target_size=target_size,
                )
                if roma_json
                else None
            )
            records[(variant, pair["cohort"])].append(
                {
                    "loma_gate": loma_gate,
                    "roma_gate": roma_gate,
                    "consensus": bool(
                        loma_gate and roma_gate and agreement is not None and agreement <= 0.02
                    ),
                    "loma_delta": loma_delta,
                    "roma_delta": roma_delta,
                }
            )
    metrics = []
    for (variant, cohort), rows in sorted(records.items()):
        metrics.append(
            {
                "recipe_variant": variant,
                "cohort": cohort,
                "subjects": len(rows),
                "loma_gate_rate": _rate(rows, "loma_gate"),
                "roma_gate_rate": _rate(rows, "roma_gate"),
                "consensus_2pct_rate": _rate(rows, "consensus"),
                "loma_close_to_legacy_2pct_rate": _close_rate(rows, "loma_delta", 0.02),
                "roma_close_to_legacy_2pct_rate": _close_rate(rows, "roma_delta", 0.02),
            }
        )
    return metrics


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    calibration_records, calibration_metrics = _calibration_metrics(
        pairs_path=args.calibration_pairs,
        loma_path=args.calibration_loma,
        roma_paths=args.calibration_roma,
        input_hash_paths=args.calibration_input_hashes,
    )
    layer_records, layer_metrics = _calibration_metrics(
        pairs_path=args.layer_pairs,
        loma_path=args.layer_loma,
        roma_paths=[args.layer_roma],
        input_hash_paths=[args.layer_input_hashes],
    )
    calibration_records.extend(layer_records)
    calibration_metrics.extend(layer_metrics)
    heldout_metrics = _heldout_metrics(
        edge_pairs_path=args.heldout_edge_pairs,
        edge_loma_path=args.heldout_edge_loma,
        edge_roma_path=args.heldout_edge_roma,
        edge_input_hashes_path=args.heldout_edge_input_hashes,
        baseline_loma_path=args.heldout_baseline_loma,
        baseline_roma_path=args.heldout_baseline_roma,
        baseline_input_hashes_path=args.heldout_baseline_input_hashes,
        candidate_variant="v3_base_edge_native",
    )
    mask_heldout_metrics = _heldout_metrics(
        edge_pairs_path=args.heldout_mask_pairs,
        edge_loma_path=args.heldout_mask_loma,
        edge_roma_path=args.heldout_mask_roma,
        edge_input_hashes_path=args.heldout_mask_input_hashes,
        baseline_loma_path=args.heldout_baseline_loma,
        baseline_roma_path=args.heldout_baseline_roma,
        baseline_input_hashes_path=args.heldout_baseline_input_hashes,
        candidate_variant="v3_mask_silk_edge_native",
    )
    heldout_by_key = {
        (row["recipe_variant"], row["cohort"]): row
        for row in heldout_metrics + mask_heldout_metrics
    }
    heldout_metrics = list(heldout_by_key.values())
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    records_path = stage / "calibration_records.parquet"
    calibration_path = stage / "calibration_metrics.parquet"
    heldout_path = stage / "heldout_metrics.parquet"
    pq.write_table(pa.Table.from_pylist(calibration_records), records_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(calibration_metrics), calibration_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(heldout_metrics), heldout_path, compression="zstd")
    summary = {
        "schema_version": "render-recipe-benchmark-analysis/v2",
        "calibration_common_edge_subjects": len(
            {
                row["reference_subject_id"]
                for row in calibration_records
                if row["recipe_variant"] == "v3_base_edge_native"
            }
        ),
        "recommendation": {
            "v3_mask_silk_edge_native": "best tested KiCad representation: removes Fab/drill clutter and draws native-width Edge.Cuts; advance to set-level evaluation",
            "v3_base_edge_native": "modest improvement over v3_base but weaker than mask+silk+edge",
            "v3_base_edge_bold": "do not prefer: higher negative consensus and weaker challenge retention than native-width edge",
            "v3_edge_only": "reject as primary representation",
            "v3_clip_bold": "retain as alternate proposal, including Eagle; it changes crop coordinates and is not a drop-in canonical replacement",
            "base_and_clip_bold": "weaker controls; do not promote",
            "v3_silk_edge_native": "weaker than retaining mask openings; do not prefer",
        },
        "limitations": [
            "custom coordinate-preserving Edge.Cuts derivation covers KiCad-normalized artifacts only",
            "Eagle .brd subjects require a separate native coordinate-preserving outline implementation",
            "legacy homographies are weak regression evidence rather than exact corner truth",
        ],
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "render-recipe-benchmark-analysis-success/v1",
        "calibration_records_sha256": sha256_file(records_path),
        "calibration_metrics_sha256": sha256_file(calibration_path),
        "heldout_metrics_sha256": sha256_file(heldout_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-pairs", type=Path, required=True)
    parser.add_argument("--calibration-loma", type=Path, required=True)
    parser.add_argument("--calibration-roma", type=Path, action="append", required=True)
    parser.add_argument("--calibration-input-hashes", type=Path, action="append", required=True)
    parser.add_argument("--layer-pairs", type=Path, required=True)
    parser.add_argument("--layer-loma", type=Path, required=True)
    parser.add_argument("--layer-roma", type=Path, required=True)
    parser.add_argument("--layer-input-hashes", type=Path, required=True)
    parser.add_argument("--heldout-edge-pairs", type=Path, required=True)
    parser.add_argument("--heldout-edge-loma", type=Path, required=True)
    parser.add_argument("--heldout-edge-roma", type=Path, required=True)
    parser.add_argument("--heldout-edge-input-hashes", type=Path, required=True)
    parser.add_argument("--heldout-mask-pairs", type=Path, required=True)
    parser.add_argument("--heldout-mask-loma", type=Path, required=True)
    parser.add_argument("--heldout-mask-roma", type=Path, required=True)
    parser.add_argument("--heldout-mask-input-hashes", type=Path, required=True)
    parser.add_argument("--heldout-baseline-loma", type=Path, required=True)
    parser.add_argument("--heldout-baseline-roma", type=Path, required=True)
    parser.add_argument("--heldout-baseline-input-hashes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
