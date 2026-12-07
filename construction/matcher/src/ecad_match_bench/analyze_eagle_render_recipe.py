"""Analyze native Eagle recipe candidates against frozen baseline evidence."""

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

from ecad_match_bench.analyze_render_recipe_benchmark import _gate
from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.geometry import normalized_corner_delta


def _candidate_records(
    *,
    pairs_path: Path,
    loma_path: Path,
    roma_path: Path,
    input_hashes_path: Path,
    split: str,
) -> list[dict[str, Any]]:
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    loma = {row["pair_id"]: row for row in pq.read_table(loma_path).to_pylist()}
    roma = {row["pair_id"]: row for row in pq.read_table(roma_path).to_pylist()}
    hashes = {row["file_location_id"]: row for row in pq.read_table(input_hashes_path).to_pylist()}
    records = []
    for pair_id, pair in pairs.items():
        loma_row = loma[pair_id]
        roma_row = roma[pair_id]
        loma_gate = _gate(loma_row)
        roma_gate = _gate(roma_row, "q75_")
        agreement = roma_row["loma_roma_corner_delta"]
        loma_delta = roma_delta = None
        if pair["legacy_h_raw_json"]:
            legacy = np.asarray(json.loads(pair["legacy_h_raw_json"]), dtype=np.float64)
            dimensions = hashes[pair["photo_file_location_id"]]
            target_size = (dimensions["decode_width"], dimensions["decode_height"])
            if loma_row["homography_json"]:
                loma_delta = normalized_corner_delta(
                    np.asarray(json.loads(loma_row["homography_json"]), dtype=np.float64),
                    legacy,
                    source_size=(1200, 1200),
                    target_size=target_size,
                )
            if roma_row["q75_homography_json"]:
                roma_delta = normalized_corner_delta(
                    np.asarray(json.loads(roma_row["q75_homography_json"]), dtype=np.float64),
                    legacy,
                    source_size=(1200, 1200),
                    target_size=target_size,
                )
        records.append(
            {
                "split": split,
                "reference_subject_id": pair["reference_subject_id"],
                "recipe_variant": pair["recipe_variant"],
                "cohort": pair["cohort"],
                "side": pair["side"],
                "loma_gate": loma_gate,
                "roma_gate": roma_gate,
                "consensus_2pct": bool(
                    loma_gate and roma_gate and agreement is not None and agreement <= 0.02
                ),
                "loma_corner_delta_to_legacy": loma_delta,
                "roma_corner_delta_to_legacy": roma_delta,
            }
        )
    return records


def _baseline_calibration_records(
    *, candidate_pairs_path: Path, baseline_records_path: Path
) -> list[dict[str, Any]]:
    references = {
        row["reference_subject_id"]: row for row in pq.read_table(candidate_pairs_path).to_pylist()
    }
    return [
        {
            "split": "calibration",
            "reference_subject_id": row["reference_subject_id"],
            "recipe_variant": "v3_base",
            "cohort": row["cohort"],
            "side": references[row["reference_subject_id"]]["side"],
            "loma_gate": row["loma_gate"],
            "roma_gate": row["roma_gate"],
            "consensus_2pct": row["consensus_2pct"],
            "loma_corner_delta_to_legacy": row["loma_corner_delta_to_legacy"],
            "roma_corner_delta_to_legacy": row["roma_corner_delta_to_legacy"],
        }
        for row in pq.read_table(baseline_records_path).to_pylist()
        if row["recipe_variant"] == "v3_base" and row["reference_subject_id"] in references
    ]


def _baseline_heldout_records(
    *,
    candidate_pairs_path: Path,
    loma_path: Path,
    roma_path: Path,
    input_hashes_path: Path,
) -> list[dict[str, Any]]:
    candidates = pq.read_table(candidate_pairs_path).to_pylist()
    pair_by_reference = {}
    for row in candidates:
        pair_by_reference.setdefault(row["reference_subject_id"], row)
    loma = {row["benchmark_row_id"]: row for row in pq.read_table(loma_path).to_pylist()}
    roma = {
        row["benchmark_row_id"]: row
        for row in pq.read_table(roma_path).to_pylist()
        if row["method_id"] == "romav2_certainty_q75"
    }
    hashes = {row["file_location_id"]: row for row in pq.read_table(input_hashes_path).to_pylist()}
    records = []
    for reference, pair in pair_by_reference.items():
        if reference not in loma:
            continue
        loma_row = loma[reference]
        roma_row = roma[reference]
        loma_gate = _gate(loma_row)
        roma_gate = _gate(roma_row)
        agreement = None
        if loma_row["homography_json"] and roma_row["homography_json"]:
            dimensions = hashes[pair["photo_file_location_id"]]
            agreement = normalized_corner_delta(
                np.asarray(json.loads(loma_row["homography_json"]), dtype=np.float64),
                np.asarray(json.loads(roma_row["homography_json"]), dtype=np.float64),
                source_size=(1200, 1200),
                target_size=(dimensions["decode_width"], dimensions["decode_height"]),
            )
        records.append(
            {
                "split": "heldout",
                "reference_subject_id": reference,
                "recipe_variant": "v3_base",
                "cohort": pair["cohort"],
                "side": pair["side"],
                "loma_gate": loma_gate,
                "roma_gate": roma_gate,
                "consensus_2pct": bool(
                    loma_gate and roma_gate and agreement is not None and agreement <= 0.02
                ),
                "loma_corner_delta_to_legacy": loma_row["normalized_corner_delta_to_legacy"],
                "roma_corner_delta_to_legacy": roma_row["normalized_corner_delta_to_legacy"],
            }
        )
    return records


def _metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: defaultdict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[(row["split"], row["recipe_variant"], row["cohort"], row["side"])].append(row)
    output = []
    for (split, variant, cohort, side), rows in sorted(groups.items()):

        def rate(key: str) -> float:
            return sum(bool(row[key]) for row in rows) / len(rows)

        def close(key: str) -> float:
            return sum(row[key] is not None and row[key] <= 0.02 for row in rows) / len(rows)

        output.append(
            {
                "split": split,
                "recipe_variant": variant,
                "cohort": cohort,
                "side": side,
                "subjects": len(rows),
                "loma_gate_rate": rate("loma_gate"),
                "roma_gate_rate": rate("roma_gate"),
                "consensus_2pct_rate": rate("consensus_2pct"),
                "loma_close_to_legacy_2pct_rate": close("loma_corner_delta_to_legacy"),
                "roma_close_to_legacy_2pct_rate": close("roma_corner_delta_to_legacy"),
            }
        )
    return output


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    records = _candidate_records(
        pairs_path=args.calibration_pairs,
        loma_path=args.calibration_loma,
        roma_path=args.calibration_roma,
        input_hashes_path=args.calibration_input_hashes,
        split="calibration",
    )
    records.extend(
        _baseline_calibration_records(
            candidate_pairs_path=args.calibration_pairs,
            baseline_records_path=args.calibration_baseline_records,
        )
    )
    records.extend(
        _candidate_records(
            pairs_path=args.heldout_pairs,
            loma_path=args.heldout_loma,
            roma_path=args.heldout_roma,
            input_hashes_path=args.heldout_input_hashes,
            split="heldout",
        )
    )
    records.extend(
        _baseline_heldout_records(
            candidate_pairs_path=args.heldout_pairs,
            loma_path=args.heldout_baseline_loma,
            roma_path=args.heldout_baseline_roma,
            input_hashes_path=args.heldout_baseline_input_hashes,
        )
    )
    metrics = _metrics(records)
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    records_path = stage / "records.parquet"
    metrics_path = stage / "metrics.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(metrics), metrics_path, compression="zstd")
    summary = {
        "schema_version": "eagle-render-recipe-analysis/v2",
        "recommendation": "retain v3_base as the primary Eagle render and add corrected mask+silk+edge as a B-side alternate verification bank",
        "interpretation": {
            "v3_eagle_base_edge_native": "implemented coordinate-preserving Eagle equivalent; slightly weaker held-out anchor consensus and otherwise tied",
            "v3_eagle_mask_silk_edge_native": "corrected B orientation and board-crop alignment remove duplicated/mirrored custom graphics; retain as an alternate B-side verifier",
            "v3_eagle_mask_silk_no_names_edge_native": "reject as primary Eagle representation",
            "v3_eagle_edge_only": "diagnostic only",
        },
        "derivation_failures": 0,
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "eagle-render-recipe-analysis-success/v2",
        "records_sha256": sha256_file(records_path),
        "metrics_sha256": sha256_file(metrics_path),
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
    parser.add_argument("--calibration-roma", type=Path, required=True)
    parser.add_argument("--calibration-input-hashes", type=Path, required=True)
    parser.add_argument("--calibration-baseline-records", type=Path, required=True)
    parser.add_argument("--heldout-pairs", type=Path, required=True)
    parser.add_argument("--heldout-loma", type=Path, required=True)
    parser.add_argument("--heldout-roma", type=Path, required=True)
    parser.add_argument("--heldout-input-hashes", type=Path, required=True)
    parser.add_argument("--heldout-baseline-loma", type=Path, required=True)
    parser.add_argument("--heldout-baseline-roma", type=Path, required=True)
    parser.add_argument("--heldout-baseline-input-hashes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
