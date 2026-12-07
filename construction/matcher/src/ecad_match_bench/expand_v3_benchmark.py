"""match-expand-v3 reproduction arm and throughput profile on the frozen matcher code.

``select``   seeded choice of already-attempted, non-protected production pairs, half
             with a frozen production consensus acceptance and half without, so both
             decisions are tested (purpose ``reproduction``).
``compare``  per-pair comparison of re-executed LoMa/RoMa attempts with the frozen
             attempts: status, homographies (exact JSON and max |dH| after scale
             normalisation), corner delta, and the 3%/2% consensus decisions computed by
             the production cascade scorer.
``profile``  wall-time breakdown of the production RoMa loop pieces (photo hash/decode,
             render decode, dense match, sampling, three MAGSAC fits) on a few pairs, to
             decide whether prefetching or CPU-side MAGSAC could pay off.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_inputs import sha256_file

VERSION = "match-expand-v3-benchmark/v1"
SEED = "match-expand-v3-reproduction-v1"


def _order(*parts: str) -> str:
    return hashlib.sha256("\0".join((SEED,) + parts).encode()).hexdigest()


def select(*, census_dir: Path, output_path: Path, per_decision: int = 100) -> dict[str, Any]:
    rows = pq.read_table(
        census_dir / "pair_census.parquet",
        columns=["pair_id", "attempted", "acc3", "protected_tier", "predicted_route"],
    ).to_pylist()
    eligible = [
        row
        for row in rows
        if row["attempted"] and not str(row["protected_tier"]).startswith("sealed")
    ]
    chosen = []
    for decision in (True, False):
        pool = sorted(
            (row for row in eligible if bool(row["acc3"]) is decision),
            key=lambda row: _order(str(decision), row["pair_id"]),
        )
        chosen += [{"pair_id": row["pair_id"], "purpose": "reproduction"} for row in pool[:per_decision]]
    chosen.sort(key=lambda row: row["pair_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(chosen), output_path)
    return {"pairs": len(chosen), "sha256": sha256_file(output_path)}


def _accepts(delta: float | None, geometry_gate: bool, threshold: float) -> bool:
    return bool(geometry_gate and delta is not None and float(delta) <= threshold)


def _normalised(value: str | None) -> np.ndarray | None:
    if not value:
        return None
    matrix = np.asarray(json.loads(value), dtype=np.float64)
    return matrix / matrix[2, 2] if matrix[2, 2] else matrix


def compare(*, run_dir: Path, frozen_inputs: Path, output_dir: Path) -> dict[str, Any]:
    from ecad_match_bench.analyze_set_level_cascade import _score

    pipe = frozen_inputs / "unified_match_pipeline_v1"
    new_loma = {
        str(row["pair_id"]): row
        for row in pq.read_table(run_dir / "loma_attempts_merged/attempts.parquet").to_pylist()
    }
    new_roma = {
        str(row["pair_id"]): row
        for row in pq.read_table(run_dir / "roma_attempts_merged/attempts.parquet").to_pylist()
    }
    old_loma: dict[str, dict[str, Any]] = {}
    old_roma: dict[str, dict[str, Any]] = {}
    for batch in range(1, 6):
        for row in pq.read_table(pipe / f"loma_attempts_batch{batch}_v1_merged/attempts.parquet").to_pylist():
            if row["pair_id"] in new_loma:
                old_loma[str(row["pair_id"])] = row
        for row in pq.read_table(pipe / f"roma_attempts_batch{batch}_v1_merged/attempts.parquet").to_pylist():
            if row["pair_id"] in new_roma:
                old_roma[str(row["pair_id"])] = row
    if set(old_roma) != set(new_roma) or set(old_loma) != set(new_loma):
        raise ValueError("reproduction pairs do not all have frozen attempts")
    rows = []
    for pair_id in sorted(new_roma):
        nl, ol, nr, orow = new_loma[pair_id], old_loma[pair_id], new_roma[pair_id], old_roma[pair_id]
        _, new_evidence = _score(nr, consensus_threshold=0.03)
        _, old_evidence = _score(orow, consensus_threshold=0.03)
        hn, ho = _normalised(nr["q75_homography_json"]), _normalised(orow["q75_homography_json"])
        ln, lo = _normalised(nl["homography_json"]), _normalised(ol["homography_json"])
        rows.append(
            {
                "pair_id": pair_id,
                "loma_status_equal": nl["status"] == ol["status"],
                "loma_inliers_new": nl["inlier_count"],
                "loma_inliers_frozen": ol["inlier_count"],
                "loma_homography_identical": nl["homography_json"] == ol["homography_json"],
                "loma_homography_max_abs_diff": float(np.max(np.abs(ln - lo))) if ln is not None and lo is not None else None,
                "roma_q75_status_equal": nr["q75_status"] == orow["q75_status"],
                "roma_q75_homography_identical": nr["q75_homography_json"] == orow["q75_homography_json"],
                "roma_q75_homography_max_abs_diff": float(np.max(np.abs(hn - ho))) if hn is not None and ho is not None else None,
                "roma_q75_inliers_new": nr["q75_inlier_count"],
                "roma_q75_inliers_frozen": orow["q75_inlier_count"],
                "delta_new": nr["loma_roma_corner_delta"],
                "delta_frozen": orow["loma_roma_corner_delta"],
                "geometry_gate_new": bool(new_evidence["geometry_gate"]),
                "geometry_gate_frozen": bool(old_evidence["geometry_gate"]),
                "acc3_new": _accepts(nr["loma_roma_corner_delta"], new_evidence["geometry_gate"], 0.03),
                "acc3_frozen": _accepts(orow["loma_roma_corner_delta"], old_evidence["geometry_gate"], 0.03),
                "acc2_new": _accepts(nr["loma_roma_corner_delta"], new_evidence["geometry_gate"], 0.02),
                "acc2_frozen": _accepts(orow["loma_roma_corner_delta"], old_evidence["geometry_gate"], 0.02),
            }
        )
    deltas = [
        abs(row["delta_new"] - row["delta_frozen"])
        for row in rows
        if row["delta_new"] is not None and row["delta_frozen"] is not None
    ]
    n = len(rows)
    summary = {
        "schema_version": VERSION,
        "pairs": n,
        "loma_status_equal": sum(row["loma_status_equal"] for row in rows),
        "loma_homography_identical": sum(row["loma_homography_identical"] for row in rows),
        "roma_q75_status_equal": sum(row["roma_q75_status_equal"] for row in rows),
        "roma_q75_homography_identical": sum(row["roma_q75_homography_identical"] for row in rows),
        "acc3_agree": sum(row["acc3_new"] == row["acc3_frozen"] for row in rows),
        "acc2_agree": sum(row["acc2_new"] == row["acc2_frozen"] for row in rows),
        "acc3_frozen_true": sum(row["acc3_frozen"] for row in rows),
        "acc3_new_true": sum(row["acc3_new"] for row in rows),
        "acc2_frozen_true": sum(row["acc2_frozen"] for row in rows),
        "acc2_new_true": sum(row["acc2_new"] for row in rows),
        "decision_flips": [
            {k: row[k] for k in ("pair_id", "delta_new", "delta_frozen", "acc3_new", "acc3_frozen", "acc2_new", "acc2_frozen")}
            for row in rows
            if row["acc3_new"] != row["acc3_frozen"] or row["acc2_new"] != row["acc2_frozen"]
        ],
        "delta_abs_diff_quantiles": {
            q: float(np.quantile(deltas, q)) for q in (0.5, 0.9, 0.99, 1.0)
        }
        if deltas
        else None,
        "gpu": json.loads((run_dir / "roma_attempts/shard_0000/summary.json").read_text())["gpu"],
        "runtime_seconds": {
            kind: json.loads((run_dir / f"{kind}/shard_0000/summary.json").read_text())["runtime_seconds"]
            for kind in ("loma_features", "loma_attempts", "roma_attempts")
        },
        "units": {
            "features": json.loads((run_dir / "loma_features/shard_0000/summary.json").read_text())["planned"],
            "pairs": n,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows), output_dir / "reproduction_pairs.parquet")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (output_dir / "success.json").write_text(
        json.dumps(
            {
                "schema_version": f"{VERSION}-success",
                "outputs": {
                    name: sha256_file(output_dir / name)
                    for name in ("reproduction_pairs.parquet", "summary.json")
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return summary


def profile(*, shortlist_path: Path, limit: int, output_path: Path) -> dict[str, Any]:
    import cv2
    import torch

    from ecad_match_bench.geometry import estimate_homography
    from ecad_match_bench.real_registration_experiment import _load_romav2, _sha256_stream, _tensor
    from ecad_match_bench.roma_shortlist_match import CONFIG_ID

    rows = pq.read_table(shortlist_path).to_pylist()[:limit]
    roma = _load_romav2("cuda")
    timings: Counter[str] = Counter()
    for row in rows:
        start = time.perf_counter()
        _sha256_stream(Path(row["photo_path"]))
        photo = cv2.imread(row["photo_path"], cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        photo_tensor = _tensor(gray, "cuda")
        timings["photo_io_decode"] += time.perf_counter() - start
        start = time.perf_counter()
        render = cv2.imread(row["render_path"], cv2.IMREAD_COLOR)
        render_tensor = _tensor(render, "cuda")
        timings["render_io_decode"] += time.perf_counter() - start
        seed = int(hashlib.sha256(f"{CONFIG_ID}:{row['pair_id']}".encode()).hexdigest()[:8], 16)
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            predictions = roma.match(render_tensor, photo_tensor)
            torch.cuda.synchronize()
            timings["roma_match_gpu"] += time.perf_counter() - start
            start = time.perf_counter()
            matches, confidence, _, _ = roma.sample(predictions, 4096)
            source, target = roma.to_pixel_coordinates(
                matches, render.shape[0], render.shape[1], photo.shape[0], photo.shape[1]
            )
            source_np = source.float().cpu().numpy()
            target_np = target.float().cpu().numpy()
            confidence_np = confidence.float().cpu().numpy()
        timings["roma_sample_to_cpu"] += time.perf_counter() - start
        start = time.perf_counter()
        for quantile in (0.0, 0.5, 0.75):
            estimate_homography(
                source_np,
                target_np,
                confidence_np,
                source_size=(render.shape[1], render.shape[0]),
                target_size=(photo.shape[1], photo.shape[0]),
                reprojection_threshold=4.0,
                spatial_balance=True,
                confidence_quantile=quantile,
            )
        timings["magsac_three_fits_cpu"] += time.perf_counter() - start
    result = {
        "pairs": len(rows),
        "seconds_per_pair": {key: value / max(len(rows), 1) for key, value in sorted(timings.items())},
        "gpu": torch.cuda.get_device_name(0),
        "torch_threads": torch.get_num_threads(),
        "cv2_threads": cv2.getNumThreads(),
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("select")
    one.add_argument("--census-dir", type=Path, required=True)
    one.add_argument("--output", type=Path, required=True)
    two = commands.add_parser("compare")
    two.add_argument("--run-dir", type=Path, required=True)
    two.add_argument("--frozen-inputs", type=Path, required=True)
    two.add_argument("--output-dir", type=Path, required=True)
    three = commands.add_parser("profile")
    three.add_argument("--shortlist", type=Path, required=True)
    three.add_argument("--limit", type=int, default=40)
    three.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "select":
        result = select(census_dir=args.census_dir, output_path=args.output)
    elif args.command == "compare":
        result = compare(run_dir=args.run_dir, frozen_inputs=args.frozen_inputs, output_dir=args.output_dir)
    else:
        result = profile(shortlist_path=args.shortlist, limit=args.limit, output_path=args.output)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
