"""Freeze the 200-pair cross-GPU-model agreement table (A6000 / A5000 / RTX 3090 vs frozen)."""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

bench, frozen_inputs = Path(sys.argv[1]), Path(sys.argv[2])
pipe = frozen_inputs / "unified_match_pipeline_v1"
wave = {}
for batch in range(1, 6):
    for row in pq.read_table(pipe / f"loma_attempts_batch{batch}_v1_merged/attempts.parquet", columns=["pair_id"]).to_pylist():
        wave[row["pair_id"]] = batch
shard_gpu = {
    (batch, shard): json.loads((pipe / f"roma_attempts_batch{batch}_v1/shard_{shard:04d}/summary.json").read_text())["gpu"]
    for batch in range(1, 6)
    for shard in range(8)
}
table = {}
for gpu in ("a6000", "a5000", "rtx3090"):
    rows = pq.read_table(bench / f"compare_{gpu}/reproduction_pairs.parquet").to_pylist()
    summary = json.loads((bench / f"compare_{gpu}/summary.json").read_text())
    by_frozen_gpu = {}
    for row in rows:
        frozen_gpu = shard_gpu[(wave[row["pair_id"]], int(hashlib.sha256(row["pair_id"].encode()).hexdigest()[:8], 16) % 8)]
        entry = by_frozen_gpu.setdefault(frozen_gpu, {"pairs": 0, "roma_q75_homography_byte_identical": 0, "acc3_agree": 0, "acc2_agree": 0})
        entry["pairs"] += 1
        entry["roma_q75_homography_byte_identical"] += bool(row["roma_q75_homography_identical"])
        entry["acc3_agree"] += row["acc3_new"] == row["acc3_frozen"]
        entry["acc2_agree"] += row["acc2_new"] == row["acc2_frozen"]
    table[summary["gpu"]] = {
        "pairs": summary["pairs"],
        "acc3_agree_with_frozen": summary["acc3_agree"],
        "acc2_agree_with_frozen": summary["acc2_agree"],
        "acc3_frozen_true": summary["acc3_frozen_true"],
        "acc3_new_true": summary["acc3_new_true"],
        "acc2_frozen_true": summary["acc2_frozen_true"],
        "acc2_new_true": summary["acc2_new_true"],
        "roma_q75_homography_byte_identical": summary["roma_q75_homography_identical"],
        "loma_homography_byte_identical": summary["loma_homography_identical"],
        "delta_abs_diff_quantiles": summary["delta_abs_diff_quantiles"],
        "decision_flips": summary["decision_flips"],
        "by_frozen_producing_gpu": by_frozen_gpu,
        "compare_success_sha256": hashlib.sha256((bench / f"compare_{gpu}/success.json").read_bytes()).hexdigest(),
    }
receipt = {
    "schema_version": "match-expand-v3-cross-model-agreement/v1",
    "cohort": "200 already-attempted production pairs, 100 frozen 3%-accepted + 100 not (seeded), re-run with the frozen code, weights and inputs",
    "decisions": "acc3 = delta<=0.03 & q75 geometry gate (production early stop); acc2 = delta<=0.02 & gate (paper policy)",
    "table": table,
}
out = bench / "cross_model_agreement.json"
out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
lines = ["| GPU | 3% agree | 2% agree | RoMa H byte-identical | on frozen-A6000 pairs | on frozen-A5000 pairs |", "|---|---:|---:|---:|---:|---:|"]
for gpu, row in table.items():
    a6 = row["by_frozen_producing_gpu"].get("NVIDIA RTX A6000", {})
    a5 = row["by_frozen_producing_gpu"].get("NVIDIA RTX A5000", {})
    lines.append(f"| {gpu} | {row['acc3_agree_with_frozen']}/200 | {row['acc2_agree_with_frozen']}/200 | {row['roma_q75_homography_byte_identical']}/200 | {a6.get('roma_q75_homography_byte_identical')}/{a6.get('pairs')} | {a5.get('roma_q75_homography_byte_identical')}/{a5.get('pairs')} |")
(bench / "cross_model_agreement.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
