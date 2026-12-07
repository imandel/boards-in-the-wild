#!/bin/bash
# match-expand-v3 L2 steps after the full cumulative selection (run on cpu-node-a, where the
# staged inputs are unpacked): region media -> (side, visual group) representatives ->
# Gemini region checks (F reps prompt v1, B reps prompt v2, non-PRIMARY B reps also strict v1).
set -euo pipefail
R=/data/ecad-corpus-runs
NS=$R/match-expand-v3-run-v1
L2=$NS/l2
CODE=/opt/ecad-corpus/experiments/stage4a_matcher_benchmark
PY=/scratch/user/mx3-venv-v1/match-expand-v3/bin/python
cd "$CODE"
until [ -f "$NS/selection/l2_regions/success.json" ]; do sleep 120; done
mkdir -p "$L2"
echo "media start $(date -Is)"
"$PY" -m ecad_match_bench.expand_v3_region_media --registrations "$NS/selection/l2_regions/registrations.parquet" \
  --output-dir "$L2/region_media" --media-root /scratch/user/mx3-region-media-v1 --workers 8
"$PY" -m ecad_match_bench.expand_v3_accept representatives --registrations "$NS/selection/l2_regions/registrations.parquet" \
  --media "$L2/region_media/region_media.parquet" --output "$L2/representatives.parquet"
"$PY" - <<PYEOF
import pyarrow.parquet as pq, pyarrow as pa
rows = pq.read_table("$L2/representatives.parquet").to_pylist()
for name, keep in (("reps_F", lambda r: r["side"] == "F"), ("reps_B", lambda r: r["side"] == "B"), ("reps_B_nonprimary", lambda r: r["needs_strict_arm"])):
    pq.write_table(pa.Table.from_pylist([r for r in rows if keep(r)]), f"$L2/{name}.parquet")
    print(name, sum(1 for r in rows if keep(r)))
PYEOF
echo "checks start $(date -Is)"
export PYTHONPATH=$CODE/src UV_CACHE_DIR=/scratch/user/uv-cache
cd /tmp/user/mx
run_check() {  # name regions prompt cap
  uv run -q --no-project --with google-genai --with pyarrow python -m ecad_match_bench.expand_v3_region_check \
    --media "$L2/region_media/region_media.parquet" --output-dir "$L2/check_$1" --model gemini-3.1-flash-lite \
    --workers 16 --cost-cap-usd "$4" --regions "$L2/$2.parquet" --prompt "$3"
}
run_check F_v1 reps_F v1 22 &
run_check B_v2 reps_B v2 12 &
wait
run_check Bnp_v1 reps_B_nonprimary v1 8
echo "ALL DONE $(date -Is)"
