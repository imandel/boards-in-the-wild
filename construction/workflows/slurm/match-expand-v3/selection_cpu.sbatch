#!/bin/bash
# match-expand-v3 CPU adapter: production cascade (single 0.02 threshold) -> production joint
# F/B selection (opposite-side suppression) -> L2 registrations/regions.
# Required env:
#   OUT       output namespace root
#   PAIRS     pairs table covering every attempt (relocated frozen pairs)
#   ATTEMPTS  space-separated RoMa attempts parquet files (frozen relocated + new)
#   TARGET    a target_recall.parquet (production requires one; weak targets are empty)
#   CENSUS    census dir
# Pierson/cpu-node-a: high memory and a CPU with the NumPy X86_V2 baseline (production precedent,
# pipeline_launch_v16/v25).
#SBATCH --job-name=mx3-select
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --requeue

set -euo pipefail
: "${OUT:?}" "${PAIRS:?}" "${ATTEMPTS:?}" "${TARGET:?}" "${CENSUS:?}"
CODE=${CODE:-/opt/ecad-corpus/experiments/stage4a_matcher_benchmark}
PY=${PY:-/data/venvs/match-expand-v3/bin/python}
export TMPDIR=/tmp/user/mx3-select-${SLURM_JOB_ID:-local}
mkdir -p "$TMPDIR" "$OUT"
trap 'rm -rf "$TMPDIR"' EXIT
NEED_STAGING=1
source /opt/ecad-corpus/workflows/slurm/match_expand_v3/node_local.sh
cd "$CODE"
echo "host=$(hostname) start=$(date -Is)"
ARGS=()
for path in $ATTEMPTS; do ARGS+=(--attempts "$path"); done
"$PY" -m ecad_match_bench.analyze_set_level_cascade "${ARGS[@]}" --target-recall "$TARGET" \
  --original-pairs "$PAIRS" --consensus-threshold 0.02 --output-dir "$OUT/cascade_t002"
echo "cascade done $(date -Is)"
"$PY" -m ecad_match_bench.joint_side_selection --pairs "$PAIRS" \
  --rankings "$OUT/cascade_t002/rankings.parquet" --output-dir "$OUT/joint_t002"
echo "joint done $(date -Is)"
"$PY" -m ecad_match_bench.expand_v3_l2 regions --rankings "$OUT/joint_t002/rankings.parquet" \
  --census-dir "$CENSUS" --output-dir "$OUT/l2_regions" --workers 16
echo "regions done $(date -Is)"
