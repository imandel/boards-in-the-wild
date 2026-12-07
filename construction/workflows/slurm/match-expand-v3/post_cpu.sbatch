#!/bin/bash
# match-expand-v3 small CPU steps between GPU waves.
# Required env: NS, PLAN, RUN, STEP (loma_merge_shortlist | concat_roma), SHARDS
#SBATCH --job-name=mx3-post
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --requeue

set -euo pipefail
: "${NS:?}" "${PLAN:?}" "${RUN:?}" "${STEP:?}" "${SHARDS:?}"
CODE=${CODE:-/opt/ecad-corpus/experiments/stage4a_matcher_benchmark}
PY=${PY:-/data/venvs/match-expand-v3/bin/python}
export TMPDIR=/tmp/user/mx3-post-${SLURM_JOB_ID:-local}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
NEED_STAGING=1
source /opt/ecad-corpus/workflows/slurm/match_expand_v3/node_local.sh
cd "$CODE"
echo "host=$(hostname) step=$STEP start=$(date -Is)"
ARGS=()
case "$STEP" in
  loma_merge_shortlist)
    for i in $(seq 0 $((SHARDS - 1))); do printf -v S "shard_%04d" "$i"; ARGS+=(--shard "$NS/$RUN/loma_attempts/$S"); done
    "$PY" -m ecad_match_bench.merge_loma_cached_shards "${ARGS[@]}" --output-dir "$NS/$RUN/loma_attempts_merged"
    "$PY" -m ecad_match_bench.expand_v3_waves shortlist --pairs "$PLAN/execution_pairs.parquet" \
      --attempts "$NS/$RUN/loma_attempts_merged/attempts.parquet" --output-dir "$NS/$RUN/loma_shortlist"
    ;;
  concat_roma)
    for i in $(seq 0 $((SHARDS - 1))); do printf -v S "shard_%04d" "$i"; ARGS+=(--shard "$NS/$RUN/roma_attempts/$S"); done
    "$PY" -m ecad_match_bench.expand_v3_waves concat-roma "${ARGS[@]}" --output-dir "$NS/$RUN/roma_attempts_concat"
    ;;
  *) echo "unknown STEP=$STEP" >&2; exit 2 ;;
esac
echo "done step=$STEP end=$(date -Is)"
