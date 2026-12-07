#!/bin/bash
# match-expand-v3 GPU adapter: runs the frozen production matcher modules unchanged.
#
# Required env:
#   NS      output namespace root (e.g. /data/ecad-corpus-runs/match-expand-v3-dryrun-v1)
#   PLAN    execution-plan dir (contains execution_pairs.parquet)
#   RUN     sub-namespace for this plan's attempts (e.g. main, repro)
#   STEP    comma list of: features | loma | roma | all | profile  (all = sequential single shard)
#   CACHE   optional LoMa feature cache root (a private cache makes a GPU-type test independent)
#   SHARDS  shard count (array task id = shard index; 1 for STEP=all)
# The worktree/revision is recorded by the caller's launch receipt.
#SBATCH --job-name=mx3-matcher
#SBATCH --partition=default_partition
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --exclude=cpu-node-01,cpu-node-04

set -euo pipefail
: "${NS:?}" "${PLAN:?}" "${RUN:?}" "${STEP:?}" "${SHARDS:?}"
CODE=${CODE:-/opt/ecad-corpus/experiments/stage4a_matcher_benchmark}
PY=${PY:-/data/venvs/match-expand-v3/bin/python}
MODELS=/data/models/match-expand-v3/torch
CACHE=${CACHE:-/data/ecad-corpus-runs/match-expand-v3-features/loma_r_910585_k4096_max1400_v1}
INDEX=${SLURM_ARRAY_TASK_ID:-0}
NEED_STAGING=${NEED_STAGING:-}
source /opt/ecad-corpus/workflows/slurm/match_expand_v3/node_local.sh
printf -v SHARD "shard_%04d" "$INDEX"
STAGE_DIR="/scratch/user/mx3-${SLURM_JOB_ID:-local}-${INDEX}"
[ -d /scratch ] || STAGE_DIR="/tmp/user/mx3-${SLURM_JOB_ID:-local}-${INDEX}"
mkdir -p "$STAGE_DIR" "$NS/$RUN" "$CACHE"
trap 'rm -rf "$STAGE_DIR"' EXIT
export TMPDIR="$STAGE_DIR" TMP="$STAGE_DIR" TEMP="$STAGE_DIR"
export TORCH_HOME="$MODELS" XDG_CACHE_HOME="$STAGE_DIR/xdg"
PAIRS="$PLAN/execution_pairs.parquet"
cd "$CODE"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} task=$INDEX step=$STEP start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

STAGING_NFS=/data/ecad-corpus-runs/match-expand-v3-staging-v1
localize() {  # shard-local copy of exactly this shard's photos/renders (bounded NFS reads)
  "$PY" -m ecad_match_bench.expand_v3_waves localize --pairs "$PAIRS" --staging-dir "$STAGING_NFS" \
    --local-root /scratch/user/mx3-staging-v1 --mode "$1" --shard-index "$2" --shard-count "$3" --workers 12
}
features() {
  [ -n "${NEED_STAGING:-}" ] || localize features "$2" "$3"
  "$PY" -m ecad_match_bench.loma_feature_cache --pairs "$PAIRS" --cache-root "$CACHE" \
    --output-dir "$NS/$RUN/loma_features/$1" --device cuda --keypoints 4096 \
    --shard-index "$2" --shard-count "$3"
}
loma() {
  local args=()
  for record in "$NS/$RUN"/loma_features/shard_*/records.parquet; do args+=(--feature-records "$record"); done
  "$PY" -m ecad_match_bench.loma_cached_match --pairs "$PAIRS" "${args[@]}" \
    --output-dir "$NS/$RUN/loma_attempts/$1" --device cuda --shard-index "$2" --shard-count "$3"
}
roma() {
  [ -n "${NEED_STAGING:-}" ] || localize pairs "$2" "$3"
  "$PY" -m ecad_match_bench.roma_shortlist_match --shortlist "$NS/$RUN/loma_shortlist/shortlist.parquet" \
    --romav2-weights "$MODELS/hub/checkpoints/romav2.0.1.pt" \
    --output-dir "$NS/$RUN/roma_attempts/$1" --device cuda --shard-index "$2" --shard-count "$3"
}

# Execution receipt per (step, shard), written only by the execution that produced the
# shard output (a requeued no-op never overwrites it): GPU model, driver, CUDA, host, job.
receipt() {  # receipt <step> <output_dir> <existed_before:0|1>
  local step=$1 out=$2 existed=$3 dir="$NS/$RUN/execution_receipts/$1"
  [ "$existed" = 1 ] && return 0
  [ -f "$out/success.json" ] || return 0
  mkdir -p "$dir"
  local gpu driver cuda
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}" 2>/dev/null | head -1 || true)
  [ -n "$gpu" ] || gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
  printf '{"step": "%s", "shard": "%s", "shard_count": %s, "gpu_model": "%s", "driver_version": "%s", "cuda_driver_version": "%s", "host": "%s", "slurm_job_id": "%s", "array_job_id": "%s", "array_task_id": "%s", "partition": "%s", "success_sha256": "%s", "recorded_at": "%s"}\n' \
    "$step" "$(basename "$out")" "$SHARDS" "$gpu" "$driver" "$cuda" "$(hostname)" "${SLURM_JOB_ID:-}" "${SLURM_ARRAY_JOB_ID:-}" "${SLURM_ARRAY_TASK_ID:-}" "${SLURM_JOB_PARTITION:-}" \
    "$(sha256sum "$out/success.json" | cut -d' ' -f1)" "$(date -Is)" > "$dir/$(basename "$out").json.tmp.$$"
  mv "$dir/$(basename "$out").json.tmp.$$" "$dir/$(basename "$out").json"
}
existed() { [ -f "$1/success.json" ] && echo 1 || echo 0; }

for ONE_STEP in ${STEP//,/ }; do
case "$ONE_STEP" in
  features) E=$(existed "$NS/$RUN/loma_features/$SHARD"); features "$SHARD" "$INDEX" "$SHARDS"; receipt features "$NS/$RUN/loma_features/$SHARD" "$E" ;;
  loma) E=$(existed "$NS/$RUN/loma_attempts/$SHARD"); loma "$SHARD" "$INDEX" "$SHARDS"; receipt loma "$NS/$RUN/loma_attempts/$SHARD" "$E" ;;
  roma) E=$(existed "$NS/$RUN/roma_attempts/$SHARD"); roma "$SHARD" "$INDEX" "$SHARDS"; receipt roma "$NS/$RUN/roma_attempts/$SHARD" "$E" ;;
  all)
    [ "$SHARDS" = 1 ] || { echo "STEP=all requires SHARDS=1" >&2; exit 2; }
    features shard_0000 0 1
    loma shard_0000 0 1
    "$PY" -m ecad_match_bench.merge_loma_cached_shards --shard "$NS/$RUN/loma_attempts/shard_0000" \
      --output-dir "$NS/$RUN/loma_attempts_merged"
    "$PY" -m ecad_match_bench.expand_v3_waves shortlist --pairs "$PAIRS" \
      --attempts "$NS/$RUN/loma_attempts_merged/attempts.parquet" --output-dir "$NS/$RUN/loma_shortlist"
    roma shard_0000 0 1
    "$PY" -m ecad_match_bench.merge_roma_shortlist_shards --shard "$NS/$RUN/roma_attempts/shard_0000" \
      --output-dir "$NS/$RUN/roma_attempts_merged"
    ;;
  profile)
    "$PY" -m ecad_match_bench.expand_v3_benchmark profile --shortlist "$NS/$RUN/loma_shortlist/shortlist.parquet" \
      --limit "${PROFILE_LIMIT:-40}" --output "$NS/$RUN/profile_${SLURM_JOB_ID:-local}.json"
    ;;
  *) echo "unknown STEP=$ONE_STEP" >&2; exit 2 ;;
esac
done
echo "done step=$STEP end=$(date -Is)"
