#!/usr/bin/env bash
#SBATCH --job-name=pdd-train
#SBATCH --partition=default_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a5000:1
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=/data/ecad-corpus-runs/paper-downstream-logs-v1/%x-%j.out
#SBATCH --error=/data/ecad-corpus-runs/paper-downstream-logs-v1/%x-%j.err
# Usage: sbatch --export=ALL,ARM=A,SEED=0,ARM_SUCCESS=<sha>,TILE_SETS="fpic-v1 corpus-b-v1" train_arm.sbatch
set -euo pipefail
umask 007
: "${ARM:?}" "${SEED:?}" "${ARM_SUCCESS:?}" "${TILE_SETS:?}"
readonly CODE=/opt/ecad-corpus
readonly RUNS=/data/ecad-corpus-runs
readonly OUT="$RUNS/paper-downstream-arms-v1/${ARM}-s${SEED}"
# Alternate submissions of one run across GPU types: the first job to start claims the run;
# a later one exits unless the claimant is gone (then it resumes the claimant's checkpoint).
CLAIM="$OUT.claim"
if ! mkdir "$CLAIM" 2>/dev/null; then
  owner=$(cat "$CLAIM/job" 2>/dev/null || true)
  if [ -n "$owner" ] && [ "$owner" != "$SLURM_JOB_ID" ] && squeue -h -j "$owner" -t R,CG,S 2>/dev/null | grep -q .; then
    echo "run claimed by running job $owner; exiting"; exit 0
  fi
fi
echo "$SLURM_JOB_ID" > "$CLAIM/job"
LOCAL="/scratch/user/pdd-${SLURM_JOB_ID}"
mkdir -p "$LOCAL" 2>/dev/null || LOCAL="/tmp/user/pdd-${SLURM_JOB_ID}"
mkdir -p "$LOCAL"/{tmp,cache,tiles}
trap 'rm -rf "$LOCAL"' EXIT
export TMPDIR="$LOCAL/tmp" XDG_CACHE_HOME="$LOCAL/cache" HF_HOME="$LOCAL/cache/hf" TORCH_HOME="$LOCAL/cache/torch"
export LIGHTLY_TRAIN_CACHE_DIR="$LOCAL/cache/lightly-train" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UV_CACHE_DIR="$LOCAL/cache/uv" UV_PROJECT_ENVIRONMENT="$LOCAL/venv" UV_LINK_MODE=copy
# keep the interpreter node-local: the default managed Python lives on degraded /data
export XDG_DATA_HOME="$LOCAL/share" UV_PYTHON_INSTALL_DIR="$LOCAL/python" UV_PYTHON=3.13 UV_PYTHON_PREFERENCE=only-managed
echo "host=$(hostname) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} commit=$(git -C "$CODE" rev-parse HEAD) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
(cd "$CODE/experiments/component_detection" && uv sync --frozen --group gpu --no-install-project -q)
PY="$LOCAL/venv/bin/python"
roots=()
for set in $TILE_SETS; do
  src="$RUNS/paper-downstream-tiles-$set"
  mkdir -p "$LOCAL/tiles/$set"
  tar -C "$LOCAL/tiles/$set" -xf "$src/tiles.tar"
  roots+=("$LOCAL/tiles/$set")
done
echo "tiles extracted $(date -Is)"
"$PY" "$CODE/experiments/paper_downstream/make_arm.py" build \
  --arm-dir "$RUNS/paper-downstream-arms-v1/$ARM" --arm-success "$ARM_SUCCESS" \
  --tile-roots "${roots[@]}" --output "$LOCAL/view"
echo "view built $(date -Is)"
"$PY" "$CODE/experiments/paper_downstream/train_arm.py" \
  --data "$LOCAL/view" --arm-success-sha256 "$ARM_SUCCESS" --arm-name "$ARM" \
  --seed "$SEED" --out "$OUT" --num-workers 6
find "$LIGHTLY_TRAIN_CACHE_DIR" -type f \( -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.safetensors' \) \
  -exec sha256sum {} \; | sed "s#$LOCAL#\$LOCAL#" > "$OUT/base_weights_sha256.txt" || true
echo "done $(date -Is)"
