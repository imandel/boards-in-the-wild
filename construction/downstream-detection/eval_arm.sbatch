#!/usr/bin/env bash
#SBATCH --job-name=pdd-eval
#SBATCH --partition=default_partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a5000:1
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/data/ecad-corpus-runs/paper-downstream-logs-v1/%x-%j.out
#SBATCH --error=/data/ecad-corpus-runs/paper-downstream-logs-v1/%x-%j.err
# Usage: sbatch --export=ALL,RUN=A-s0 eval_arm.sbatch
# Run the val12 smoke check first; evaluate test sets only if smoke passes. Test predictions are
# written once and are not scored here (scoring is one `score.py final` over all arms).
set -euo pipefail
umask 007
: "${RUN:?}"
readonly CODE=/opt/ecad-corpus
readonly RUNS=/data/ecad-corpus-runs
readonly TRAIN="$RUNS/paper-downstream-arms-v1/$RUN"
readonly OUT="$RUNS/paper-downstream-eval-v1/$RUN"
readonly SETS="$RUNS/paper-downstream-evalsets-v1"
LOCAL="/scratch/user/pdd-eval-${SLURM_JOB_ID}"
mkdir -p "$LOCAL" 2>/dev/null || LOCAL="/tmp/user/pdd-eval-${SLURM_JOB_ID}"
mkdir -p "$LOCAL"/{tmp,cache}
trap 'rm -rf "$LOCAL"' EXIT
export TMPDIR="$LOCAL/tmp" XDG_CACHE_HOME="$LOCAL/cache" HF_HOME="$LOCAL/cache/hf" TORCH_HOME="$LOCAL/cache/torch"
export LIGHTLY_TRAIN_CACHE_DIR="$LOCAL/cache/lightly-train" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UV_CACHE_DIR="$LOCAL/cache/uv" UV_PROJECT_ENVIRONMENT="$LOCAL/venv" UV_LINK_MODE=copy
export XDG_DATA_HOME="$LOCAL/share" UV_PYTHON_INSTALL_DIR="$LOCAL/python" UV_PYTHON=3.13 UV_PYTHON_PREFERENCE=only-managed
echo "host=$(hostname) job=$SLURM_JOB_ID run=$RUN commit=$(git -C "$CODE" rev-parse HEAD) start=$(date -Is)"
test -f "$TRAIN/success.json"
CKPT="$TRAIN/checkpoints/last.ckpt"
CKPT_SHA=$(/usr/bin/python3 -c "import json,sys; print(json.load(open('$TRAIN/success.json'))['last_ckpt_sha256'])")
(cd "$CODE/experiments/component_detection" && uv sync --frozen --group gpu --no-install-project -q)
PY="$LOCAL/venv/bin/python"
mkdir -p "$OUT"
if [ ! -f "$OUT/val12_smoke/success.json" ]; then
  "$PY" "$CODE/experiments/paper_downstream/predict.py" --checkpoint "$CKPT" --checkpoint-sha256 "$CKPT_SHA" \
    --eval-set "$SETS/val12_smoke.photos.json" --out "$OUT"
fi
"$PY" "$CODE/experiments/paper_downstream/score.py" smoke --arms "$RUN" --output "$OUT/smoke.json"
"$PY" -c "import json,sys; d=json.load(open('$OUT/smoke.json')); sys.exit(0 if d['$RUN']['smoke_pass'] else 3)"
todo=()
for s in primary_T anchors_devtest fpic_test; do
  [ -f "$OUT/$s/success.json" ] || todo+=(--eval-set "$SETS/$s.photos.json")
done
if [ ${#todo[@]} -gt 0 ]; then
  "$PY" "$CODE/experiments/paper_downstream/predict.py" --checkpoint "$CKPT" --checkpoint-sha256 "$CKPT_SHA" \
    "${todo[@]}" --out "$OUT"
fi
echo "done $(date -Is)"
