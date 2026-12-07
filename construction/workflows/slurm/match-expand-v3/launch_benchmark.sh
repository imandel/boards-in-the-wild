#!/bin/bash
# match-expand-v3 benchmark: 200-pair reproduction arm on three Ampere GPU types, each with a
# private LoMa feature cache so every GPU type is tested independently, plus a RoMa profile.
set -euo pipefail
REPO=/opt/ecad-corpus
CODE=$REPO/experiments/stage4a_matcher_benchmark
PY=/data/venvs/match-expand-v3/bin/python
R=/data/ecad-corpus-runs
NS=$R/match-expand-v3-benchmark-v1
REV=$(git -C "$REPO" rev-parse HEAD)
mkdir -p "$NS/logs"
cd "$CODE"
"$PY" -m ecad_match_bench.expand_v3_plan --census-dir "$R/match-expand-v3-census-v1" \
  --pairs "$R/match-expand-v3-staging-v1/relocated_pairs.parquet" --scope requested \
  --requested "$NS/reproduction_requested.parquet" --output-dir "$NS/plan" \
  --output-namespace match-expand-v3-benchmark-v1 --code-revision "$REV" --exclude-tiers ""
declare -A GRES=([a6000]=nvidia_rtx_a6000 [a5000]=nvidia_rtx_a5000 [rtx3090]=nvidia_geforce_rtx_3090)
JOBS=()
for gpu in a6000 a5000 rtx3090; do
  steps=all
  [ "$gpu" = a6000 ] && steps=all,profile
  job=$(sbatch --parsable --partition=gpu,default_partition --job-name="mx3-bench-$gpu" --time=03:00:00 \
    --gres="gpu:${GRES[$gpu]}:1" --output="$NS/logs/$gpu-%j.out" --error="$NS/logs/$gpu-%j.err" \
    --export=ALL,NS=$NS,PLAN=$NS/plan,RUN=repro_$gpu,STEP=$steps,SHARDS=1,CACHE=$NS/feature_cache_$gpu \
    "$REPO/workflows/slurm/match_expand_v3/matcher_gpu.sbatch")
  JOBS+=("$gpu=$job")
done
printf '%s\n' "{\"schema_version\": \"match-expand-v3-benchmark-launch/v1\", \"code_revision\": \"$REV\", \"launched_at\": \"$(date -Is)\", \"jobs\": \"${JOBS[*]}\", \"script_sha256\": \"$(sha256sum "$REPO/workflows/slurm/match_expand_v3/matcher_gpu.sbatch" | cut -d' ' -f1)\"}" > "$NS/launch_$(date +%Y%m%dT%H%M%S).json"
echo "${JOBS[*]}"
