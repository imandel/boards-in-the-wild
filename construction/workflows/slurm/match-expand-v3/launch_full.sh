#!/bin/bash
# match-expand-v3 exhaustive registration run (scope decision 2026-09-28, L1+L2):
# every executable plan pair not attempted by the frozen run, every route, nothing sealed.
# Job graph: features[KF] -> loma[KL] -> merge+shortlist -> roma[KR] -> concat -> selection.
set -euo pipefail
REPO=/opt/ecad-corpus
CODE=$REPO/experiments/stage4a_matcher_benchmark
PY=/data/venvs/match-expand-v3/bin/python
R=/data/ecad-corpus-runs
NS=$R/match-expand-v3-run-v1
KF=${KF:-16}
KL=${KL:-32}
KR=${KR:-80}
CONCURRENT=${CONCURRENT:-40}
GPU_PARTITIONS=${GPU_PARTITIONS:-gpu,default_partition,pierson}
# A6000 only: the 200-pair reproduction arm reproduced every A6000-produced frozen RoMa
# homography bit-exactly (186/186) while A5000/3090 did not (benchmark-v1 compare_*).
GPU_CONSTRAINT=${GPU_CONSTRAINT:-a6000}
REV=$(git -C "$REPO" rev-parse HEAD)
LOCAL_PAIRS=$R/match-expand-v3-staging-v1-local-pairs/relocated_pairs_local.parquet
FROZEN_DIR=$R/match-expand-v3-frozen-relocated-local-v1
if [ -n "$(git -C "$REPO" status --short)" ]; then echo "worktree not clean" >&2; exit 2; fi
mkdir -p "$NS/logs"
cd "$CODE"
"$PY" -m ecad_match_bench.expand_v3_plan --census-dir "$R/match-expand-v3-census-v1" \
  --pairs "$LOCAL_PAIRS" --scope S2 \
  --output-dir "$NS/plan" --output-namespace match-expand-v3-run-v1 --code-revision "$REV" --exclude-tiers ""
GPU=(--partition="$GPU_PARTITIONS" --gres=gpu:1 --constraint="$GPU_CONSTRAINT" --requeue)
SB="$REPO/workflows/slurm/match_expand_v3"
common="ALL,NS=$NS,PLAN=$NS/plan,RUN=main"
JF=$(sbatch --parsable "${GPU[@]}" --job-name=mx3-feat --array=0-$((KF - 1))%$KF --time=04:00:00 --mem=32G \
  --output="$NS/logs/feat-%A_%a.out" --error="$NS/logs/feat-%A_%a.err" \
  --export="$common,STEP=features,SHARDS=$KF" "$SB/matcher_gpu.sbatch")
JL=$(sbatch --parsable "${GPU[@]}" --job-name=mx3-loma --array=0-$((KL - 1))%$CONCURRENT --time=04:00:00 --mem=32G \
  --dependency=afterok:$JF --output="$NS/logs/loma-%A_%a.out" --error="$NS/logs/loma-%A_%a.err" \
  --export="$common,STEP=loma,SHARDS=$KL" "$SB/matcher_gpu.sbatch")
JM=$(sbatch --parsable --dependency=afterok:$JL --output="$NS/logs/post-loma-%j.out" --error="$NS/logs/post-loma-%j.err" \
  --export="$common,STEP=loma_merge_shortlist,SHARDS=$KL" "$SB/post_cpu.sbatch")
JR=$(sbatch --parsable "${GPU[@]}" --job-name=mx3-roma --array=0-$((KR - 1))%$CONCURRENT --time=08:00:00 --mem=48G \
  --dependency=afterok:$JM --output="$NS/logs/roma-%A_%a.out" --error="$NS/logs/roma-%A_%a.err" \
  --export="$common,STEP=roma,SHARDS=$KR" "$SB/matcher_gpu.sbatch")
JC=$(sbatch --parsable --dependency=afterok:$JR --output="$NS/logs/post-roma-%j.out" --error="$NS/logs/post-roma-%j.err" \
  --export="$common,STEP=concat_roma,SHARDS=$KR" "$SB/post_cpu.sbatch")
FROZEN=$(for i in 00 01 02 03 04; do printf "%s " "$FROZEN_DIR/attempts_$i.parquet"; done)
JS=$(sbatch --parsable --dependency=afterok:$JC --output="$NS/logs/select-%j.out" --error="$NS/logs/select-%j.err" \
  --export="ALL,OUT=$NS/selection,PAIRS=$LOCAL_PAIRS,ATTEMPTS=$FROZEN $NS/main/roma_attempts_concat/attempts.parquet,TARGET=$NS/main/loma_shortlist/target_recall.parquet,CENSUS=$R/match-expand-v3-census-v1" \
  "$SB/selection_cpu.sbatch")
cat > "$NS/launch_$(date +%Y%m%dT%H%M%S).json" <<EOF
{
  "schema_version": "match-expand-v3-run-launch/v1",
  "code_revision": "$REV",
  "launched_at": "$(date -Is)",
  "scope": "S2 all executable unattempted pairs, all routes, no protected exclusion (owner decision 2026-09-28)",
  "shards": {"features": $KF, "loma": $KL, "roma": $KR, "concurrency": $CONCURRENT},
  "gpu": {"partitions": "$GPU_PARTITIONS", "constraint": "$GPU_CONSTRAINT"},
  "jobs": {"features": "$JF", "loma": "$JL", "loma_merge_shortlist": "$JM", "roma": "$JR", "concat_roma": "$JC", "selection": "$JS"},
  "script_sha256": {
    "matcher_gpu.sbatch": "$(sha256sum "$SB/matcher_gpu.sbatch" | cut -d' ' -f1)",
    "post_cpu.sbatch": "$(sha256sum "$SB/post_cpu.sbatch" | cut -d' ' -f1)",
    "selection_cpu.sbatch": "$(sha256sum "$SB/selection_cpu.sbatch" | cut -d' ' -f1)",
    "launch_full.sh": "$(sha256sum "$0" | cut -d' ' -f1)"
  }
}
EOF
echo "features=$JF loma=$JL merge=$JM roma=$JR concat=$JC select=$JS"
