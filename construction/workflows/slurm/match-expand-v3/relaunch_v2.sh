#!/bin/bash
# match-expand-v3 run relaunch v2 (decision 2026-09-28): GPU models
# A6000 + A5000 + RTX 3090 (no Pascal or older), each pair executed exactly once on whatever
# model its shard lands on, per-shard execution receipts (GPU model, driver, CUDA), finer
# shards so a preemption/requeue loses at most one small shard (checkpoint granularity).
# Keeps the original plan and the finished feature shards of launch_20260928T231629.
set -euo pipefail
REPO=/opt/ecad-corpus
R=/data/ecad-corpus-runs
NS=$R/match-expand-v3-run-v1
KF=16
KL=${KL:-128}
KR=${KR:-320}
CONCURRENT=${CONCURRENT:-60}
GPU_PARTITIONS=${GPU_PARTITIONS:-gpu,default_partition,pierson}
GPU_CONSTRAINT=${GPU_CONSTRAINT:-a6000|a5000|3090}
FEATURE_TASKS_KEPT=${FEATURE_TASKS_KEPT:?e.g. 606319_8:606319_9}
FEATURE_REMAINING=${FEATURE_REMAINING:?e.g. 10-15}
REV=$(git -C "$REPO" rev-parse HEAD)
if [ -n "$(git -C "$REPO" status --short)" ]; then echo "worktree not clean" >&2; exit 2; fi
LOCAL_PAIRS=$R/match-expand-v3-staging-v1-local-pairs/relocated_pairs_local.parquet
FROZEN_DIR=$R/match-expand-v3-frozen-relocated-local-v1
SB="$REPO/workflows/slurm/match_expand_v3"
GPU=(--partition="$GPU_PARTITIONS" --gres=gpu:1 --constraint="$GPU_CONSTRAINT" --requeue --cpus-per-task=2)
common="ALL,NS=$NS,PLAN=$NS/plan,RUN=main"
JF=$(sbatch --parsable "${GPU[@]}" --job-name=mx3-feat2 --array="$FEATURE_REMAINING" --time=01:15:00 --mem=24G \
  --output="$NS/logs/feat2-%A_%a.out" --error="$NS/logs/feat2-%A_%a.err" \
  --export="$common,STEP=features,SHARDS=$KF" "$SB/matcher_gpu.sbatch")
DEP="afterok:${FEATURE_TASKS_KEPT//:/:}:$JF"
JL=$(sbatch --parsable "${GPU[@]}" --job-name=mx3-loma2 --array=0-$((KL - 1))%$CONCURRENT --time=01:00:00 --mem=24G \
  --dependency="$DEP" --output="$NS/logs/loma2-%A_%a.out" --error="$NS/logs/loma2-%A_%a.err" \
  --export="$common,STEP=loma,SHARDS=$KL" "$SB/matcher_gpu.sbatch")
JM=$(sbatch --parsable --dependency=afterok:$JL --output="$NS/logs/post-loma2-%j.out" --error="$NS/logs/post-loma2-%j.err" \
  --export="$common,STEP=loma_merge_shortlist,SHARDS=$KL" "$SB/post_cpu.sbatch")
JR=$(sbatch --parsable "${GPU[@]}" --job-name=mx3-roma2 --array=0-$((KR - 1))%$CONCURRENT --time=01:30:00 --mem=36G \
  --dependency=afterok:$JM --output="$NS/logs/roma2-%A_%a.out" --error="$NS/logs/roma2-%A_%a.err" \
  --export="$common,STEP=roma,SHARDS=$KR" "$SB/matcher_gpu.sbatch")
JC=$(sbatch --parsable --dependency=afterok:$JR --output="$NS/logs/post-roma2-%j.out" --error="$NS/logs/post-roma2-%j.err" \
  --export="$common,STEP=concat_roma,SHARDS=$KR" "$SB/post_cpu.sbatch")
FROZEN=$(for i in 00 01 02 03 04; do printf "%s " "$FROZEN_DIR/attempts_$i.parquet"; done)
JS=$(sbatch --parsable --dependency=afterok:$JC --output="$NS/logs/select2-%j.out" --error="$NS/logs/select2-%j.err" \
  --export="ALL,OUT=$NS/selection,PAIRS=$LOCAL_PAIRS,ATTEMPTS=$FROZEN $NS/main/roma_attempts_concat/attempts.parquet,TARGET=$NS/main/loma_shortlist/target_recall.parquet,CENSUS=$R/match-expand-v3-census-v1" \
  "$SB/selection_cpu.sbatch")
cat > "$NS/launch_v2_$(date +%Y%m%dT%H%M%S).json" <<EOF
{
  "schema_version": "match-expand-v3-run-launch/v2",
  "supersedes": "launch_20260928T231629.json (pending jobs cancelled; finished feature shards kept)",
  "code_revision": "$REV",
  "launched_at": "$(date -Is)",
  "decision": "paper-lead 2026-09-28: A6000+A5000+RTX3090, each pair once, receipts per shard, <=250 GPU-h",
  "shards": {"features": $KF, "loma": $KL, "roma": $KR, "concurrency": $CONCURRENT},
  "gpu": {"partitions": "$GPU_PARTITIONS", "constraint": "$GPU_CONSTRAINT"},
  "feature_tasks_kept_from_v1": "$FEATURE_TASKS_KEPT",
  "jobs": {"features_remaining": "$JF", "loma": "$JL", "loma_merge_shortlist": "$JM", "roma": "$JR", "concat_roma": "$JC", "selection": "$JS"},
  "script_sha256": {
    "matcher_gpu.sbatch": "$(sha256sum "$SB/matcher_gpu.sbatch" | cut -d' ' -f1)",
    "post_cpu.sbatch": "$(sha256sum "$SB/post_cpu.sbatch" | cut -d' ' -f1)",
    "selection_cpu.sbatch": "$(sha256sum "$SB/selection_cpu.sbatch" | cut -d' ' -f1)",
    "node_local.sh": "$(sha256sum "$SB/node_local.sh" | cut -d' ' -f1)",
    "relaunch_v2.sh": "$(sha256sum "$SB/relaunch_v2.sh" | cut -d' ' -f1)",
    "launch_full.sh": "$(sha256sum "$SB/launch_full.sh" | cut -d' ' -f1)"
  }
}
EOF
echo "features=$JF loma=$JL merge=$JM roma=$JR concat=$JC select=$JS"
