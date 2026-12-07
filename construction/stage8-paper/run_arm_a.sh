#!/bin/bash
# Arm A: the production Stage 8 configuration as merged on main (plan v2, shard v4, merge v4,
# one-mil frame tolerance, marker fallback for render_frame_edge_extrema_mismatch), over a
# frozen protection selection. Reads /data CAD, renders and photos by exact path only.
#
# Usage (detached): run_arm_a.sh <name> <selection dir> <shards> [local|slurm]
#   Writes /data/ecad-corpus-runs/stage8-paper-<name>-{inputs,plan,marker,shards,merge}.
set -euo pipefail
NAME=$1; SEL=$2; SH=$3; MODE=${4:-local}
W=${CODE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
# Shards run the marker fallback: its AppImage copy goes to TMPDIR and must be executable
# (node-local /scratch is mounted noexec), its extraction (~1.3 GB) goes to /tmp. 16 CPUs and
# 64 GB per shard cap co-scheduling at ~2-4 shards per node so a 15 GB /tmp cannot fill.
: "${SHARD_TMP:=/tmp/\$USER}"
S8=$W/experiments/stage8_component_corpus
R=/data/ecad-corpus-runs
M=$R/stage7-accepted-mappings-v2-copy
ACC_SHA=10100de50fa5b280267146a87c71ac6a8cf98066406ebe7addeb1dc92847d377
APPIMAGE=$R/stage8-paper-tools/kicad-10.0.3-x86_64.AppImage
B=$R/stage8-paper-$NAME
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp/$USER
mkdir -p /tmp/$USER
sha() { sha256sum "$1" | cut -d' ' -f1; }
echo "== revision $(git -C "$W" rev-parse HEAD) dirty=$(git -C "$W" status --short | wc -l) $(date)"
echo "== inputs $(date)"
[ -f $B-inputs/success.json ] || "$S8/.venv/bin/ecad-stage8-materialize-inputs" \
  --accepted-policy paper-accepted-mappings/v2 \
  --accepted-mappings $M/accepted_mappings.parquet --accepted-mappings-sha256 $ACC_SHA \
  --accepted-receipt $M/stage7_success.json --accepted-receipt-sha256 $(sha $M/stage7_success.json) \
  --seed-success $SEL/success.json --seed-success-sha256 $(sha $SEL/success.json) \
  --selection-table $SEL/selection.parquet --selection-table-sha256 $(sha $SEL/selection.parquet) \
  --project-root /data/ecad-corpus --legacy-root legacy_hw=/data/legacy-scrape \
  --legacy-root legacy_oshwa=/data/bombolini/benchmarks/datasets/oshwa/data \
  --output-dir $B-inputs --group project-group > /dev/null
cat $B-inputs/summary.json
echo "== plan $(date)"
[ -f $B-plan/success.json ] || "$W/.venv/bin/ecad" stage8 plan --accepted-policy paper-accepted-mappings/v2 \
  --accepted-mappings $M/accepted_mappings.parquet --accepted-mappings-sha256 $ACC_SHA \
  --accepted-receipt $M/stage7_success.json --accepted-receipt-sha256 $(sha $M/stage7_success.json) \
  --explicit-inputs $B-inputs/explicit_inputs.parquet --explicit-inputs-sha256 $(sha $B-inputs/explicit_inputs.parquet) \
  --shards $SH --output-directory $B-plan > /dev/null
cat $B-plan/success.json
echo "== marker manifest $(date)"
[ -f $B-marker/manifest.json ] || "$S8/.venv/bin/ecad-stage8-marker-manifest" --plan-directory $B-plan \
  --accepted-mappings $M/accepted_mappings.parquet --accepted-mappings-sha256 $ACC_SHA \
  --project-root /data/ecad-corpus --kicad-appimage $APPIMAGE --output $B-marker/manifest.json
MSHA=$(sha $B-marker/manifest.json)
echo "== shards ($MODE) $(date)"
mkdir -p $B-shards $B-logs
SHARD_CMD="cd $W && export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$SHARD_TMP && mkdir -p $SHARD_TMP && \
[ -f $B-shards/shard-\$ID/success.json ] || /usr/bin/time -v .venv/bin/ecad stage8 run-shard --plan-directory $B-plan \
--shard-id \$ID --project-root /data/ecad-corpus --output-directory $B-shards/shard-\$ID \
--marker-transform-fallback-manifest $B-marker/manifest.json --marker-transform-fallback-manifest-sha256 $MSHA \
--marker-transform-kicad-appimage $APPIMAGE"
if [ "$MODE" = local ]; then
  for i in $(seq 0 $((SH-1))); do (ID=$i; eval "$SHARD_CMD") > $B-logs/shard-$i.log 2>&1 || echo "shard $i failed"; done
else
  /usr/local/slurm/current/bin/sbatch --wait --parsable --requeue --job-name=s8p-$NAME \
    --partition=default_partition --exclude=cpu-node-01,cpu-node-04,cpu-node-a,cpu-node-b --array=0-$((SH-1))%24 \
    --cpus-per-task=16 --mem=64G --time=12:00:00 --output=$B-logs/shard-%a-%A.log \
    --wrap "ID=\$SLURM_ARRAY_TASK_ID; $SHARD_CMD" || echo "some shards failed"
fi
echo "== merge $(date)"
[ -f $B-merge/success.json ] || /usr/bin/time -v "$W/.venv/bin/ecad" stage8 merge --plan-directory $B-plan \
  $(for i in $(seq 0 $((SH-1))); do [ -d $B-shards/shard-$i ] && echo --shard-directory $B-shards/shard-$i; done) \
  --output-directory $B-merge > /dev/null
cat $B-merge/success.json
echo "== done $(date)"
