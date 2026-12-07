#!/bin/bash
# Canonical paper Stage 8 arm (plan v3 / shard v5 / merge v5 and later), parameterized by the
# accepted-mapping authority so the same chain reruns unchanged on an additive table.
#
# Run it from a detached worktree frozen at the arm's commit: the chain imports the code of
# the checkout this script lives in, and a checkout that changes mid-run mixes versions.
#
# Usage (detached):
#   ACC=<accepted_mappings.parquet> ACC_RECEIPT=<success.json> ACC_SHA=<sha256> \
#   POLICY=paper-accepted-mappings/v2 run_arm.sh <name> <selection dir> <shards> [local|slurm] [inputs dir]
# Writes /data/ecad-corpus-runs/stage8-paper-<name>-{inputs,plan,marker,shards,merge,logs}.
# An existing inputs directory (same materializer version, same selection) may be reused.
set -euo pipefail
NAME=$1; SEL=$2; SH=$3; MODE=${4:-local}; INPUTS=${5:-}
W=${CODE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
# Shards run the marker fallback: its AppImage copy goes to TMPDIR and must be executable
# (node-local /scratch is mounted noexec), its extraction (~1.3 GB) goes to /tmp. 16 CPUs and
# 64 GB per shard cap co-scheduling at ~2-4 shards per node so a 15 GB /tmp cannot fill.
: "${SHARD_TMP:=/tmp/\$USER}"
S8=$W/experiments/stage8_component_corpus
R=/data/ecad-corpus-runs
: "${ACC:=$R/stage7-accepted-mappings-v2-copy/accepted_mappings.parquet}"
: "${ACC_RECEIPT:=$R/stage7-accepted-mappings-v2-copy/stage7_success.json}"
: "${ACC_SHA:=10100de50fa5b280267146a87c71ac6a8cf98066406ebe7addeb1dc92847d377}"
: "${POLICY:=paper-accepted-mappings/v2}"
: "${REGION_ROUTE:=marker_fallback}"
APPIMAGE=$R/stage8-paper-tools/kicad-10.0.3-x86_64.AppImage
B=$R/stage8-paper-$NAME
: "${INPUTS:=$B-inputs}"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp/$USER
mkdir -p /tmp/$USER $B-logs
sha() { sha256sum "$1" | cut -d' ' -f1; }
echo "== revision $(git -C "$W" rev-parse HEAD) dirty=$(git -C "$W" status --short | wc -l) policy=$POLICY acc=$ACC_SHA $(date)"
echo "== inputs $INPUTS $(date)"
[ -f $INPUTS/success.json ] || "$S8/.venv/bin/ecad-stage8-materialize-inputs" \
  --accepted-policy $POLICY --accepted-mappings $ACC --accepted-mappings-sha256 $ACC_SHA \
  --accepted-receipt $ACC_RECEIPT --accepted-receipt-sha256 $(sha $ACC_RECEIPT) \
  --seed-success $SEL/success.json --seed-success-sha256 $(sha $SEL/success.json) \
  --selection-table $SEL/selection.parquet --selection-table-sha256 $(sha $SEL/selection.parquet) \
  --project-root /data/ecad-corpus --legacy-root legacy_hw=/data/legacy-scrape \
  --legacy-root legacy_oshwa=/data/bombolini/benchmarks/datasets/oshwa/data \
  --output-dir $INPUTS --group project-group > /dev/null
cat $INPUTS/summary.json
echo "== plan $(date)"
[ -f $B-plan/success.json ] || "$W/.venv/bin/ecad" stage8 plan --accepted-policy $POLICY \
  --accepted-mappings $ACC --accepted-mappings-sha256 $ACC_SHA \
  --accepted-receipt $ACC_RECEIPT --accepted-receipt-sha256 $(sha $ACC_RECEIPT) \
  --explicit-inputs $INPUTS/explicit_inputs.parquet --explicit-inputs-sha256 $(sha $INPUTS/explicit_inputs.parquet) \
  --protection-table $SEL/protection.parquet --protection-table-sha256 $(sha $SEL/protection.parquet) \
  --protection-receipt $SEL/success.json --protection-receipt-sha256 $(sha $SEL/success.json) \
  --region-boardfit-route $REGION_ROUTE --shards $SH --output-directory $B-plan > /dev/null
cat $B-plan/success.json
echo "== marker manifest $(date)"
[ -f $B-marker/manifest.json ] || "$S8/.venv/bin/ecad-stage8-marker-manifest" --plan-directory $B-plan \
  --accepted-mappings $ACC --accepted-mappings-sha256 $ACC_SHA \
  --project-root /data/ecad-corpus --kicad-appimage $APPIMAGE --output $B-marker/manifest.json 2>/dev/null
MSHA=$(sha $B-marker/manifest.json)
IDS=$("$W/.venv/bin/python" -c "import pyarrow.parquet as pq,sys; print(' '.join(str(i) for i in sorted(set(pq.read_table(sys.argv[1],columns=['shard_id']).column(0).to_pylist()))))" $B-plan/work_items.parquet)
echo "== shards ($MODE) ids: $IDS $(date)"
mkdir -p $B-shards
SHARD_CMD="cd $W && export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$SHARD_TMP && mkdir -p $SHARD_TMP && \
[ -f $B-shards/shard-\$ID/success.json ] || /usr/bin/time -v .venv/bin/ecad stage8 run-shard --plan-directory $B-plan \
--shard-id \$ID --project-root /data/ecad-corpus --output-directory $B-shards/shard-\$ID \
--marker-transform-fallback-manifest $B-marker/manifest.json --marker-transform-fallback-manifest-sha256 $MSHA \
--marker-transform-kicad-appimage $APPIMAGE"
if [ "$MODE" = local ]; then
  for ID in $IDS; do (eval "$SHARD_CMD") > $B-logs/shard-$ID.log 2>&1 || echo "shard $ID failed"; done
else
  ARRAY=$(echo $IDS | tr ' ' ',')
  /usr/local/slurm/current/bin/sbatch --wait --parsable --requeue --job-name=s8p-$NAME \
    --partition=default_partition --exclude=cpu-node-01,cpu-node-04,cpu-node-a,cpu-node-b --array=$ARRAY%${THROTTLE:-24} \
    --cpus-per-task=16 --mem=64G --time=12:00:00 --output=$B-logs/shard-%a-%A.log \
    --wrap "ID=\$SLURM_ARRAY_TASK_ID; $SHARD_CMD" || echo "some shards failed"
fi
echo "== merge $(date)"
[ -f $B-merge/success.json ] || /usr/bin/time -v "$W/.venv/bin/ecad" stage8 merge --plan-directory $B-plan \
  $(for ID in $IDS; do echo --shard-directory $B-shards/shard-$ID; done) \
  --output-directory $B-merge > /dev/null
cat $B-merge/success.json
echo "== done $(date)"
