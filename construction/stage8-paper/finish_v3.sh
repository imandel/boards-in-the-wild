#!/bin/bash
# Finish the NON-CANONICAL v3 chain after its shards: merge -> split extension (byte closure)
# -> nominal COCO for v3-full and v3-safe -> public labels for both (provisional rights lookup)
# -> funnel and reproduction vs v2 D-r2. Every output is a fresh namespace; nothing is sent to
# release until the published set is confirmed.
# Usage (detached): CODE_ROOT=<worktree> finish_v3.sh
set -euo pipefail
W=${CODE_ROOT:?}
R=/data/ecad-corpus-runs
V3=$R/match-expand-v3-paper-accepted-mappings-v3
B=$R/stage8-paper-v3-d-v1
S8=$W/experiments/stage8_component_corpus
sha() { sha256sum "$1" | cut -d' ' -f1; }
SB="/usr/local/slurm/current/bin/sbatch --wait --parsable --partition=pierson --cpus-per-task=2 --time=06:00:00"
echo "== revision $(git -C "$W" rev-parse HEAD) dirty=$(git -C "$W" status --short | wc -l) $(date)"
while [ "$(/usr/local/slurm/current/bin/squeue --me -n s8p-v3-d-v1 -h | wc -l)" -gt 0 ]; do sleep 60; done
IDS=$("$W/.venv/bin/python" -c "import pyarrow.parquet as pq,sys; print(' '.join(str(i) for i in sorted(set(pq.read_table(sys.argv[1],columns=['shard_id']).column(0).to_pylist()))))" $B-plan/work_items.parquet)
for ID in $IDS; do [ -f $B-shards/shard-$ID/success.json ] || { echo "missing shard $ID"; exit 3; }; done
"$W/.venv/bin/python" - $B-shards <<'PY'
import glob, sys, pyarrow.parquet as pq
bad = [(d, r["relation_id"]) for d in sorted(glob.glob(sys.argv[1] + "/shard-*"))
       for r in pq.read_table(d + "/transforms.parquet", columns=["relation_id", "reason_code"]).to_pylist()
       if r["reason_code"].startswith(("marker_fallback_kicad_", "marker_fallback_runtime"))]
print("infrastructure failures:", bad)
sys.exit(4 if bad else 0)
PY
echo "== merge $(date)"
DIRS=$(for ID in $IDS; do printf -- "--shard-directory %s " $B-shards/shard-$ID; done)
[ -f $B-merge/success.json ] || $SB --mem=160G --job-name=s8p-v3-merge --output=$B-logs/merge-%j.log \
  --wrap "cd $W && .venv/bin/ecad stage8 merge --plan-directory $B-plan $DIRS --output-directory $B-merge"
echo "== split $(date)"
SPLIT=$R/stage8-paper-development-split-v3-byteclosure-v1
[ -f $SPLIT/success.json ] || "$S8/.venv/bin/ecad-stage8-paper-split-extend" \
  --accepted-mappings $V3/accepted_mappings.parquet --accepted-mappings-sha256 $(sha $V3/accepted_mappings.parquet) \
  --prior-split-dir $R/stage8-paper-development-split-v2-byteclosure-v1 \
  --prior-split-success-sha256 $(sha $R/stage8-paper-development-split-v2-byteclosure-v1/success.json) \
  --family-identities $R/component-segmentation-pilot-v1/hq-selection/stage8-full-family-identities.json \
  --family-identities-sha256 9d04b028888c4d547892374275588a2683b2c34ef34cf0ddc15a963c8188331c \
  --photo-inputs $R/stage8-paper-full-b-v1-inputs/explicit_inputs.parquet \
  --photo-inputs-sha256 $(sha $R/stage8-paper-full-b-v1-inputs/explicit_inputs.parquet) \
  --photo-inputs $B-inputs/explicit_inputs.parquet --photo-inputs-sha256 $(sha $B-inputs/explicit_inputs.parquet) \
  --output-dir $SPLIT > /dev/null
SETS=$R/stage8-paper-v3-published-sets-v1
RIGHTS=$R/stage8-paper-rights-lookup-v3-v1
for SET in v3_full v3_safe; do
  NAME=${SET//_/-}
  echo "== coco $SET $(date)"
  [ -f $R/stage8-paper-nominal-coco-$NAME-v1/success.json ] || $SB --mem=160G --job-name=s8p-coco-$NAME \
    --output=$B-logs/coco-$NAME-%j.log --wrap "cd $W && .venv/bin/ecad stage8 export-nominal-coco \
    --merge-directory $B-merge --output-directory $R/stage8-paper-nominal-coco-$NAME-v1 \
    --split-directory $SPLIT --split-success-sha256 $(sha $SPLIT/success.json) \
    --subset-table $SETS/$SET.parquet --subset-table-sha256 $(sha $SETS/$SET.parquet) --subset-name $SET"
  echo "== public $SET $(date)"
  [ -f $R/stage8-paper-public-labels-$NAME-v1/success.json ] || $SB --mem=160G --job-name=s8p-public-$NAME \
    --output=$B-logs/public-$NAME-%j.log --wrap "cd $W && .venv/bin/ecad stage8 export-public-labels \
    --nominal-directory $R/stage8-paper-nominal-coco-$NAME-v1 --nominal-success-sha256 $(sha $R/stage8-paper-nominal-coco-$NAME-v1/success.json) \
    --merge-directory $B-merge --merge-success-sha256 $(sha $B-merge/success.json) \
    --rights-directory $RIGHTS --rights-success-sha256 $(sha $RIGHTS/success.json) \
    --accepted-mappings $V3/accepted_mappings.parquet --accepted-mappings-sha256 $(sha $V3/accepted_mappings.parquet) \
    --output-directory $R/stage8-paper-public-labels-$NAME-v1"
done
echo "== funnel and reproduction $(date)"
cd $W
[ -d $B-funnel ] || .venv/bin/python experiments/stage8_paper/funnel.py --merge $B-merge --plan $B-plan \
  --protection $R/stage8-paper-selection-v3full-v1/protection.parquet --accepted $V3/accepted_mappings.parquet \
  --inputs $B-inputs --output $B-funnel > /dev/null
[ -d $R/stage8-paper-compare-d-v3-v1 ] || .venv/bin/python experiments/stage8_paper/compare_arms.py \
  --prior $R/stage8-paper-full-d-v1-merge-r2 --prior-plan $R/stage8-paper-full-d-v1-plan \
  --candidate $B-merge --candidate-plan $B-plan --output $R/stage8-paper-compare-d-v3-v1 > /dev/null
echo "== done $(date)"
