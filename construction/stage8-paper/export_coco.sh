#!/bin/bash
# Nominal design-intent COCO for one merged arm, as a SLURM job (whole-product in memory).
# Usage: CODE_ROOT=<worktree at a committed revision> export_coco.sh <arm name> <coco name> <split dir>
set -euo pipefail
ARM=$1; OUT=$2; SPLIT=$3
W=${CODE_ROOT:?CODE_ROOT must name a clean worktree}
R=/data/ecad-corpus-runs
SPLIT_SHA=$(sha256sum $SPLIT/success.json | cut -d' ' -f1)
echo "== coco $OUT from $ARM revision $(git -C "$W" rev-parse HEAD) dirty=$(git -C "$W" status --short | wc -l) $(date)"
/usr/local/slurm/current/bin/sbatch --wait --parsable --job-name=s8p-coco-$OUT --partition=${PARTITION:-pierson} \
  --cpus-per-task=2 --mem=${MEM:-96G} --time=04:00:00 --output=$R/stage8-paper-$ARM-logs/coco-$OUT-%j.log \
  --wrap "cd $W && export PYTHONDONTWRITEBYTECODE=1 && /usr/bin/time -v .venv/bin/ecad stage8 export-nominal-coco --merge-directory $R/stage8-paper-$ARM-merge --output-directory $R/stage8-paper-$OUT --split-directory $SPLIT --split-success-sha256 $SPLIT_SHA"
echo "== done $(date)"
