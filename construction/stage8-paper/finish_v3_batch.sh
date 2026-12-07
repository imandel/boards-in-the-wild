#!/bin/bash
# Batch wrapper (survives the interactive allocation): wait for any in-flight v3 export job,
# rerun the idempotent finish_v3.sh (skips completed namespaces), then build the v3-safe public
# export from RELEASE's authoritative v3-safe rights table in its own namespace.
#SBATCH --job-name=s8p-v3-finish
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --requeue
set -euo pipefail
W=${CODE_ROOT:-/opt/ecad-corpus}
R=/data/ecad-corpus-runs
SQ=/usr/local/slurm/current/bin/squeue
echo "== batch finish $(date) job ${SLURM_JOB_ID:-local} code $(git -C "$W" rev-parse HEAD)"
while $SQ --me -h -o "%j" 2>/dev/null | grep -qE "^s8p-(coco|public|v3-merge)"; do sleep 60; done
CODE_ROOT=$W bash "$W/experiments/stage8_paper/finish_v3.sh"
sha() { sha256sum "$1" | cut -d' ' -f1; }
V3=$R/match-expand-v3-paper-accepted-mappings-v3
OUT=$R/stage8-paper-public-labels-v3-safe-release-v1
echo "== authoritative v3-safe public export $(date)"
[ -f $OUT/success.json ] || /usr/local/slurm/current/bin/sbatch --wait --parsable --partition=pierson \
  --cpus-per-task=2 --mem=160G --time=04:00:00 --job-name=s8p-public-v3-safe-release \
  --output=$R/stage8-paper-v3-d-v1-logs/public-v3-safe-release-%j.log --wrap "cd $W && .venv/bin/ecad stage8 export-public-labels \
  --nominal-directory $R/stage8-paper-nominal-coco-v3-safe-v1 --nominal-success-sha256 $(sha $R/stage8-paper-nominal-coco-v3-safe-v1/success.json) \
  --merge-directory $R/stage8-paper-v3-d-v1-merge --merge-success-sha256 $(sha $R/stage8-paper-v3-d-v1-merge/success.json) \
  --rights-directory $R/release-hf-v3-rights-class-v1 --rights-success-sha256 5a1de1321bd665a2998081ed0464e7e551e139833e710de54b8361ae00cf2d67 \
  --accepted-mappings $V3/accepted_mappings.parquet --accepted-mappings-sha256 $(sha $V3/accepted_mappings.parquet) \
  --output-directory $OUT"
echo "== all done $(date)"
