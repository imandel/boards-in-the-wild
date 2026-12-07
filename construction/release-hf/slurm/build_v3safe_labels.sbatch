#!/usr/bin/env bash
#SBATCH --job-name=bitw-v3safe-labels
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/data/ecad-corpus-runs/release-hf-v3-labels-v1.slurm-%j.log
# v3-safe labels: stage8 v3 merge + public export built from the release v3 rights table.
set -euo pipefail
R=/data/ecad-corpus-runs
cd /opt/ecad-corpus
printf 'host=%s job=%s started=%s\n' "$(hostname)" "${SLURM_JOB_ID:-}" "$(date --iso-8601=seconds)"
.venv/bin/python experiments/release_hf/build_labels.py $R/release-hf-v3-tables-v1 \
  $R/stage8-paper-v3-d-v1-merge $R/stage8-paper-public-labels-v3-safe-release-v1 $R/release-hf-v3-labels-v1
printf 'finished=%s\n' "$(date --iso-8601=seconds)"
