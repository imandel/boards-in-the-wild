#!/usr/bin/env bash
#SBATCH --job-name=bitw-v2-final-build
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/data/ecad-corpus-runs/release-hf-v1-tables-v6.slurm-%j.log
# v2 final candidate: rc2 inputs + photo URL pass 3 (+14 verified). Builds only; no upload.
# Not requeued: builders refuse a stale .partial; on failure remove it and resubmit.
set -euo pipefail
R=/data/ecad-corpus-runs
cd /opt/ecad-corpus
printf 'host=%s job=%s started=%s\n' "$(hostname)" "${SLURM_JOB_ID:-}" "$(date --iso-8601=seconds)"
.venv/bin/python experiments/release_hf/build_tables.py $R/release-hf-v1-tables-v6 \
  --transforms $R/stage8-paper-full-d-v1-merge-r2/transforms.parquet \
  --photo-urls $R/release-hf-v1-photo-urls-v3/photo_urls.parquet
.venv/bin/python experiments/release_hf/build_labels.py $R/release-hf-v1-tables-v6 \
  $R/stage8-paper-full-d-v1-merge-r2 $R/stage8-paper-public-labels-d-v1 $R/release-hf-v1-labels-d-t6
printf 'finished=%s\n' "$(date --iso-8601=seconds)"
