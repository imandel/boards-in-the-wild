#!/usr/bin/env bash
#SBATCH --job-name=bitw-v3safe-tables
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/data/ecad-corpus-runs/release-hf-v3-tables-v1.slurm-%j.log
# v3-safe tables (no labels yet): accepted v3 filtered in_v3_safe, split v4, v3 merge transforms,
# photo URLs pass 3 for v3-safe. Not requeued: on failure remove the .partial and resubmit.
set -euo pipefail
R=/data/ecad-corpus-runs
cd /opt/ecad-corpus
printf 'host=%s job=%s started=%s\n' "$(hostname)" "${SLURM_JOB_ID:-}" "$(date --iso-8601=seconds)"
.venv/bin/python experiments/release_hf/build_tables.py $R/release-hf-v3-tables-v1 \
  --accepted $R/match-expand-v3-paper-accepted-mappings-v3/accepted_mappings.parquet \
  --accepted-filter in_v3_safe --accepted-set-id paper-accepted-mappings/v3-safe \
  --split-table $R/stage8-paper-development-split-v3-byteclosure-v1/development_split.parquet \
  --transforms $R/stage8-paper-v3-d-v1-merge/transforms.parquet \
  --photo-urls $R/release-hf-v3-photo-urls-p3/photo_urls.parquet
printf 'finished=%s\n' "$(date --iso-8601=seconds)"
