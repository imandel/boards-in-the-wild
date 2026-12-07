#!/usr/bin/env bash
#SBATCH --job-name=bitw-v3safe-final
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/data/ecad-corpus-runs/release-hf-v3-tables-v2.slurm-%j.log
# v3-safe canonical rebuild: tables (v2 evaluation keyed by v2 relation ids) + labels.
set -euo pipefail
R=/data/ecad-corpus-runs
cd /opt/ecad-corpus
.venv/bin/python experiments/release_hf/build_tables.py $R/release-hf-v3-tables-v2 \
  --accepted $R/match-expand-v3-paper-accepted-mappings-v3/accepted_mappings.parquet \
  --accepted-filter in_v3_safe --accepted-set-id paper-accepted-mappings/v3-safe \
  --split-table $R/stage8-paper-development-split-v3-byteclosure-v1/development_split.parquet \
  --transforms $R/stage8-paper-v3-d-v1-merge/transforms.parquet \
  --photo-urls $R/release-hf-v3-photo-urls-p3/photo_urls.parquet
.venv/bin/python experiments/release_hf/build_labels.py $R/release-hf-v3-tables-v2 \
  $R/stage8-paper-v3-d-v1-merge $R/stage8-paper-public-labels-v3-safe-release-v1 $R/release-hf-v3-labels-v2
printf 'finished=%s\n' "$(date --iso-8601=seconds)"
