#!/usr/bin/env bash
#SBATCH --job-name=bitw-photo-urls-v3safe
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --requeue
#SBATCH --output=/data/ecad-corpus-runs/release-hf-v3-photo-urls.slurm-%j.log
# Photo URL verification (passes 2+3) for the v3-safe accepted photos. Resumable: pass 2
# reloads its fetch journal from <out>.partial/fetch_journal.jsonl; completed passes are no-ops.
set -euo pipefail
R=/data/ecad-corpus-runs
cd /opt/ecad-corpus/experiments/release_hf
printf 'host=%s job=%s started=%s\n' "$(hostname)" "${SLURM_JOB_ID:-}" "$(date --iso-8601=seconds)"
../../.venv/bin/python photo_urls_v2.py $R/release-hf-v3-photo-urls-base $R/release-hf-v3-photo-urls-p2
../../.venv/bin/python photo_urls_v3.py $R/release-hf-v3-photo-urls-p2 $R/release-hf-v3-photo-urls-p3
printf 'finished=%s\n' "$(date --iso-8601=seconds)"
