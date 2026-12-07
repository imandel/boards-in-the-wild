#!/usr/bin/env bash
#SBATCH --job-name=bitw-upload-main
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/data/ecad-corpus-runs/release-hf-upload-main.slurm-%j.log
# Decision 2026-09-29: make v3-safe canonical. Updates the v3-candidate branch,
# then commits the same content to main (public) and tags v1.0.0. rc tags are left as they are.
set -euo pipefail
R=/data/ecad-corpus-runs
U=$R/release-hf-v3-upload-final
cd /opt/ecad-corpus
.venv/bin/python experiments/release_hf/upload_hf.py $U --mirror $R/release-hf-v1-upload-mirror --branch v3-candidate
.venv/bin/python experiments/release_hf/upload_hf.py $U --mirror $R/release-hf-v1-upload-mirror --allow-public-main --tag v1.0.0
