#!/usr/bin/env bash
#SBATCH --job-name=bitw-upload-branch
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --requeue
#SBATCH --output=/data/ecad-corpus-runs/release-hf-upload-branch.slurm-%j.log
# usage: sbatch upload_branch.sbatch <tables_upload_root> <branch> [tag]
# Commits only missing/changed files to the Hub BRANCH (created from main if absent); main untouched.
# Resumable: reruns commit whatever is still missing.
set -euo pipefail
cd /opt/ecad-corpus
.venv/bin/python experiments/release_hf/upload_hf.py "$1" \
  --mirror /data/ecad-corpus-runs/release-hf-v1-upload-mirror --branch "$2" ${3:+--tag "$3"}
