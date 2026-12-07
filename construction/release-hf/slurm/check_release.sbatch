#!/usr/bin/env bash
#SBATCH --job-name=bitw-check
#SBATCH --partition=pierson
#SBATCH --nodelist=cpu-node-a
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/data/ecad-corpus-runs/release-hf-check.slurm-%j.log
# usage: sbatch check_release.sbatch <release_root> <out_dir> <numbers.tex> [extra args]
set -euo pipefail
cd /opt/ecad-corpus
mkdir -p "$2"
.venv/bin/python experiments/release_hf/check_release.py "$1" "$2" --numbers "$3" \
  --code-repo /opt/boards-in-the-wild --mirror /data/ecad-corpus-runs/release-hf-v1-upload-mirror \
  --skip-checksums "${@:4}"
