#!/bin/bash
#SBATCH --job-name=board-area-v1
#SBATCH --partition=default_partition
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=/data/ecad-corpus-runs/logs/board-area-v1-%j.log
set -euo pipefail
export TMPDIR=/tmp/$USER/board-area-${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
cd /opt/ecad-corpus/experiments/paper_figures
PYTHONPATH=src /data/venvs/paper-figures-cr/bin/python -m ecad_paper_figures.board_area \
  --objects /data/ecad-corpus-runs/match-expand-v3-frozen-inputs-v1/unified_match_pipeline_v1/subject_snapshot_v2/objects.parquet \
  --config configs/board_area_v1.json \
  --kicad-cli /data/runtime/kicad-10.0.3/kicad10_0_3-cli \
  --output-dir /data/ecad-corpus-runs/paper-cr-board-area-v1 \
  --stage-root "$TMPDIR/stage" --workers 16 --chunk-size 200 --code-revision 49a8d28f5dda72916b9c512c9abb90d852156e2b
rm -rf "$TMPDIR"
