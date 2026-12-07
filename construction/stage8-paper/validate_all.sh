#!/bin/bash
# Run the three human-evidence validations for one nominal COCO + merge, as a SLURM job.
# Truth inputs are node-local copies of exact /data files (copied once, SHA-listed in
# <VAL>/copied.sha256); they are persisted next to the outputs.
# Usage: CODE_ROOT=<worktree> VAL=<dir with truth/ photos/ landmark/> validate_all.sh <coco name> <merge dir name> <tag>
set -euo pipefail
COCO=$1; ARM=$2; TAG=$3
W=${CODE_ROOT:?}; VAL=${VAL:?}
R=/data/ecad-corpus-runs
O=$R/stage8-paper-validation-$TAG
mkdir -p $O/inputs
cp -rn $VAL/truth $VAL/photos $VAL/landmark $VAL/copied.sha256 $O/inputs/ 2>/dev/null || true
CEN=$R/match-expand-v3-exif-census-v1/v2_mapping_orientation.parquet
/usr/local/slurm/current/bin/sbatch --wait --parsable --job-name=s8p-val-$TAG --partition=${PARTITION:-pierson} \
  --cpus-per-task=2 --mem=${MEM:-64G} --time=02:00:00 --output=$O/validate-%j.log --wrap "cd $W && export PYTHONDONTWRITEBYTECODE=1 && \
  .venv/bin/python experiments/stage8_paper/validate_human_f7.py --coco $R/stage8-paper-$COCO --runs-root $R --output $O/human-f7 && \
  .venv/bin/python experiments/stage8_paper/validate_exhaustive_truth.py --coco $R/stage8-paper-$COCO --truth $O/inputs/truth --photos $O/inputs/photos --output $O/exhaustive-truth && \
  .venv/bin/python experiments/stage8_paper/validate_landmarks.py --merge $R/stage8-paper-$ARM --landmarks $O/inputs/landmark --exif-census $CEN --output $O/landmarks"
echo "== revision $(git -C "$W" rev-parse HEAD) done $(date)"
