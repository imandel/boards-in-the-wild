#!/bin/bash
# Merge one arm's complete shard set as a SLURM job (the merge holds every table in memory;
# a 4,697-relation product needs far more than an interactive allocation). The merge is short
# and memory-bound; default_partition left it pending on priority for 40 min, so it runs on the
# group partition by default (PARTITION=default_partition overrides).
# Usage: CODE_ROOT=<frozen worktree> merge_arm.sh <name> [mem]
set -euo pipefail
NAME=$1; MEM=${2:-80G}; PART=${PARTITION:-pierson}
W=${CODE_ROOT:?CODE_ROOT must name the arm worktree}
B=/data/ecad-corpus-runs/stage8-paper-$NAME
IDS=$("$W/.venv/bin/python" -c "import pyarrow.parquet as pq,sys; print(' '.join(str(i) for i in sorted(set(pq.read_table(sys.argv[1],columns=['shard_id']).column(0).to_pylist()))))" $B-plan/work_items.parquet)
for ID in $IDS; do [ -f $B-shards/shard-$ID/success.json ] || { echo "missing shard $ID"; exit 3; }; done
DIRS=$(for ID in $IDS; do printf -- "--shard-directory %s " $B-shards/shard-$ID; done)
echo "== merge $NAME revision $(git -C "$W" rev-parse HEAD) $(date)"
/usr/local/slurm/current/bin/sbatch --wait --parsable --job-name=s8p-merge-$NAME --partition=$PART \
  --exclude=cpu-node-01,cpu-node-04 --cpus-per-task=2 --mem=$MEM --time=04:00:00 \
  --output=$B-logs/merge-%j.log \
  --wrap "cd $W && export PYTHONDONTWRITEBYTECODE=1 && /usr/bin/time -v .venv/bin/ecad stage8 merge --plan-directory $B-plan $DIRS --output-directory $B-merge"
cat $B-merge/success.json
echo "== done $(date)"
