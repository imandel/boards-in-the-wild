# Execution adapters

The benchmark planner and metrics must remain executor-independent. Launchers added here
will map declarative requirements to local or SLURM execution.

Expected sequence:

1. CPU manifest planning and validation.
2. One tiny GPU/model preflight per adapter.
3. Deterministic externally assigned inference shards.
4. Deterministic metric merge and report generation.

SLURM jobs use the lowest compatible partition, `--requeue`, node-local scratch, isolated
model caches, and low-frequency structured progress updates. Model download is a distinct
checksum-verified preparation action, not an implicit operation by every array task.
