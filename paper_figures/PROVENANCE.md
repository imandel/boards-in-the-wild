# Provenance of `paper_figures/`

Copied from `experiments/paper_figures/` in the development repository (`ecad-corpus`) at
commit `16f4528` (branch `exp/paper-camera-ready-analysis`, 2026-10-01).

Changes made when copying:

- No code logic was modified.
- Cluster storage roots, checkouts, and tool paths in configs, scripts, and SLURM files were
  replaced with placeholders (`/data/ecad-corpus-runs`, `/data/...`, `/opt/ecad-corpus`).
- Comments and free-text `decided_by` fields naming internal reviewer roles were reworded.

The JSON configs pin the exact internal pipeline receipts (by SHA-256) that produced the
paper's figures and tables. The construction code that generated those receipts is archived
under [`../construction/`](../construction/), and the released Hugging Face dataset carries
the same final counts in its tables and `manifest.json`.
