# Paper figures and tables

Scripts and configs (`ecad-paper-figures`) that generated the figures, tables, and LaTeX
count macros for the *Boards in the Wild* paper from frozen pipeline outputs. Each script
verifies its inputs by SHA-256 and writes its results into a new output directory with a
`success.json` receipt.

## Modules

| module | config(s) | output |
|---|---|---|
| `v3_counts.py` | `configs/camera_ready_v3.json` | v3 accepted-set counts (`v3-safe`: 9,449 mappings across 3,998 boards; `v3-full`: 9,806 mappings), matching funnel, v2-to-v3 delta, EXIF counts, and `accepted_mappings_v3_safe.parquet` |
| `v3_compute.py` | `configs/camera_ready_compute_v3.json` | completion-run GPU hours and unique LoMa-R feature counts from shard summaries |
| `v3_eval.py` | `configs/camera_ready_eval_v3.json` | blinded 600-mapping precision evaluation, inter-rater agreement, and front/back Wilson intervals |
| `camera_ready_tables.py` | `configs/camera_ready_tables_v3.json`, `configs/camera_ready_tables_v2.json` | Appendix A sources table, representativeness checks, and board-area outlier audits (`sources`, `representativeness`, `representativeness-v3`, `area-outliers`, `area-audit`) |
| `prisma_counts.py` | `configs/camera_ready_prisma_v2.json` | stage-by-stage construction flow counts (Construction Pipeline) |
| `compute_table.py` | `configs/camera_ready_compute_v2.json` | compute and runtime breakdown for the first production run |
| `solder_jumpers.py` | `configs/camera_ready_jumpers_v3_safe.json`, `v2_c`, `v2_d` | geometry- and name-based solder-jumper counts (Demonstrations) |
| `board_area.py` | `configs/board_area_v1.json`, `workflows/board_area_v1.sbatch` | corpus-wide board-area table over the 14,024 normalized boards |
| `characterization.py` | `configs/corpus_characterization_v1.json`, `workflows/corpus_characterization_v1.sub` | corpus-characterization builder (`ecad-paper-figures build`) producing `design_metrics.parquet` and initial figures |
| `compact_coverage.py` | — | paired-bar coverage plot by source and original ECAD format (Composition and Coverage) |
| `compact_design_characteristics.py` | `configs/outline_validity_v1.json` | four-panel composition plot: copper layers, components per board, board area, and passive package sizes |
| `compact_area_scatter.py` | `configs/outline_validity_v1.json` | vector board area vs. component count scatter plot |
| `cr_common.py` | — | shared SHA-256 verification, atomic output promotion, and LaTeX macro helpers |

## Running

The configs under `configs/` pin each input receipt or table by SHA-256 and use
`/data/ecad-corpus-runs/...` placeholders for the original cluster paths. To rerun a script
against local outputs, update the paths in its config (or pass the parquet paths directly to
the `compact_*` plotting modules). For example:

```bash
cd paper_figures
uv sync --group dev

uv run python -m ecad_paper_figures.v3_counts \
  --config configs/camera_ready_v3.json \
  --output /path/to/paper-cr-v3-counts-v1

uv run python -m ecad_paper_figures.camera_ready_tables sources \
  --config configs/camera_ready_tables_v3.json \
  --output /path/to/paper-cr-sources-v3
```

The plotting modules read `design_metrics.parquet` and an accepted-relations table directly:

```bash
uv run python -m ecad_paper_figures.compact_coverage \
  --design-metrics /path/to/design_metrics.parquet \
  --accepted-relations /path/to/accepted_mappings_v3_safe.parquet \
  --output-dir /path/to/coverage-out \
  --expected-designs 14024 \
  --expected-relations 9449 \
  --source-fingerprint <sha256> \
  --code-revision <git-rev>
```

## Unit tests

The unit tests run locally without cluster data:

```bash
cd paper_figures
uv sync --group dev
uv run python -m pytest tests
```

See [`PROVENANCE.md`](PROVENANCE.md) for the source commit and snapshot changes.
