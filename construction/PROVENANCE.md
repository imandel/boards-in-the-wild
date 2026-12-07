# Provenance of the construction snapshot

Dataset release: Hugging Face `imandel/boards-in-the-wild`, tag `v1.0.0` (commit `c11d519`,
published 2026-09-29 15:45 UTC). Each directory below was copied from the development
repository (`ecad-corpus`) at the last commit on its branch before the release, unless noted
otherwise.

| directory | source path | commit | branch, date |
|---|---|---|---|
| `ecad-corpus/` | `pyproject.toml`, `uv.lock`, `src/`, `tests/` | `641cfee` | `exp/stage8-paper-full`, 2026-09-29 (`src/` matches `main` plus the Stage 8 production files, unchanged since `28f2163`, the commit cited by the Stage 8 receipts) |
| `matcher/` | `experiments/stage4a_matcher_benchmark/` | `7bd58bb` | `exp/match-expand-v3`, 2026-09-29 |
| `photo-ranking/` | `experiments/photo_ranking/` | `7bd58bb` | `exp/match-expand-v3`, 2026-09-29 |
| `workflows/slurm/match-expand-v3/` | `workflows/slurm/match_expand_v3/` | `7bd58bb` | `exp/match-expand-v3`, 2026-09-29 |
| `workflows/slurm/normalization/` | `workflows/slurm/normalization_production_*.sub`, `normalization_pcbrnd_rescue.sub` | `f664dca` | `main`, 2026-09-29 |
| `stage8-paper/` | `experiments/stage8_paper/` | `641cfee` | `exp/stage8-paper-full`, 2026-09-29 |
| `release-hf/` | `experiments/release_hf/` | `36079d9` | `exp/release-hf-v1`, 2026-09-29 |
| `downstream-detection/` | `experiments/paper_downstream/` | `850ac42` | `exp/paper-downstream-detection`, 2026-09-29 |
| `../paper_figures/` | `experiments/paper_figures/` | `16f4528` | `exp/paper-camera-ready-analysis`, 2026-10-01 (camera-ready figures computed from the frozen release outputs) |

## Changes made when copying

No code logic was modified. Cluster-specific paths, host names, and group names were
replaced with placeholders:

| original | placeholder |
|---|---|
| cluster storage roots for runs, models, environments, and caches | `/data/ecad-corpus-runs`, `/data/models`, `/data/venvs`, `/data/...` |
| user checkouts and worktrees of the development repository | `/opt/ecad-corpus` (and `/opt/boards-in-the-wild`) |
| per-user scratch and temporary directories | `/scratch/user`, `/tmp/user` |
| shared tool installs (KiCad AppImage, uv) | `/opt/tools` |
| cluster host names, including the host-name filter in `release-hf/build_tables.py` and test strings in `ecad-corpus/tests/test_repository_isolation.py` | `cpu-node-a`, `cpu-node-b`, `cpu-node-*`, `gpu-node-*`, `login-node-*` |
| the cluster Unix group | `project-group` |

`matcher/src/ecad_match_bench/expand_v3_region_check.py` reads the Gemini API key from
`/opt/ecad-corpus/.env` (a placeholder for the original key file); no credentials are
included.

Additional snapshot adjustments:

- Added `ecad-corpus/README.md` (replacing an internal status note) and copied
  `ecad-corpus/review_specs/` from the development repository root so `ecad_corpus.review`
  and its tests resolve it locally.
- Omitted 49 test files from `ecad-corpus/tests/` that import from `experiments/` or
  `training/` directories outside this snapshot; the remaining tests are unchanged.
- Omitted the detection experiment's protocol and results notes from
  `downstream-detection/`, and reworded comments and free-text metadata naming internal
  reviewer roles.
- Omitted development notes, planning documents, and dated progress reports
  (`matcher/AGENTS.md`, `PLAN.md`, `REGISTRATION_QUALITY_PLAN.md`,
  `REGISTRATION_RESULTS_2026-07-12.md`, `RESULTS_2026-07-12.md`; and in `photo-ranking/`,
  `INSTANCE_BENCHMARK_REPORT.md`, `SAM3_1_EXPERIMENT_REPORT.md`,
  `VLM_REFRESH_COST_ESTIMATE.md`), as well as the v3 review/adjudication servers and tunnel
  scripts.

## Runs behind the released numbers

Each pipeline step wrote an immutable output directory with a `success.json` receipt
recording input hashes, row counts, and parameters. The paper's reported numbers and the
published release come from these runs:

| result | run |
|---|---|
| matching completion run (431,778 pairs) | `match-expand-v3-run-v1` |
| accepted set (9,806 mappings; 9,449 released) | `match-expand-v3-paper-accepted-mappings-v3` |
| precision (590/600) | `match-expand-v3-evaluation-result-v1` |
| landmark error (0.91 px median) | `stage7_registration_landmark_analysis_v1` |
| projection and COCO labels | `stage8-paper-v3-d-v1-merge`, `stage8-paper-nominal-coco-v3-safe-v1` |
| label placement (276/300) | `stage8-paper-placement-check-addendum3-score-v1` |
| board transform check (254/300) | `stage8-paper-marker-everywhere-sample-v3-safe-v1` |
| component detection | `paper-downstream-score-v1` |
| release tables, photo URLs, upload | `release-hf-v3-tables-v1`, `release-hf-v3-photo-urls-p3`, `release-hf-v3-upload-final` |

## Tools and models

- **KiCad and pcb-rnd:** production normalization used `kicad-cli` 10.0.4 for Altium,
  Allegro, Eagle, and KiCad layouts (10.0.0 and 10.0.3 were probed only for import failures,
  and the Stage 8 marker-transform test pins a 10.0.3 AppImage); `pcb-rnd` converted pre-v6
  binary Eagle files.
- **Dense matchers:** LoMa-R from `github.com/davnords/LoMa` at `9105854` (4,096 keypoints,
  1,400 px longest side, feature cache `loma_r_910585_k4096_max1400_v1`) and RoMa v2 from
  `github.com/Parskatt/RoMaV2` at `95c9968` (checkpoint `romav2.0.1.pt`), with MAGSAC++
  homography estimation. Both are pinned in `matcher/pyproject.toml` and `matcher/uv.lock`.
- **Gemini 3.1 Flash-Lite (`gemini-3.1-flash-lite`):** Batch API for photo grouping and
  interactive calls for region checks, at temperature 0 with a JSON schema.
- **SAM 3.1 (`facebook/sam3.1`):** used for photo ranking.
- **LightlyTrain LT-DETR:** DINOv3 ConvNeXt-S backbone for the component detection
  experiment.
