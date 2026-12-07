# Construction code (dataset v1.0.0)

This directory contains the code that produced [Boards in the Wild
v1.0.0](https://huggingface.co/datasets/imandel/boards-in-the-wild), copied from the commits
used for the release (see [PROVENANCE.md](PROVENANCE.md)).

The code is preserved as a record of what ran rather than packaged as a reusable pipeline.
Building the corpus required a SLURM cluster running KiCad 10 for normalization, A6000,
A5000, and RTX 3090 GPUs for LoMa-R and RoMa v2, and the Gemini API for photo grouping and
region checks. Directory layout, run identifiers, and receipt formats are unchanged; cluster
paths and host names were replaced with placeholders (`/data/ecad-corpus-runs`,
`/opt/ecad-corpus`, `cpu-node-a`, etc.).

## Packages

| directory | package | contents |
|---|---|---|
| `ecad-corpus/` | `ecad_corpus` | catalog import, KiCad normalization, Stage 8 projection and COCO export, release helpers, and unit tests on a synthetic fixture |
| `matcher/` | `ecad_match_bench` | registration renders, candidate pairs, LoMa-R and RoMa v2 matching, acceptance, region check, precision and landmark evaluations, and matcher benchmarks |
| `photo-ranking/` | `photo_ranking` | Gemini photo groups (Appendix C) and SAM 3.1 photo ranking |
| `stage8-paper/` | scripts | Stage 8 drivers for the v3 table, label placement check, and board transform check |
| `downstream-detection/` | scripts | LT-DETR component detection experiment from "Training on the Corpus Labels" |
| `release-hf/` | scripts | Hugging Face tables, labels, photo URL verification, mirror staging, and upload |
| `workflows/slurm/` | drivers | SLURM scripts for normalization and the v3 matching completion run |

Each Python package carries its own `pyproject.toml` and `uv.lock`. Scripts for the paper's
figures and tables live in [`../paper_figures/`](../paper_figures/).

## Paper sections and their code

| paper section | code |
|---|---|
| Sources and Provenance; Appendix A | `ecad-corpus/src/ecad_corpus/catalog/`, `sources/` import the crawled catalogs (the crawlers themselves are not included; see below) |
| Designs: normalization to KiCad | `ecad_corpus/normalize/` (KiCad 10 importers, `pcbrnd.py` for pre-v6 binary Eagle, recovery `composition.py`); `workflows/slurm/normalization/` |
| Designs: registration renders | `matcher/src/ecad_match_bench/unified_subject_snapshot.py`, `unified_render_bank.py` (`mask_silk_edge_boardfit_v1`), `winning_render_manifest.py`, `eagle_render_recipe.py`, `eagle_set_level_render_bank.py` |
| Candidate Pairs | `photo-ranking/src/photo_ranking/build_photo_candidate_plan.py`; `matcher/.../unified_photo_plan.py`, `photo_plan_preflight.py`, `photo_plan_pairs.py`, `unified_pair_manifest.py` |
| Acceptance: photo groups; Appendix C | `photo_ranking/gemini_semantic_batch.py`, `collect_gemini_semantic_batch.py`, `evaluate_gemini_semantic_prompts.py`, `evaluate_frozen_vlm_holdout.py` |
| Registration: LoMa-R and RoMa v2 agreement at 2% | `matcher/.../loma_feature_cache.py`, `loma_cached_match.py`, `set_level_shortlist.py`, `roma_shortlist_match.py`, `analyze_set_level_cascade.py`, `geometry.py`; completion run in `expand_v3_census.py`, `expand_v3_plan.py`, `expand_v3_waves.py`, and `workflows/slurm/match-expand-v3/` |
| Acceptance: weaker side, regions, conflicts, region check, near-duplicates; Appendix D | `joint_side_selection.py`, `expand_v3_l2.py`, `expand_v3_region_media.py`, `expand_v3_region_check.py`, `expand_v3_accept.py`, `expand_v3_freeze.py`, `expand_v3_exif.py` |
| Appendix B: Matchers and Thresholds | `real_registration_experiment.py`, `analyze_real_registration.py`, `analyze_matcher_consensus.py`, `cached_xfeat_experiment.py`, `expand_v3_calibration.py`, `expand_v3_stratified.py` |
| Projected Label Schema (COCO) | `ecad_corpus/stage8/` (`geometry.py`, `marker_transform.py`, `pipeline.py`, `nominal_coco.py`, `public_labels.py`); drivers in `stage8-paper/` (`run_v3.md` documents the v3 run) |
| Precision (600 mappings) | `expand_v3_cohort.py`, `expand_v3_eval_analysis.py` |
| Geometric Accuracy | `stage7_landmark_annotation.py`, `stage7_landmark_repeat.py`, `stage7_landmark_analysis.py`; transform check in `stage8-paper/marker_everywhere.py` |
| Label Placement | `stage8-paper/human_check.py`, `human_check_protocol_v1.json` |
| Training on the Corpus Labels | `downstream-detection/` |
| Compute; construction flow figure | `../paper_figures/src/ecad_paper_figures/v3_compute.py`, `compute_table.py`, `prisma_counts.py`, `v3_counts.py` |
| Ethics, Licensing, and Release | `release-hf/` (`build_tables.py`, `build_labels.py`, `photo_urls_v3.py`, `stage_mirror.py`, `rights.py`, `check_release.py`, `upload_hf.py`) |

`ecad_match_bench` is included whole because production modules import helpers from the
benchmark modules, and those benchmarks (along with the gallery and review-media helpers)
back Appendix B.

### Two matching runs

The 562,362 matched pairs come from two runs of the same matchers. The first production run
attempted 130,584 pairs under a windowed early-exit schedule. The completion run
(`match-expand-v3`) attempted the remaining 431,778 executable pairs while reusing the first
run's attempts as frozen inputs, and acceptance then ran once across both.

## Running the unit tests

The unit tests run locally without a cluster, GPU, KiCad installation, or network access:

```bash
cd construction/ecad-corpus && uv sync --all-groups
uv run --with pytest python -m pytest tests            # 317 pass; 3 skip without KiCad

cd ../matcher && uv sync --group dev
PYTHONPATH=src:../ecad-corpus/src uv run --with opencv-python-headless --with cairosvg \
  python -m pytest tests                                # 103 pass

cd ../photo-ranking && uv sync
PYTHONPATH=src uv run --with pytest python -m pytest tests   # 11 pass
```

One test
(`tests/stage8/test_geometry_transforms.py::test_kicad_rotation_uses_opposite_sign_for_asymmetric_front_and_back_pads`)
fails under current pytest because `pytest.approx` rejects nested tuples. It failed the same
way in the development repository and does not affect the projection code.

Running the matching stages requires a CUDA GPU, the model dependency groups
(`uv sync --group loma --group romav2 --group xfeat`, which pin LoMa and RoMa v2 to the
exact upstream commits), the RoMa v2 checkpoint (`romav2.0.1.pt`), and the inputs listed in
`matcher/src/ecad_match_bench/expand_v3_inputs.py`. Put `../ecad-corpus/src` on `PYTHONPATH`
since `ecad_match_bench` imports `ecad_corpus`. The Gemini steps require an API key and
incur API charges.

## Not included

- **Source collectors.** The 25 sources were crawled by a separate project prior to this
  codebase; `ecad_corpus` imports those catalogs. Every source record, URL, and hash is
  published in the dataset (`source_records`, `cad_files`, `photos`).
- Review and adjudication web servers, tunnels, and their deployment scripts.
- Unrelated experiments from the development repository that the paper does not report.
- Non-openly-licensed photographs and CAD files. Fetch and verify them locally with
  `python -m boards_in_the_wild.rehydrate`.
