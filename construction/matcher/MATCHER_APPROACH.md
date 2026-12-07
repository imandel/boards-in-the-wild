# Stage 6 matcher — final approach (as built)

**Status:** Canonical Stage 6 retrieval/registration/selection implementation per
[ADR 0016](../../docs/decisions/0016-stage6-matcher-promotion.md). All run outputs referenced
here remain experimental unless a separate release decision promotes them. Integration with
the Stage 5 photo plan (`photo_candidate_plan_v1`) is governed by
[ADR 0017](../../docs/decisions/0017-stage5-plan-stage6-matcher-integration.md), as
reconciled with the producer contract by
[ADR 0018](../../docs/decisions/0018-stage5-stage6-contract-reconciliation.md), and
specified in §21–§23 below.
**Date:** 2026-07-14
**Branch:** `experiment/stage4a-matcher-benchmark` (commit `989d546` at time of writing)

This document specifies the matcher as implemented and validated, superseding the earlier
`PLAN.md`.

---

## 1. Purpose and scope

Stage 6 takes a frozen manifest of CAD-side × photo candidate relations and produces, for
each board side, one of:

```text
accepted | uncertain | no_plausible_match
```

together with a homography (render → photo), a confidence tier, and a reason code. It does
**not** emit board-instance polygons, population verdicts, or component projections — those
are Stage 7 and Stage 8.

The matcher prioritizes side and revision identity over visual utility. A candidate is
accepted only when two independent dense matchers agree on the geometry; view directness
(head-on vs oblique) and photo utility (washed-out overlays) only rerank candidates that
pass the same identity criteria.

## 2. What is canonical vs. experimental

| aspect | status |
|---|---|
| Cascade code (`ecad_match_bench` package) | **canonical** (ADR 0016) |
| Format-specific render bank selection | **canonical** |
| Three-tier consensus gate (0.03 / 0.03–0.05 / >0.05) | **recommended policy** (frozen runs used 0.02) |
| LoMa-R k4096 cached features | **canonical baseline** |
| LoMa-R k2048 | validated cost-reduced alternative |
| All run outputs under `/data/ecad-corpus/runs/` | **experimental** (not released) |
| Board-instance region semantics | deferred to Stage 7 |
| Dense matcher fine-tuning | not justified; models frozen |

## 3. Pipeline overview

```text
frozen candidate manifest (CAD-side × photo pairs)
        │
        ▼
A. format-specific render bank
   KiCad → v3_mask_silk_edge_native ; Eagle → v3_base (+ clean-B alternate)
        │
        ▼
B. cached LoMa-R broad matching  ── content-addressed feature cache (k4096)
        │                          (one homography per pair, MAGSAC)
        ▼
C. quality-aware shortlist       ── keeps the generous candidate set that
        │                          feeds RoMa (≈99% weak-target recall)
        ▼
D. RoMa v2 q75 verification      ── dense correspondence + MAGSAC on shortlist
        │
        ▼
E. consensus + geometry gates    ── LoMa/RoMa corner agreement ≤ threshold
        │                          + area/in-frame/orientation gate
        ▼
F. joint F/B selection           ── suppress overlapping opposite-side masks
        │                          on the same photo
        ▼
G. directness + photo utility    ── rerank only within identity-equivalent set
        │
        ▼
accepted | uncertain | no_plausible_match
```

Stages F and G are post-identity: they never override a stronger identity hypothesis with a
weaker-but-prettier one.

## 4. Identity contract

- **Board-side group ID** `<board_group_id>:<F|B>` is the selection unit.
- **Pair ID** is deterministic from implementation version, reference subject, and render
  variant (content-addressed, not path-derived).
- **Location identity** derives from logical root + raw relative-path bytes (per the project
  identity contract); absolute paths never define identity.
- **Render identity** is the render content SHA-256. Multiple render hypotheses for the same
  CAD side × photo relation are collapsed to the strongest-consensus one before utility
  selection (see §10.3).
- **Legacy accepted matches are weak priors.** `legacy_accepted_target` and `legacy_score`
  are retained for calibration and diagnostics and never auto-accept a candidate.

## 5. Stage A — format-specific render bank

The render representation is chosen **per CAD format** because KiCad-native and Eagle-legacy
renders carry different identity content.

### KiCad-normalized boards: `v3_mask_silk_edge_native`

- Mask openings + silkscreen + native-width Edge.Cuts.
- Fab, drill, and copper clutter removed.
- Derived with KiCad 10.0.3 from the normalized `.kicad_pcb`; placed in the 1200×1200
  projection canvas used by the legacy pipeline.
- **Why:** On 637 held-out anchors, consensus rose 73.5% → **81.8%**, LoMa-within-2%-of-legacy
  66.4% → 73.5%, RoMa 67.2% → 71.0%, difficult-good 52.9% → 67.6%, recovery 27.3% → 63.6%.
  Calibration exact-side/revision negative consensus stayed 11.8%. Native Edge.Cuts alone was
  only modest; bold edges raised negative consensus; edge-only failed; retaining mask openings
  beat silk+edge.

### Eagle boards: `v3_base` (legacy custom render)

- The legacy Eagle custom render is the primary representation. It preserves identity-rich
  user artwork (bitmaps, custom layers, Eagle vector font) that the KiCad import path
  reproduces only approximately.
- **Why:** On 378 held-out anchors, `v3_base` consensus **85.2%** beat the coordinate-preserving
  native equivalents: `v3_eagle_base_edge_native` 83.3%, `v3_eagle_mask_silk_edge_native`
  54.5%. Difficult-good 75.0% (baseline and baseline+edge tied).

### Eagle clean-B alternate bank: `v3_eagle_mask_silk_edge_native`

- A corrected native Eagle render: parses the Eagle XML, remaps Milling→Dimension, maps custom
  front/back artwork into side silkscreen, imports a scratch-derived copy with KiCad 10.0.3,
  repairs importer `UNDEFINED` layers, mirrors B exactly once for physical bottom-view
  orientation, and crops all exported masks to the actual Edge.Cuts bounding box.
- **Role:** alternate **registration evidence** for B sides where the legacy render is
  corrupted (duplicated/mirrored artwork, displaced viewBox). It rescued 14–18 baseline
  abstentions. It is **not** a display replacement: it fills drill-hole interiors white.
- Held-out B anchor consensus 74.5% vs 78.6% baseline, so it does not replace baseline
  globally; it is merged as an alternate hypothesis and chosen only where its consensus wins.

### Render-bank merge

`merge_render_bank_hypotheses` combines the baseline render bank with the alternate bank,
ranking all hypotheses per side by cascade score. The alternate role is tagged
(`alternate_clean_eagle_back` or `user_supplied_external_candidate`) so downstream selection
knows its origin.

## 6. Stage B — cached LoMa-R broad matching

### Model

- **LoMa-R**, commit `9105854833f55d18194d0505d913f0a74b194ef0`.
- Detection: `detect_and_describe(image, keypoints)` with **k = 4096** (canonical);
  `k = 2048` is a validated cost-reduced alternative (see §15).
- Photo input: grayscale (`photo_gray`); render input: native render (`render_native`).
- Features cached content-addressedly by `(config_id, role, content_sha256)` where
  `config_id = loma-r-k{N}-max1400-render-native-photo-gray/v1`.

### Cache contract

- One feature file per asset (render or photo), keyed by content SHA-256 so identical content
  is never re-extracted.
- Roles: `render_native`, `photo_gray`. Asset IDs: `render:<sha256>`, `photo:<file_location_id>`.
- Stores keypoints, descriptors (bfloat16), and shape. Metadata records model commit and
  config id.
- Sharded by `hash(asset_id) % shard_count` for SLURM arrays; merged by
  `merge_loma_cached_shards`.
- Idempotent: a completed shard writes `success.json`; reruns are no-ops.

### Matching

- `loma_cached_match` loads cached features, runs MNN descriptor matching, and estimates the
  homography with **MAGSAC** (`cv2.USAC_MAGSAC`).
- Output per pair: status, homography, inlier count/ratio, source/target grid coverage,
  symmetric error median/p90, projected area ratio, in-frame fraction, orientation preserved.
- Failures are preserved with structured reason codes (e.g. `insufficient_correspondences`).
  Six exceptionally sparse photos failed feature extraction with `RuntimeError: selected index
  k out of range`, affecting 12 pair attempts — these are explicit, not silent drops.

### Frozen 760-board result

14,360 pairs → 8,736 succeeded, 5,624 structured failures. Runtime ≈ 2061 s across 4 GPU
shards.

## 7. Stage C — quality-aware shortlist

`set_level_shortlist` reduces the LoMa candidate set to a generous shortlist that preserves
recall for RoMa. The identity score **excludes target-grid coverage** (it would reward tight
cutouts) and combines:

- LoMa identity score (source coverage, inliers, symmetric error);
- media quality score;
- projected detail.

Selection reasons (union, per side): `complete_small_group`, `identity_top12`,
`inlier_top4`, `media_quality_top6`, `projected_detail_top3`.

### Frozen result

14,360 → 9,946 shortlisted (30.7% reduction), **99.0% weak-target shortlist recall**, 6.54
RoMa calls/side. Weak-target Recall@1/3/5/10 on the accepted cohort: 66.5 / 89.3 / 93.0 /
96.6 (k4096).

## 8. Stage D — RoMa v2 verification

### Model

- **RoMa v2**, commit `95c9968145c8906b7b59383258e9f73b02853d89`.
- Weights: `romav2.0.1.pt`, SHA-256
  `1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7`.
- Certainty quantile **q75** is the canonical estimate (q0 and q50 are also recorded).

### Matching

- `roma_shortlist_match` runs RoMa on each shortlisted pair, samples deterministic
  correspondences, and estimates q0/q50/q75 homographies with MAGSAC.
- Records the same geometry evidence as LoMa plus `loma_roma_corner_delta` (see §11).
- RoMa acts as a verifier on the shortlist rather than an initial ranker, so reducing
  LoMa keypoints does not propagate a rank-1 drop.

### Frozen result

9,946 RoMa executions, all succeeded (no matcher exceptions). Runtime ≈ 7616 s across 4 GPU
shards.

## 9. Stage E — consensus and geometry gates

`analyze_set_level_cascade` computes, per pair:

### Geometry gate

```text
geometry_gate = q75_status == "succeeded"
                and q75_projected_in_frame_fraction >= 0.5
                and 0.002 <= q75_projected_area_ratio <= 2
```

This rejects degenerate homographies (board shrunk to a sliver, flipped off-frame, or blown up
beyond plausibility) regardless of matcher agreement.

### Consensus

```text
consensus_within_2pct = loma_geometry_gate
                        and roma_geometry_gate
                        and loma_roma_corner_delta <= threshold
```

`loma_roma_corner_delta` is the **normalized corner delta**: the mean Euclidean distance
between the four render corners projected by the LoMa homography and by the RoMa q75
homography, divided by the photo diagonal (see §11). It measures independent matcher
agreement in photo coordinates, independent of any legacy reference.

### Cascade score (ranking)

```text
score = 10_000_000 if consensus else 0
      + 1_000_000 if geometry_gate else 0
      + joint_source_coverage * 10_000
      + log1p(q75_inliers) * 100
      + log1p(loma_inliers) * 50
      - min(q75_symmetric_error_median, 1000)
      + media_quality_score * 20
```

`joint_source_coverage = min(q75_source_grid_coverage, loma_source_grid_coverage)`. Consensus
dominates; geometry is the next tier; then coverage, inliers, error, and media quality.

### Threshold (calibrated)

The frozen runs use **0.02**. The calibration sweep (1090 known-correct positives, 53
reviewed wrong-side/revision negatives) showed:

| threshold | positive recall | negative leak |
|---|---:|---:|
| 0.02 | 76.2% | 7.5% |
| **0.03** | **78.7%** | **7.5%** |
| 0.05 | 81.0% | 9.4% |
| 0.10 | 83.6% | 20.8% |

**Recommended three-tier gate:** auto-accept ≤ 0.03; review 0.03–0.05; uncertain > 0.05. At
0.03, ~28 legacy-overlap near-miss sides recover (11 on legacy target, 17 alternates) with
zero added negative leak. Evidence: `threshold_calibration_v1/`.

## 10. Stage F+G — joint selection (`joint_side_selection`)

### 10.1 Cross-side mask-conflict suppression

For every board × exact-photo pair where both F and B have accepted hypotheses, project the
**convex hull of nonzero CAD render pixels** through each q75 homography into photo space. If
the two projected masks overlap by ≥ **0.30 intersection-over-smaller-mask**, the lower
identity-supported hypothesis is suppressed. Spatially distinct collage/multi-instance masks
remain allowed (zero overlap does not trigger suppression).

- Identity strength ordering: `(joint_source_coverage, log1p(min_inliers), -q75_symmetric_error, cascade_score)`.
- Suppressed pairs are recorded in `cross_side_conflicts.parquet` with the IoM, IoU, winner,
  and suppressed pair IDs.
- A side with no remaining accepted hypothesis after suppression becomes
  `cross_side_conflict_abstention` (not forced to a winner).

Frozen result: 42 cross-side conflicts, 42 suppressed pairs, 9 abstentions.

### 10.2 Render-hypothesis collapse

Before utility selection, multiple accepted render hypotheses for the **same CAD side ×
exact photo** are collapsed to the one with the tightest LoMa/RoMa corner delta (then coverage,
then inliers). This prevents a weaker clean-render homography from beating a stronger baseline
homography on the same relation (e.g. `nboard_1983...:B` retained `802-09.jpg` at 0.11% delta
instead of 1.97%).

### 10.3 Directness reranking (post-identity)

Among the identity-equivalent accepted set (after cross-side suppression and collapse),
directness reranks by **projective distortion** only within an identity margin:

- coverage within `0.125` of the best candidate's `joint_source_coverage`; **and**
- at least `0.35` of the best candidate's joint inlier support.

`projective_distortion` = max right-angle cosine error + log opposite-edge asymmetry of the
projected render corners (see §11). Lower is more head-on.

Frozen result: 205 sides reranked; 204 reduced distortion (median 0.0438 → 0.0190, mean
0.156 → 0.063).

### 10.4 Photo-utility (white-overlay deprioritization)

Within the identity-equivalent accepted set, a washed-out candidate is deprioritized when a
non-washed-out alternative exists. The board-region appearance is measured **inside the
projected CAD hull** (HSV):

- `photo_white_overlay_detected`: bright-low-saturation fraction ≥ **0.30** and mean
  saturation ≤ **0.20** and value std ≤ **0.20**.
- `photo_strong_white_overlay_detected`: fraction ≥ 0.75, saturation ≤ 0.12 (always
  deprioritized regardless of distortion cost).
- Broad detection (not strong) is only deprioritized if the most-direct non-overlay
  alternative costs ≤ **0.03** additional projective distortion — so a white-background
  product photo is never replaced by a much-more-oblique clear photo.

A relative-visibility-score approach was tested and intentionally superseded: bounded
inspection showed it could replace legitimate white-background products and assembly photos.
The conservative detector changes 5 selections in the final run (restoring, e.g.,
`grove-rgb_led_matrix_w-driver_photo_3.jpg` for `nboard_9de...:F`).

## 11. Geometry and metrics reference

### Normalized corner delta

```text
corners = [(0,0), (W,0), (W,H), (0,H)]  # render canvas size
cand_pts = perspectiveTransform(corners, candidate_H)
ref_pts  = perspectiveTransform(corners, reference_H)
delta = mean( ||cand_pts - ref_pts|| ) / hypot(target_w, target_h)
```

Used for `loma_roma_corner_delta` (candidate = LoMa H, reference = RoMa q75 H, target = photo)
and for legacy-H comparison (reference = legacy H).

### MAGSAC homography evidence (`geometry.py`)

- Estimator: `cv2.USAC_MAGSAC`.
- `source_grid_coverage` / `target_grid_coverage`: fraction of a regular grid on the
  source/target that lands inside the other image under the homography.
- `symmetric_error_median` / `_p90`: symmetric transfer error of inliers.
- `projected_area_ratio`: projected board area / photo area.
- `projected_in_frame_fraction`: clipped projected area / projected area.
- `orientation_preserved`: signed area > 0.

### Projective distortion

```text
projected = perspectiveTransform(render_corners, q75_H)
edge lengths L[i]; right-angle error = max |cos(edge_i · edge_{i+1}) / (|edge_i||edge_{i+1}|)|
opposite asymmetry = |log((L0+1)/(L2+1))| + |log((L1+1)/(L3+1))|
distortion = right_angle_error + opposite_asymmetry
```

## 12. Registration vs. display render

A hypothesis may use one render for **registration** (the homography that wins consensus) and
a different render for **display/projection** (what a human or annotator sees). The human
overlay records both:

- `registration_pair_id` / `registration_render_variant`: the pair whose homography is
  canonical.
- `display_pair_id` / `display_render_variant`: the render shown downstream.

130 Eagle hypotheses use the clean render for registration while displaying coordinate-aligned
legacy `v3_base`, preserving black drill-hole interiors with white outlines (e.g.
`nboard_ef4f...:B`). This separation must be preserved in any downstream projection/display.

## 13. Human decision overlay

Automatic output is produced without human input. A separate overlay
(`legacy_overlap_joint_human_overlay_v3`) applies frozen human decisions on top:

- **Human keep-legacy** (10 sides): when the automatic cascade abstains but the user judged the
  legacy target correct, the highest-legacy-score target is accepted with
  `decision_reason = human_keep_legacy_target`.
- Decisions are append-only, checksummed, and reference the frozen feedback files
  (`legacy_overlap_review_feedback_v1`, `legacy_overlap_review_feedback_v2`).
- The overlay never weakens the automatic consensus threshold; it only adds accepted sides
  explicitly marked as human-sourced.

Final counts: automatic 890 accepted / 555 uncertain / 75 no-plausible; with human overlay 898
/ 548 / 74.

## 14. Output semantics and reason codes

Per board side, `selection_status` ∈ {`accepted`, `uncertain`, `no_plausible_match`} with
`joint_selection_reason`:

| reason | meaning |
|---|---|
| `identity_leader_retained` | accepted; top identity candidate kept (no utility change) |
| `directness_reranked_within_identity_margin` | accepted; reranked for head-on view within identity equivalence |
| `white_overlay_deprioritized_within_identity_margin` | accepted; washed-out candidate dropped for a clear one |
| `cross_side_conflict_abstention` | uncertain; accepted F/B masks overlapped on one photo, weaker suppressed |
| `matcher_consensus_absent` | uncertain; geometry passed but no consensus within threshold |
| `geometry_absent` | no_plausible_match; no geometry-valid hypothesis |

Rejected/failed hypotheses remain queryable with structured reasons; nothing is silently
discarded.

Integrated Profile B also records a separate orchestration `window_status`; it never
overloads matcher identity status:

| window status | meaning |
|---|---|
| `primary_accepted` | a consensus-accepted PRIMARY candidate provisionally closes expansion |
| `queue_exhausted` | all ranked plan candidates executed |
| `exhausted_at_batch_cap` | configured cap reached with candidates remaining; **not** `no_plausible_match` |
| `no_candidates` | subject-table row has no candidate pairs |

If later joint F/B suppression removes the only accepted PRIMARY candidate, the side reopens
and advances unless its queue is exhausted or capped (ADR 0018 §1).

## 15. LoMa keypoint budget

| budget | Recall@1 | Recall@5 | Recall@10 | shortlist recall | median inliers | median sym. err. |
|---|---:|---:|---:|---:|---:|---:|
| k4096 (canonical) | 66.5% | 93.0% | 96.6% | 98.3% | 116 | 2.21 |
| k2048 (cost-reduced) | 62.7% | 93.8% | 96.2% | 98.3% | 95 | 2.13 |

k2048 is ~half the storage and extraction cost. The rank-1 drop (3.8pp) is **not propagated**
because RoMa verifies the shortlist, and shortlist recall is identical. Use k2048 for
scale-out; k4096 remains the canonical baseline. Evidence: `loma_k2048_vs_k4096_v1/`.

## 16. Models and reproducibility pins

| component | pin |
|---|---|
| LoMa-R | commit `9105854833f55d18194d0505d913f0a74b194ef0` |
| RoMa v2 | commit `95c9968145c8906b7b59383258e9f73b02853d89`; weights `romav2.0.1.pt` SHA-256 `1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7` |
| XFeat (baseline only) | commit `e92685f57f8318b18725c5c8c0bd28c7fe188d9a`; weights `xfeat.pt` |
| MINIMA (evaluated, not used) | commit `3bdd8735694896aed0d959db22c0ea1faf3a444c` |
| KiCad (render derivation) | 10.0.3 (baseline validated on 10.0.0) |
| Homography estimator | `cv2.USAC_MAGSAC` |
| Photo representation | grayscale (`photo_gray`) |
| Render canvas | 1200×1200, native v3 2D |

Every run manifest records its input checksums, model commits, weight checksums, tool
versions, shard structure, and `source_writes: false`. Outputs are atomically promoted with
`success.json`; reruns are verified no-ops.

## 17. How to run (canonical sequence)

```bash
# A. Build the format-specific render manifest (KiCad mask+silk+edge; Eagle v3_base)
python -m ecad_match_bench.winning_render_manifest --pairs <overlap_pairs> \
  --kicad-renders <kicad_recipe_renders> --eagle-renders <legacy_renders> \
  --output-dir <winning_manifest>

# (Eagle only) derive clean-B alternate bank
python -m ecad_match_bench.eagle_render_recipe --pairs <eagle_pairs> \
  --renders <renders.parquet> --kicad-cli kicad10-cli \
  --output-dir <eagle_clean_back_render_v2>

# B. Extract LoMa features (sharded; --keypoints 4096 canonical)
python -m ecad_match_bench.loma_feature_cache --pairs <winning_manifest>/pairs.parquet \
  --cache-root <feature_cache> --output-dir <features/shard_N> \
  --device cuda --shard-index N --shard-count 4 --keypoints 4096
python -m ecad_match_bench.merge_loma_cached_shards --shards <features/shard_*> \
  --output-dir <features/merged>

# B. Cached LoMa match
python -m ecad_match_bench.loma_cached_match --pairs <winning_manifest>/pairs.parquet \
  --feature-records <features/merged>/records.parquet --output-dir <loma> --device cuda

# C. Shortlist
python -m ecad_match_bench.set_level_shortlist --pairs <pairs> \
  --attempts <loma>/attempts.parquet --output-dir <shortlist>

# D. RoMa verification
python -m ecad_match_bench.roma_shortlist_match --shortlist <shortlist>/shortlist.parquet \
  --romav2-weights <romav2.0.1.pt> --output-dir <roma> --device cuda
python -m ecad_match_bench.merge_roma_shortlist_shards --shards <roma/shard_*> \
  --output-dir <roma/merged>

# (Optional) merge alternate render-bank hypotheses
python -m ecad_match_bench.merge_render_bank_hypotheses \
  --baseline-pairs <pairs> --baseline-rankings <cascade_rankings> \
  --alternate-pairs <alt_pairs> --alternate-attempts <alt_roma_attempts> \
  --output-dir <merge>

# E. Cascade rankings (consensus + geometry + score)
python -m ecad_match_bench.analyze_set_level_cascade --pairs <pairs> \
  --loma <loma>/attempts.parquet --roma <roma>/attempts.parquet \
  --target-recall <shortlist>/target_recall.parquet --output-dir <cascade>

# F+G. Joint selection (cross-side + directness + utility)
python -m ecad_match_bench.joint_side_selection --pairs <pairs> \
  --rankings <cascade>/rankings.parquet --output-dir <joint_selection>

# Galleries (read-only review)
python -m ecad_match_bench.render_joint_selection_gallery --pairs <pairs> \
  --original-selections <baseline_selections> --joint-selections <joint_selection>/selections.parquet \
  --output-dir <gallery>
```

All large outputs go under `/data/ecad-corpus/runs/` or `$TMPDIR`; nothing large is
written to `$HOME` or committed to Git. Legacy source roots are never written.

## 18. Negative results (evaluated and rejected)

| experiment | result | evidence |
|---|---|---|
| Fresh XFeat MNN as primary matcher | 39.6% geometry pass vs 96.2% dense; rejected | `registration_quality_v1` |
| MINIMA-RoMa as primary | weaker anchor regression (84.4%/71.9%); useful only as independent proposal source, not primary | `registration_quality_v1` |
| KiCad orthographic 3D render | did not replace native 2D | `kicad_3d_registration_pilot_v1` |
| Bold Edge.Cuts (`v3_base_edge_bold`) | raised negative consensus; not preferred | `render_recipe_benchmark_v1/analysis_v2` |
| Edge-only recipe | fails as primary representation | `render_recipe_benchmark_v1/analysis_v2` |
| Eagle native mask+silk+edge as primary | 54.5% vs 85.2% baseline; loses legacy artwork | `eagle_analysis_v3` |
| Faithful Eagle font/artwork renderer | typography is 0.6% median of board content; clean silk converted 0/39 sides across threshold; not worth building | `eagle_typography_diagnostic_v1` |
| Relative-visibility photo utility score | could replace legitimate white-background products; superseded by conservative detector | `legacy_overlap_joint_selection_v5` (superseded) |
| Dense matcher fine-tuning | unjustified; LoMa-R and RoMa v2 frozen | — |

## 19. Known limitations and open items

1. **Board-instance region semantics (Stage 7).** Cross-side collage and multi-instance photos
   are *suppressed*, not resolved into separate per-instance polygons. 9 sides are
   cross-side abstentions; 6 boards were flagged `cross_side_conflict_or_multi_instance_photo`.
2. **Candidate-photo coverage.** 514 of 1520 sides have no plausible hypothesis (232 Eagle,
   282 KiCad). Inspected cases are missing photos, bare-vs-populated gaps, revision mismatch,
   or unusable photos — Stage 5 / acquisition work, not matcher R&D. The three user-supplied
   external photos all became instant 0.1–0.2% consensus matches.
3. **No exact corner ground truth.** Evaluation relies on weak legacy anchors, independent
   matcher consensus, challenge cases, negatives, and synthetic geometry.
4. **Legacy disagreement is not ground-truth error.** 210 accepted alternates on target sides
   and 30 no-target accepts are review opportunities, not automatic improvements.
5. **`/data` is near full (~178 GB free).** Feature caches and dense maps must stay
   bounded; k2048 is available for scale-out.
6. **Threshold application.** The 0.03 auto-accept gate is recommended but not yet applied to
   a canonical output run; frozen runs use 0.02.
7. **Migration to `src/ecad_corpus/`.** The package lives under `experiments/` and is
   intentionally separate from the portable core. A future refactor must preserve contracts
   without changing output identity (not authorized by ADR 0016).

## 20. Evidence index

All paths under `/data/ecad-corpus/runs/` unless noted.

| artifact | path |
|---|---|
| Registration quality report | `registration_quality_v1/final_report_v2/` |
| KiCad render recipe analysis | `render_recipe_benchmark_v1/analysis_v2/` |
| KiCad render recipe gallery | `render_recipe_benchmark_v1/gallery_v3/` |
| Eagle render recipe analysis | `render_recipe_benchmark_v1/eagle_analysis_v3/` |
| Winning render manifest | `set_level_matching_benchmark_v1/manifest_legacy_overlap_winning_recipes_v1/` |
| LoMa features (frozen overlap) | `set_level_matching_benchmark_v1/loma_overlap_winning_features_v1/` |
| LoMa merged attempts | `set_level_matching_benchmark_v1/loma_overlap_winning_v1/merged/` |
| Shortlist | `set_level_matching_benchmark_v1/loma_overlap_winning_shortlist_v1/` |
| RoMa merged attempts | `set_level_matching_benchmark_v1/roma_overlap_winning_v1/merged/` |
| Final joint selection | `set_level_matching_benchmark_v1/legacy_overlap_joint_selection_v8/` |
| Human overlay | `set_level_matching_benchmark_v1/legacy_overlap_joint_human_overlay_v3/` |
| Render-bank merge (with external candidates) | `set_level_matching_benchmark_v1/legacy_overlap_render_bank_merge_v2/` |
| Threshold calibration | `set_level_matching_benchmark_v1/threshold_calibration_v1/` |
| LoMa k2048 vs k4096 | `set_level_matching_benchmark_v1/loma_k2048_vs_k4096_v1/` |
| Typography diagnostic | `set_level_matching_benchmark_v1/eagle_typography_diagnostic_v1/` |
| Eagle photo audit gallery | `set_level_matching_benchmark_v1/eagle_renderer_photo_audit_v2/gallery_v2/` |
| Final decision gallery | `set_level_matching_benchmark_v1/legacy_overlap_joint_gallery_v4/` |
| Feedback v2 report | `set_level_matching_benchmark_v1/legacy_overlap_feedback_v2_report_v3/` |
| Review feedback (frozen) | `set_level_matching_benchmark_v1/legacy_overlap_review_feedback_v1/`, `..._v2/` |
| User-supplied candidate snapshot | `set_level_matching_benchmark_v1/user_supplied_candidate_augmentation_v2/` |

Served galleries (tailnet, node-dependent): `http://gpu-node-a:8993/legacy_overlap_joint_gallery_v4/`
and `http://gpu-node-a:8993/eagle_renderer_photo_audit_v2/gallery_v2/`.

---

## 21. Input manifest schema (`pairs.parquet`)

One row per CAD-side × render-variant × photo candidate. Columns marked **R** are required
by code; **N** are nullable; **E** are evidence/priors carried through to outputs.

### Identity and grouping

| column | req | consumed by | semantics |
|---|---|---|---|
| `pair_id` | R | every stage | unique, deterministic, content-addressed (see below); never path-derived |
| `board_group_id` | R | joint F/B selection | board grouping key (`nboard_…`); defaults to `normalized_board_id` unless a revision-grouping table merges boards |
| `board_side_group_id` | R | shortlist, cascade, selection | `f"{board_group_id}:{side}"` — the selection unit |
| `normalized_board_id` | R | render derivation, audits | normalized board artifact ID |
| `side` | R | joint F/B selection | `F` or `B` |
| `design_id`, `cad_asset_id` | E | provenance | source design/asset crosswalk |
| `canonical_format` | E | render-bank policy, analysis | `kicad_pcb` / `eagle_brd` — drives per-format recipe choice |

### Render inputs

| column | req | consumed by | semantics |
|---|---|---|---|
| `render_variant` | R | render collapse, reports | recipe name (`v3_base`, `v3_mask_silk_edge_native`, …) |
| `render_path` | R | LoMa/RoMa, hulls, distortion, galleries | path to the render PNG in the winning bank |
| `render_sha256` | R | feature-cache identity | render content hash; feature asset ID is `render:<sha256>` (falls back to path hash when empty — avoid) |
| `normalized_board_path` | N | Eagle recipe derivation only | exact manifested CAD file |
| `source_pair_id`, `source_render_variant`, `render_origin` | E | provenance | lineage when a pair was derived from another pair (alternate banks) |

### Photo inputs

| column | req | consumed by | semantics |
|---|---|---|---|
| `photo_file_location_id` | R | feature cache (`photo:<id>`), preflight, joint selection | snapshot-scoped location identity |
| `photo_path` | R | decode, preflight, `media_quality_score_v1` | absolute path at runtime (never identity) |
| `catalog_size_bytes` | R | **preflight stat check**, media score | must equal `os.lstat` size or the pair fails preflight |
| `catalog_mtime_ns` | R | **preflight stat check** | must equal lstat mtime_ns |
| `catalog_content_sha256` | N | feature-cache identity evidence | raw-content hash; null until first substantive read. **Never** substitute a resized/JPEG hash (e.g. the plan's 768 px hash) |
| `source_snapshot_id`, `logical_root_id`, `relative_path`, `path_bytes_b64` | R/N | provenance, lexical containment | manifest-bound access contract fields (`path_bytes_b64` nullable) |
| `photo_file_id_legacy` | E | legacy crosswalk | historical file ID if any |

### Evidence and priors (never auto-accept)

| column | req | semantics |
|---|---|---|
| `legacy_accepted_target` | R (bool) | weak legacy positive; drives Recall@K reporting and calibration only |
| `legacy_score`, `legacy_score_tier` | N/E | legacy matcher score and tier label |
| `reviewed_task`, `review_label` | E | imported human observations with task semantics |
| `selection_strata` | E | cohort stratum label |
| `prefilter_policy_reason`, `edge_family`, `provenance_strength` | E | candidate-edge provenance descriptors |

### Plan scheduling and route evidence

| column | req | semantics |
|---|---|---|
| `plan_version` | R | frozen producer namespace (`photo_candidate_plan_v1`); provenance, not pair identity |
| `example_id` | R | Stage 5 observation join ID |
| `candidate_rank`, `matcher_batch_index` | R | strict per-subject scheduling order; carried into every attempt |
| `predicted_route`, `predicted_label` | R | producer observations; never matcher truth |
| `sam_max_score`, `sam_instance_count` | R | utility/instance evidence, not a registration gate |
| `top_boxes_xyxy_normalized`, `top_box_scores` | R | possibly empty EXIF-transposed fractional SAM hints; ignored by whole-image matching |
| `content_media_sha256_768` | R | request-JPEG identity only; never raw-content or raw-feature-cache identity |
| `content_design_count`, `design_promiscuous_3plus` | R | cross-design duplicate evidence and utility demotion |
| `source_dataset`, `source_format` | E | producer provenance; `source_format` is not the normalized/render format |

The input/run manifest—not every pair row—requires the full plan parquet SHA-256 and plan
config fingerprint. Every attempt copies `candidate_rank`, `matcher_batch_index`, and route so
batch metrics never require a mutable side join.

### ID construction

```text
board_side_group_id = f"{board_group_id}:{side}"
pair_id             = "<namespace>_" + sha256("\0".join(scope fields))[:24]
```

Every manifest builder uses its own namespace prefix (`winning_recipe_pair_`,
`eagle_clean_pair_`, `user_candidate_pair_`, …) with a documented scope-field recipe. For
plan-derived pairs ADR 0018 §5 supersedes the initial ADR 0017 recipe:

```text
plan_pair_ + sha256(
  plan-pair-v2\0normalized_board_id\0side\0render_variant\0
  registration_render_sha256\0photo_file_location_id
)[:24]
```

The builder version and registration-render content participate in identity; paths and plan
storage/checksum do not. The plan checksum remains run provenance.

### `media_quality_score`

- **v1 (legacy heuristic, reproduction only):**
  `log1p(catalog_size_bytes)` `+6` if `/_product_images/` in path, `+4` for
  `feature|product|hero` in filename, `+2` for `front|back|top|bottom`, `−5` for
  `schematic|diagram|hookup_guide`. Used by all frozen runs; weight ×20 in the cascade
  score; drives the `media_quality_top6` shortlist rule.
- **v2 (integrated runs, ADR 0017 §3):**
  `log1p(catalog_size_bytes) + 6·[route==PRIMARY] + 4·sam_max_score − 5·design_promiscuous_3plus`.
  Initial calibration mirroring the v1 scale; must be validated on the photo-ranking
  600-group benchmark before the first canonical full-corpus run. Utility is always
  post-identity. The producer contract's "unchanged" statement applies to frozen-run
  reproduction; ADR 0017/0018 govern integrated calibration. Implement both versions and
  fingerprint the benchmark-selected winner.

## 22. Stage 5 plan crosswalk (`photo_candidate_plan_v1` → pairs)

Plan interface: `photo_candidate_plan.parquet` (143,364 rows, SHA-256
`3d7eb577a18151cd505f23d514b8eba702215e529928c38afa6f0df665b30ae1`) +
`candidate_plan_subjects.parquet` (27,352 subjects, SHA-256
`01fea9ea4b9c57b7877136d0c795f98a175bd8fed792ee589d55c865ff2ab09f`). See the
photo-ranking branch's `experiments/photo_ranking/README.md` and producer-side
`INTEGRATION_CONTRACT.md` at commit `2888939`. The five named plan artifacts were verified
and atomically materialized at
`/data/ecad-corpus/artifacts/photo_candidate_plan_v1/`; `materialization.json` records
the producer commit, config fingerprint, source-file sizes, and SHA-256 checksums. Integrated
runs consume that immutable mirror, not the loose worktree copy.

### Column mapping

| plan column | pairs column | rule |
|---|---|---|
| `normalized_board_id` | `normalized_board_id`, `board_group_id` | direct; `board_group_id := normalized_board_id` absent a grouping table |
| `side` | `side` (+ `board_side_group_id`) | direct |
| `design_id` | `design_id` | direct |
| `file_location_id` | `photo_file_location_id` | direct |
| `source_photo_path` | `photo_path` | direct |
| `legacy_file_id` | `photo_file_id_legacy` | direct |
| `snapshot_id` | `source_snapshot_id` | direct |
| `logical_root_id`, `relative_path` | same | direct |
| `catalog_size_bytes`, `catalog_mtime_ns` | same | direct (preflight depends on exactness) |
| `content_media_sha256_768` | — | carried as its own column; **never** into `catalog_content_sha256` (768 px JPEG hash ≠ raw content hash) |
| `predicted_route`, `predicted_label` | carried verbatim | routing/stop-predicate + output semantics (ADR 0017 §2) |
| `sam_max_score`, `sam_instance_count` | carried verbatim | `media_quality_score_v2` input; instance evidence for Stage 7 |
| `design_promiscuous_3plus`, `content_design_count` | carried verbatim | utility demotion input |
| `candidate_rank`, `matcher_batch_index` | carried verbatim | Profile B window scheduling |
| subject `render_path`/`render_sha256` | — | **not** the matcher render (it is the legacy base render); see below |

Legacy evidence is derived matcher-side by joining `legacy_file_id` plus subject-side context
to accepted legacy tables. Carry the target flag, score/tier, relation provenance, and
cross-design warning as weak observations only. Where no relation joins, fill
`legacy_accepted_target=false`, `legacy_score=null`, and
`legacy_score_tier="plan_candidate"`. Constant fills remain:
`selection_strata="photo_candidate_plan_v1"`,
`prefilter_policy_reason="photo_candidate_plan_v1:"+predicted_route`, and
`edge_family="design_scoped_candidate"`.

### Render mapping

The matcher render comes from the winning bank (§5), keyed by
`(normalized_board_id, side, canonical_format)`:

- **Eagle:** `v3_base` normally coincides with the plan subject's base render, but the matcher
  winning-render manifest independently preflights and fingerprints it; the plan fingerprint
  is not a substitute. Clean-B is derived only as a rescue pass for failed B sides.
- **KiCad:** requires `v3_mask_silk_edge_native` derivation, corpus-wide for subjects outside
  the frozen 760-board cohort. Inputs: the normalized `.kicad_pcb`, the legacy
  `renders_v0` row (for `render_meta_path` — the 1200×1200 projection/crop metadata), and
  KiCad 10.0.3. The derivation is checkpointed/resumable (`--resume-staging`) and had zero
  failures on 792 frozen-cohort sides; corpus-wide cost is unmeasured (CPU-bound,
  SLURM-batchable).

The plan lacks CAD content/location identity. Join frozen `renders_v0/renders.parquet` on
`(normalized_board_id, side, render_variant='base', success=true)`, then normalization/catalog
tables, to recover `cad_asset_id`, content/location evidence, and the exact normalized-board
path without discovery. Separately join the Stage 1 catalog on `file_location_id` for
lossless photo path evidence (`path_bytes_b64` where needed).

### Consumption profiles

Profile A remains frozen-set reproduction. Profile B separates **incremental execution** from
**cumulative selection**:

1. batch `k` gets an immutable attempt namespace containing only newly scheduled rows and
   recording plan hash/config, `k`, and the unresolved-subject fingerprint;
2. cumulative selection consumes the deterministic union of attempts from batches `1..k`,
   so render collapse, joint F/B, directness, and utility never see batch `k` in isolation;
3. ranks execute in order per subject; work inside one batch may run in parallel;
4. PRIMARY consensus provisionally stops a side; FALLBACK/DEFERRED acceptances do not;
5. joint F/B runs when both sides provisionally stabilize and reopens a side if suppression
   removes its only PRIMARY acceptance;
6. queue exhaustion and the default five-batch cap remain distinct window outcomes.

Full semantics are in ADR 0018 §1–§2. The matcher records clean DEFERRED registrations but
flags them review-only. It never asserts population; only `accepted × PRIMARY` is forwarded
to Stage 7 verification.

### SAM coordinate frame and integration preflight

SAM boxes are fractional `[x1,y1,x2,y2]` in the producer's aspect-preserving,
`ImageOps.exif_transpose` frame. Current whole-image LoMa/RoMa ignores them. A crop/attention
variant must reproduce that orientation or explicitly transform boxes and output homographies;
raw `cv2.imread` coordinates are not assumed compatible. Boxes are hints, not instance
polygons.

Before the first integrated GPU run: verify plan hashes/config; reconcile all 27,352 plan
subjects against the winning render bank in both directions; run lexical/type/stat preflight
for every in-scope exact photo; preserve drift failures; report request-JPEG duplicate groups
without treating them as raw-content duplicates; and load the 120-subject
`matcher_feed_review_v2` labels as the clean evaluation seed. Report comparisons to first
consensus-accepted PRIMARY registration at batch 1, batches 1–2, and final exhaustion/cap.
Only Stage 7 may later call a relation validated-populated.

The first real reconciliation is frozen at
`stage5_stage6_integration_v1/subject_preflight_v2/`. It verified 71,682 unique plan photos
against the accepted catalog and current exact stats (zero drift), hash-verified all 8,944
already-ready registration renders, and joined all 120 evaluation decisions. Of 12,938
candidate-bearing subjects, 5,624 are render-ready (4,842 Eagle + 782 existing KiCad) and
7,314 KiCad sides require derivation. Those blocked sides account for 37,446 pairs; 105,918
pairs are already render-ready. The complete deterministic translator
(`ecad_match_bench.photo_plan_pairs`) deliberately refuses to write a partial manifest until
that KiCad bank exists. It defaults the eventual integrated manifest to LoMa k4096.

```bash
# Reconciliation/preflight (exact paths abbreviated; see run summary for all checksums)
python -m ecad_match_bench.photo_plan_preflight \
  --plan <photo_candidate_plan.parquet> --subjects <candidate_plan_subjects.parquet> \
  --artifact-manifest <artifact_manifest.json> --renders <renders_v0.parquet> \
  --existing-winning-pairs <winning_pairs.parquet> \
  --catalog legacy_hw=<records.parquet> --catalog legacy_oshwa=<records.parquet> \
  --root legacy_hw=<root> --root legacy_oshwa=<root> \
  --evaluation-rows <review_rows.parquet> --evaluation-decisions <decisions.parquet> \
  --output-dir <subject_preflight>

# Fails closed until every candidate-bearing subject has a winning registration render
python -m ecad_match_bench.photo_plan_pairs \
  --plan <photo_candidate_plan.parquet> --artifact-manifest <artifact_manifest.json> \
  --preflight-dir <subject_preflight> --legacy-accepted <accepted.parquet> \
  --output-dir <plan_pairs_v2>
```

## 23. Unit costs and scale estimates

Measured on one RTX A5000 (24 GB), NFS-resident inputs; wall-clock per unit from frozen run
summaries (`runtime_seconds_sum ÷ units`):

| operation | measured | context |
|---|---:|---|
| LoMa feature extraction (k2048) | 0.22 s/asset | 4,767 assets / 1,031 s, accepted cohort |
| LoMa feature extraction (k4096) | ~0.2–0.4 s/asset | same order; not separately isolated |
| Cached LoMa match | 0.035–0.14 s/pair | 8,012 pairs / 283 s (k2048, accepted) … 14,360 pairs / 2,061 GPU-s (k4096, winning) |
| RoMa v2 q75 verification | 0.77 s/pair | 9,946 pairs / 7,616 GPU-s |
| Shortlist pressure | 6.5 RoMa calls/side | 31–35% pair reduction, ≈99% weak-target recall |
| Eagle recipe derivation | ≈1–2 s/board side | 364 sides, KiCad CLI import+SVG, CPU |

Full-corpus Profile B ballparks (measured plan universe: 71,682 unique candidate photos;
12,938 subjects with candidates; 52,814 batch-1 candidate rows; 143,364 total):

| step | estimate |
|---|---|
| Photo feature extraction (one-time, location-cached) | 71,682 × 0.22 s ≈ **4.4 GPU-h** (k2048); roughly ×1.5–2 for canonical k4096 |
| LoMa over batch-1–2 windows | ≈60–70 k pairs ≈ **1–3 GPU-h** |
| RoMa over shortlists | ≈6.5 × 12,938 ≈ 84 k pairs ≈ **18 GPU-h** |
| KiCad corpus-wide recipe derivation | CPU-bound, unmeasured; SLURM-batchable, resumable |

These are rough planning estimates; k2048 features and window caps are the main
cost levers, and `/data` headroom (~178 GB) bounds cache growth.
