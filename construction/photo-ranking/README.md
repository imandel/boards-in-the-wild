# Stage 4A — Photo routing and candidate ordering

**Status:** frozen for matcher consumption (2026-07-14).
**Decision record:** [`docs/decisions/0020-stage4a-photo-routing.md`](../../docs/decisions/0020-stage4a-photo-routing.md).
**Progress log:** [`docs/PROGRESS.md`](../../docs/PROGRESS.md).
**Matcher integration contract:** [`INTEGRATION_CONTRACT.md`](INTEGRATION_CONTRACT.md) —
schemas, identity joins, render-bank ownership, SAM box coordinate frame, batch
orchestration/stopping rules, and change control for the Stage 6 matcher worktree.

This document is the reproducible final-state specification for the whole-image VLM
semantic router, the SAM 3.1 ranking signal, the design-promiscuity demotion, and the
frozen `photo_candidate_plan_v1` that the geometric matcher consumes. The frozen prompt,
schema, generation config, ranking key, artifact checksums, and evaluation evidence are
all stated here so the matcher stage and any future rerun do not depend on reading the
analysis scripts.

---

## 1. What this stage produces

This stage orders candidate photographs for CAD-to-photo geometric matching without
removing any photo from the corpus. For every render/match subject
`(normalized_board_id, side)` with a successful base render, it writes a ranked candidate
list grouped into matcher batches of eight:

```text
manifested photo (79,144)
   │
   ├── Gemini 3.1 Flash-Lite whole-image semantics ──► predicted_label, predicted_route
   │        (PRIMARY / FALLBACK / DEFERRED)
   │
   ├── SAM 3.1 `electronics board` detection ─────────► sam_max_score, top boxes/masks
   │
   └── content design-multiplicity ───────────────────► design_promiscuous_3plus flag
                          │
                          ▼
   per subject, rank candidates by
   (route_order, design_promiscuous_3plus, -sam_max_score, file_location_id)
                          │
                          ▼
   photo_candidate_plan_v1.parquet  ◄── single frozen interface to the matcher
```

The matcher reads the plan and runs geometric registration (XFeat / RoMaV2 / LoMa) in
batches of eight, expanding adaptively until a valid populated registration is found or
the queue is exhausted.

---

## 2. Frozen Gemini prompt (verbatim)

**Model:** `gemini-3.1-flash-lite` (Google AI direct, Tier 2 Postpay Batch API).

**System instruction:**

```
You classify whole images before expensive PCB CAD-to-photo matching. Report only directly visible evidence. Do not infer hidden electronics. Distinguish physical optical photographs from renders, ECAD layouts, diagrams, documents, and unrelated products. Return only the requested JSON.
```

**Shared definitions (`COMMON`), prepended to every variant:**

```
Classify the entire image using these definitions:
- A populated physical board is an optical photograph where a PCB substrate is directly visible and component bodies or connectors are visibly attached or soldered to that substrate.
- Partial includes a visible physical PCB with some attached parts despite crop or occlusion.
- A sparse backside is a visible physical reverse side with solder joints or distinctive attached backside features. A visible side containing only mask, copper, silkscreen, pads, holes, vias, or empty footprints is bare even if the hidden front may be populated.
- Render/ECAD includes realistic renders, pinout graphics, board diagrams, screenshots, and flat layouts. A photograph of a screen or printed diagram does not make the depicted PCB physical.
- Robots, enclosures, instruments, cables, components, and electronic products do not contain a visible PCB unless contiguous board-substrate pixels can actually be seen.
- Blurriness and crop affect registration_usability but do not change physical population when attached parts remain visible.
- Count spatially distinct populated physical PCB instances as zero, one, or multiple. Front and back boards shown together are multiple instances.
- A mixed image has populated physical PCB evidence plus a bare physical or rendered/ECAD board elsewhere.
```

**Frozen production variant `visible_substrate_v2` (the chosen prompt):**

```
<COMMON>

Apply this checklist before answering:
1. Identify the image medium.
2. Locate directly visible contiguous PCB substrate, ignoring probable hidden electronics.
3. Decide physical versus rendered/drawn from texture, lighting, perspective, vector colors, symbols, and labels.
4. Decide population only from parts visibly attached to the board surface.
5. Count distinct populated physical instances and separately report bare and rendered evidence.
If no PCB substrate or useful board depiction is visible, all three board-presence fields must be no.
```

Two non-production variants exist for comparison only: `compact_facts_v1` (COMMON +
"return the visible facts, use uncertain rather than guessing") and `cost_sensitive_v3`
(COMMON + the cost/error guidance paragraph). Only `visible_substrate_v2` was run at full
corpus scale.

---

## 3. Response schema (verbatim, JSON Schema)

```json
{
  "type": "object",
  "properties": {
    "image_kind": {
      "type": "string",
      "enum": [
        "physical_photo", "render_or_pinout", "ecad_layout_or_diagram",
        "document_or_screenshot", "inspection_image", "unrelated",
        "mixed", "uncertain"
      ]
    },
    "visible_populated_physical_board": { "type": "string", "enum": ["yes", "no", "uncertain"] },
    "visible_populated_board_count": { "type": "string", "enum": ["zero", "one", "multiple", "uncertain"] },
    "visible_bare_sparse_physical_board": { "type": "string", "enum": ["yes", "no", "uncertain"] },
    "visible_render_ecad_board": { "type": "string", "enum": ["yes", "no", "uncertain"] },
    "registration_usability": { "type": "string", "enum": ["likely", "possible", "unlikely", "uncertain"] },
    "reason": { "type": "string" }
  },
  "required": [
    "image_kind", "visible_populated_physical_board", "visible_populated_board_count",
    "visible_bare_sparse_physical_board", "visible_render_ecad_board",
    "registration_usability", "reason"
  ]
}
```

Seven fields: one `image_kind`, three board-presence booleans, a populated-board count,
a separate `registration_usability`, and a free-text `reason`. `additionalProperties` is
**not** set — including it was rejected by the Batch API (preserved as failed smoke test
`v2`). `response_json_schema` is **not** used — it was silently ignored (preserved as
failed smoke test `v1`); the working key is `response_schema` / `responseSchema`.

---

## 4. Generation configuration

Interactive evaluation (`types.GenerateContentConfig`):

```python
system_instruction = SYSTEM
temperature = 0
max_output_tokens = 400
response_mime_type = "application/json"
response_schema = SCHEMA              # without additionalProperties
media_resolution = MEDIA_RESOLUTION_MEDIUM
```

Production Batch JSONL (`generationConfig` per request, camelCase):

```json
"generationConfig": {
  "temperature": 0,
  "maxOutputTokens": 400,
  "responseMimeType": "application/json",
  "responseSchema": <SCHEMA>,
  "mediaResolution": "MEDIA_RESOLUTION_MEDIUM"
},
"systemInstruction": { "parts": [{ "text": <SYSTEM> }] }
```

**Input encoding:** each photo is opened manifest-bound (lexical containment + regular-file
+ catalog size/mtime fingerprint check), EXIF-rotated, converted to RGB, LANCZOS
thumbnail to max 768 px, and saved as JPEG quality 90, optimized. The 768 px JPEG is the
deterministic request content; its SHA-256 is `content_media_sha256_768` / the Batch
`request_media_sha256`, used for content identity and deduplication evidence.

---

## 5. Route policy (label → route)

Interpreted in code by `predicted_label` then `predicted_route`:

```python
def predicted_label(value):
    populated = value["visible_populated_physical_board"]
    count     = value["visible_populated_board_count"]
    bare      = value["visible_bare_sparse_physical_board"]
    render    = value["visible_render_ecad_board"]
    usability = value["registration_usability"]
    if populated == "yes" and usability == "unlikely":
        return "populated_physical_unmatchable"          # DEFERRED
    if populated == "yes" and (bare == "yes" or render == "yes"):
        return "mixed_populated_and_nonprimary"          # PRIMARY
    if populated == "yes" and count == "multiple":
        return "multiple_populated_matchable"            # PRIMARY
    if populated == "yes":
        return "single_populated_matchable"              # PRIMARY
    if bare == "yes":
        return "bare_sparse_physical_only"               # FALLBACK
    if render == "yes":
        return "render_ecad_only"                        # FALLBACK
    if "uncertain" in {populated, bare, render}:
        return "unclear"                                 # FALLBACK
    return "no_useful_visible_board"                     # DEFERRED
```

| Route | Labels | Matcher meaning |
|---|---|---|
| **PRIMARY** | `single_populated_matchable`, `multiple_populated_matchable`, `mixed_populated_and_nonprimary` | First matcher queue |
| **FALLBACK** | `bare_sparse_physical_only`, `render_ecad_only`, `unclear` | Registration-only / recoverable geometry; cannot finish a populated annotation |
| **DEFERRED** | `populated_physical_unmatchable`, `no_useful_visible_board` | Kept queryable; not in primary queue |

`registration_usability == "unlikely"` demotes a populated board to
`populated_physical_unmatchable` (DEFERRED) — semantic presence is separate from matcher
usability. VLM `multiple_boards`/count evidence is **not** trusted for final multiplicity
(it over-predicts); the matcher and instance review settle that.

---

## 6. Ranking key and batching

Within each subject `(normalized_board_id, side)`, the candidate photo pool is the
design-scoped set: every manifested photo whose `legacy_design_ids` includes the
render's `design_id`. Candidates are ordered by the frozen deterministic key:

```text
(route_order, design_promiscuous_3plus, -sam_max_score, file_location_id)
```

- `route_order`: PRIMARY = 0, FALLBACK = 1, DEFERRED = 2.
- `design_promiscuous_3plus`: `1` if the photo's 768 px content appears under ≥3 distinct
  designs (seeed shared-gallery contamination), else `0`. Promiscuous content is demoted
  **within** its route, never removed.
- `-sam_max_score`: descending SAM 3.1 `electronics board` max score.
- `file_location_id`: deterministic stable tie-break.

Matcher batch index: `(candidate_rank - 1) // 8 + 1`. Batches of eight are a scheduling
unit independent of any specific matcher's GPU batch size.

**SAM box coordinate frame:** `top_boxes_xyxy_normalized` are fractional `[x1,y1,x2,y2]`
relative to the **EXIF-transposed** image (producer: `ImageOps.exif_transpose(...)` then
aspect-preserving thumbnail to max edge 1600). They are valid for any aspect-preserving
load of the EXIF-transposed image; consumers whose loaders ignore EXIF orientation (e.g.
default `cv2.imread`) must transpose first or transform coordinates. Boxes are hints
only — they may merge, miss, or mislocate boards. See `INTEGRATION_CONTRACT.md` §6.

---

## 7. Canonical artifacts and checksums

All paths relative to the worktree root
`/opt/ecad-corpus`.

| Artifact | Path | Rows | SHA-256 |
|---|---|---:|---|
| **Candidate plan (matcher interface)** | `.photo_candidate_plan_v1/photo_candidate_plan.parquet` | 143,364 | `3d7eb577a18151cd505f23d514b8eba702215e529928c38afa6f0df665b30ae1` |
| Plan subjects | `.photo_candidate_plan_v1/candidate_plan_subjects.parquet` | 27,352 | `01fea9ea4b9c57b7877136d0c795f98a175bd8fed792ee589d55c865ff2ab09f` |
| Gemini semantic observations | `.gemini31_semantic_full_v1/collection/gemini_semantic_observations.parquet` | 79,144 | `047793173b54f69a09586b357c0ab1548d5faa9406c37a1fb61611b04dfff53d` |
| SAM 3.1 photo observations | `.sam3_1_full_v1/merged_v1/sam3_photo_observations.parquet` | 79,144 | `e19b34dd6c48753645d847b3ccab09620ce3ae0a10c6d4014abe5b3ec29606ae` |
| Content design-multiplicity | `.content_design_multiplicity_v1/content_design_multiplicity.parquet` | 79,144 | `9f33c966fe4b3f76241d67924456ad801c2e58ad341d011ddfeb774fa30f3bb8` |
| Gemini submission manifest | `.gemini31_semantic_full_v1/input_manifest.parquet` | 79,144 | `1a9b3005c3025f19050e47af732b114fc34126b34fb0bfca62cc91f9d97afd42` |
| Renders input (legacy) | `/data/bombolini/.../tables/renders_v0/renders.parquet` | 112,480 | `38d55e5165305540ed0302231e9faa4af7834094e757b266761aa09c260b009b` |

Plan config fingerprint: `ed812bf9110cd41ce178117550029a12e71077189c57c7685dafd0beff5fc9f7`.
Plan idempotency confirmed (identical rebuild bytes). Each artifact dir also contains
`artifact_manifest.json`, `summary.json`, and `success.json` with full input/output
checksums.

**Render caveat:** the subjects table's `render_path`/`render_sha256` reference the legacy
`renders_v0` **`base`** variant. They define subject identity and serve display/reference
use only. Registration must use the matcher's ADR 0016 format-specific render bank
(KiCad `v3_mask_silk_edge_native`; Eagle `v3_base` + clean-B alternate) — see
`INTEGRATION_CONTRACT.md` §5.

**Human review decisions** (append-only, on shared storage, not in the worktree):
`/data/ecad-corpus/reviews/{whole_image_route_holdout_v1,matcher_feed_review_v2,...}/decisions/`.

---

## 8. Plan coverage

| Metric | Count |
|---|---:|
| Render subjects (base, successful) | 27,352 |
| Subjects with ≥1 candidate | 12,938 |
| Subjects with no candidates (CAD-only, preserved) | 14,414 |
| Subjects with a PRIMARY candidate | 10,786 |
| Candidate rows total | 143,364 |
| Candidates in batch 1 (ranks 1–8) | 52,814 |
| Subjects needing batch 2+ | 2,934 |
| Subjects needing batch 3+ | 1,692 |
| Promiscuous (demoted) candidate rows | 31,232 |
| Max candidates per subject | 3,190 |

Candidate-row route split: 71,972 PRIMARY / 35,970 FALLBACK / 35,422 DEFERRED.

---

## 9. Evaluation evidence

### 9a. Independent 160-image holdout (prompt selection)

Source/format-balanced and SAM/legacy-stratified; excludes 1,758 previously
human-observed locations. Holdout labels: 61 PRIMARY, 57 FALLBACK, 42 DEFERRED.
480/480 direct calls succeeded (3 prompts × 160 images, zero errors).

| Prompt | Route acc | PRIMARY prec | PRIMARY rec | PRIMARY→DEFERRED | Proj. Batch cost |
|---|---:|---:|---:|---:|---:|
| `compact_facts_v1` | 70.6% | 86.0% | 80.3% | 2 | $15.53 |
| **`visible_substrate_v2`** | **72.5%** | **89.1%** | 80.3% | **1** | $16.58 |
| `cost_sensitive_v3` | 71.9% | 82.0% | 82.0% | 1 | $16.26 |

For `visible_substrate_v2`: 49/61 PRIMARY stayed PRIMARY, 11 moved to recoverable
FALLBACK, 1 moved to DEFERRED — so 98.4% of labeled PRIMARY evidence stayed in an active
matcher route. The single PRIMARY→DEFERRED is a narrow photographed front panel with no
visibly identifiable PCB substrate; all three prompts independently deferred it, so the
human/model discrepancy is preserved rather than silently rewritten. This is a
challenge-balanced set, not a corpus-prevalence estimate.

#### Frozen production Batch recheck

The exact 79,144-row production Batch observation table was joined back to all 160
independent labels with zero missing/error rows. It reached 71.25% route accuracy,
83.05% PRIMARY precision, 80.33% PRIMARY recall, and 63.13% exact semantic-label
accuracy. Only 1/61 human-PRIMARY images went to DEFERRED; 60/61 (98.36%) remained in
an active PRIMARY/FALLBACK matcher route. Production Batch and direct
`visible_substrate_v2` calls disagreed on six routes: Batch corrected one direct error
and introduced three relative to the human route labels. This small service-mode drift
reinforces treating routes as scheduling hints rather than ground truth. The checksum-bound report is
`/data/ecad-corpus/runs/photo_vlm_evaluation_v1/production_batch_holdout_v1/`.

#### Offline route-policy exploration (not promoted)

No-inference exploration on a disjoint 120-image development set selected
`promote_bare_sam_0.05`: route VLM `bare_sparse_physical_only` observations to PRIMARY
only when SAM max score is at least 0.05. On the frozen 160-image test it changed route
accuracy 71.25%→73.13%, PRIMARY recall 80.33%→90.16%, PRIMARY precision
83.05%→80.88%, and left active-route recall unchanged at 98.36%. Applied corpus-wide,
it changes 2,591 photo routes and promotes 10,230 candidate edges; 754/23,980 candidate-
bearing subjects change top-8 membership and 212 gain their first PRIMARY candidate.

This alternate is **not promoted**. Its lower PRIMARY precision could cause false early
stops before Stage 7 can reject a bare board, and the current v1 matcher does not yet
feed Stage 7 verdicts back into window expansion. DEFERRED SAM rescue and low-SAM
PRIMARY demotion did not improve development PRIMARY recall. Retain baseline routing
until matcher evidence and Stage 7 population verification permit end-to-end measurement.
Evidence: `/data/ecad-corpus/runs/photo_vlm_tuning_v1/route_policy_v1/`.

### 9b. Bounded DSPy/GEPA optimization (not promoted)

Gemini 3.1 Flash-Lite student + Gemini 3.5 Flash reflection, `auto=light`, 79/41 split,
$0.721. Internal validation: route accuracy unchanged (63.4%), PRIMARY precision up
(66.7%→75.0%) but recall down (55.6%→50.0%). Not a meaningful improvement; not promoted.

### 9c. Full Gemini 3.1 Flash-Lite Batch run

8 file-input shards (≤10,000 rows each, ≤922 MB, within the 2 GB per-file and Tier-2
enqueued-token limits). All 8 succeeded; zero request/parsing/schema/key errors.

| Route | Images | | Label | Images |
|---|---:|---|---|---:|
| PRIMARY | 39,257 | | single matchable | 33,679 |
| FALLBACK | 19,932 | | multiple matchable | 4,051 |
| DEFERRED | 19,955 | | mixed populated+nonprimary | 1,527 |
| | | | populated unmatchable | 887 |
| | | | bare/sparse | 3,704 |
| | | | render/ECAD | 16,228 |
| | | | no-useful-board | 19,068 |

Estimated Batch cost: **$16.5347**. Raw Batch JSONL (79.5 MB) preserved under
`.gemini31_semantic_full_v1/collection/raw/`.

### 9d. SAM 3.1 ranking signal

Representative 600-group benchmark, accepted-reference Recall@K with the
`electronics board` max score: @1 52.8% / @3 73.2% / @5 79.8% / @8 86.0% / @16 95.5% —
materially better than Grounding-DINO (80.8% / 92.3%) and SigLIP. Full run: 79,144 photos,
52,372 with a proposal at 0.01, 26,772 none; max-score median 0.220, p90 0.776; 6.22
GPU-hours; cross-run validation passed (zero proposal-presence flips, max score
difference 0.0146). See `SAM3_1_EXPERIMENT_REPORT.md`.

### 9e. Design-promiscuity demotion (seeed shared gallery)

The legacy seeed scraper saved identical site-wide marketing images into many products'
`product_gallery/` folders. The same 768 px content appears under up to **156 distinct
designs**; 2,548 unique contents appear under ≥3 designs, covering 17,287 file locations.
Demoting promiscuous content within each route improved the 600-group accepted-reference
distribution:

| First-accepted bucket | Before demotion | After demotion |
|---|---:|---:|
| Ranks 1–8 | 526 | **567** |
| Ranks 9–16 | 41 | **12** |
| Ranks 17–24 | 18 | **11** |
| Later / missing | 15 | **10** |

### 9f. Matcher-feed design review (120 subjects)

Human review of CAD render + ranked candidates, oversampling scheduling failures:
68 first-valid in ranks 1–8, 39 in 9–16, 0 in 17–24, 7 no-valid-populated-candidate,
6 unclear, **0 crosswalk-wrong**. Confirmed batches of 8 + one expansion covers nearly
all groups. Also confirmed 42/629 (6.7%) legacy accepted references are cross-design
(render paired with a different design's photo), so legacy references are not clean
populated truth.

---

## 10. Known limitations and caveats

- **VLM outputs are routing hints, not ground truth.** `multiple_boards` over-predicts; `populated`
  vs `bare` vs `render` is right-directionally but not per-image truth. The matcher and
  instance review make final decisions.
- **`populated_physical_unmatchable` is under-detected.** The model labeled 887
  corpus-wide as this subtype, and 0/15 holdout unmatchable rows were caught as that
  exact label (it routes them elsewhere, mostly render/bare/no-board). Raw semantic
  facts and downstream route policy must stay separate; usability is a separate field.
- **Promiscuous content stays recoverable but late.** Adaptive expansion must not
  terminate solely on route order, or a real photo for one of a shared gallery's designs
  could be missed.
- **Holdout is challenge-balanced, not prevalence.** Route counts in §9a/§9c are not
  production prevalence estimates.
- **Legacy accepted references are noisy.** Do not use them as clean positive truth for
  matcher benchmarking; use fresh human-labeled groups.
- **Deferred tunables** (not part of this frozen plan): stopping criteria, SAM-crop
  variants, render-conditioned within-PRIMARY re-ranking, near-duplicate sibling
  scheduling. Revisit only with matcher cost data.
- **Preserved invalid namespaces:** SAM 3.1 dual-neck `v1`, `matcher_feed_review_v1`
  (numeric hotkeys collided with the review client's reserved media-pane keys), and Batch
  smoke `v1`/`v2` (failed schema configs) are kept on disk for provenance.

---

## 11. Reproduction

Environment: `uv` workspace under `experiments/photo_ranking/`. Gemini key in
`/opt/ecad-corpus/.env` (never log it).

```bash
# 1. Full Gemini 3.1 Flash-Lite Batch (submitted via SLURM, default_partition, --requeue)
sbatch workflows/slurm/gemini31_semantic_batch.sub
# 2. Collect + merge + validate the Batch results (idempotent)
PYTHONPATH=src uv run python -m photo_ranking.collect_gemini_semantic_batch \
  --run .gemini31_semantic_full_v1
# 3. Content design-multiplicity evidence
PYTHONPATH=src uv run python -m photo_ranking.build_content_design_multiplicity \
  --sam .sam3_1_full_v1/merged_v1/sam3_photo_observations.parquet \
  --gemini .gemini31_semantic_full_v1/collection/gemini_semantic_observations.parquet \
  --out .content_design_multiplicity_v1
# 4. Freeze the candidate plan (idempotent)
PYTHONPATH=src uv run python -m photo_ranking.build_photo_candidate_plan \
  --sam .sam3_1_full_v1/merged_v1/sam3_photo_observations.parquet \
  --gemini .gemini31_semantic_full_v1/collection/gemini_semantic_observations.parquet \
  --multiplicity .content_design_multiplicity_v1/content_design_multiplicity.parquet \
  --renders /data/bombolini/benchmarks/datasets/oshwa/unified_corpus_v1/tables/renders_v0/renders.parquet \
  --out .photo_candidate_plan_v1
```

Each builder refuses to overwrite an existing output namespace (use a new `v2`), writes
to a `.partial` dir, and atomically promotes with `success.json` + `artifact_manifest.json`.

---

## 12. Source file index

| File | Role |
|---|---|
| `src/photo_ranking/evaluate_gemini_semantic_prompts.py` | Frozen prompt/schema/config + label/route policy + prompt bake-off harness |
| `src/photo_ranking/evaluate_frozen_vlm_holdout.py` | Offline checksum-bound production Batch evaluation on human holdout labels |
| `src/photo_ranking/explore_route_policy.py` | Dev-selected no-inference route ablations plus full-plan scheduling impact |
| `src/photo_ranking/gemini_semantic_batch.py` | Build + submit the full file-input Batch run (8 shards) |
| `src/photo_ranking/collect_gemini_semantic_batch.py` | Download/parse/merge/validate Batch results (idempotent) |
| `src/photo_ranking/build_content_design_multiplicity.py` | Per-photo design-promiscuity evidence |
| `src/photo_ranking/build_photo_candidate_plan.py` | Freeze the matcher interface (idempotent) |
| `src/photo_ranking/build_whole_image_holdout_review.py` | 160-image diverse holdout review builder |
| `src/photo_ranking/compact_whole_image_holdout.py` | Compact holdout decisions → immutable labels |
| `src/photo_ranking/build_matcher_feed_review.py` | 120-subject CAD-grouped matcher-feed gallery |
| `src/photo_ranking/merge_sam3_full.py` / `validate_sam3_full.py` | SAM 3.1 merge + cross-run validation |
| `src/photo_ranking/optimize_semantic_prompt_dspy.py` | Bounded GEPA optimization (not promoted) |
| `workflows/slurm/gemini31_semantic_batch.sub` | SLURM submission for the full Batch |
| `SAM3_1_EXPERIMENT_REPORT.md` | SAM 3.1 ranking experiment writeup |
| `VLM_REFRESH_COST_ESTIMATE.md` | Cost model + holdout/GEPA/batch history |
| `INSTANCE_BENCHMARK_REPORT.md` | Mixed-instance proposal/instance evaluation |

The frozen prompt text, schema, and config live in code (`evaluate_gemini_semantic_prompts.py`)
and are quoted verbatim in §2–§4 above so they are reproducible without reading code.
