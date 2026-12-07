# Integration contract — `photo_candidate_plan_v1` → Stage 6 matcher

**Status:** frozen contract for consuming `photo_candidate_plan_v1` from the matcher
worktree (2026-07-14).
**Audience:** `experiment/stage4a-matcher-benchmark`
(`~/ecad-corpus-worktrees/stage4a-matcher-benchmark`), whose as-built cascade is specified
in its `experiments/stage4a_matcher_benchmark/MATCHER_APPROACH.md` and ADR 0016.
**Producer-side spec:** [`README.md`](README.md) (§2–§6) and
[ADR 0020](../../docs/decisions/0020-stage4a-photo-routing.md).

This document specifies the interface for consuming `photo_candidate_plan_v1` from the
matcher package: schemas, identity joins, render-bank ownership, the SAM box coordinate
frame, batch orchestration and stopping rules, preflight checks, and change control.

---

## 1. Division of responsibility

| Concern | Owner | Authority |
|---|---|---|
| Which photos are candidates for a board side, in what order, in which batch | **photo-ranking (this plan)** | `photo_candidate_plan.parquet` |
| Which render representation registration runs against | **matcher** | ADR 0016 format-specific render bank (KiCad `v3_mask_silk_edge_native`; Eagle `v3_base` + clean-B alternate) |
| Registration, consensus, acceptance, side selection | **matcher** | LoMa-R → shortlist → RoMa v2 → consensus/geometry gates → joint selection |
| Population/instance verdicts, component projection | **neither** | Stage 7 / Stage 8 |
| Deleting photos from the corpus | none | ADR 0020 (routing only; photos are not removed) |

The plan is *scheduling and routing evidence*. The matcher's identity decision
(`accepted | uncertain | no_plausible_match`) is never pre-empted by a plan route, and a
plan route is never overridden by the matcher — they are recorded as separate evidence.

---

## 2. Canonical artifacts

Physical location (photo-ranking worktree, untracked; backed-up NFS `$HOME`):

```text
/opt/ecad-corpus/.photo_candidate_plan_v1/
  photo_candidate_plan.parquet        143,364 rows
  candidate_plan_subjects.parquet      27,352 rows
  summary.json  artifact_manifest.json  success.json
```

| File | SHA-256 |
|---|---|
| `photo_candidate_plan.parquet` | `3d7eb577a18151cd505f23d514b8eba702215e529928c38afa6f0df665b30ae1` |
| `candidate_plan_subjects.parquet` | `01fea9ea4b9c57b7877136d0c795f98a175bd8fed792ee589d55c865ff2ab09f` |

Config fingerprint: `ed812bf9110cd41ce178117550029a12e71077189c57c7685dafd0beff5fc9f7`.

**Consumption rule:** verify the SHA-256 of the plan parquet before every matcher run and
record it (plus the config fingerprint) in the run manifest. If the plan is mirrored to
`/data/ecad-corpus/artifacts/` for durability, the mirror is authoritative only if
its hash equals the value above; note `/data` free space is limited (~178 GB at the
time of writing), and the plan tables total <25 MB, so mirroring the tables (not media)
is cheap.

```python
import hashlib
expected = "3d7eb577a18151cd505f23d514b8eba702215e529928c38afa6f0df665b30ae1"
assert hashlib.sha256(open(PLAN, "rb").read()).hexdigest() == expected
```

Upstream inputs (already checksummed inside `artifact_manifest.json`): SAM observations
`e19b34dd…`, Gemini observations `04779317…`, multiplicity `9f33c966…`, legacy
`renders_v0/renders.parquet` `38d55e51…`.

---

## 3. Column schemas (exact, from the frozen parquet)

### 3.1 `photo_candidate_plan.parquet` — one row per (subject × candidate photo)

| Column | Type | Semantics |
|---|---|---|
| `normalized_board_id` | string | Legacy normalized board ID (`nboard_…`). Subject key part 1. |
| `side` | string | `F` or `B`. Subject key part 2. |
| `design_id` | string | The render's design (`hw_corpus:…` / `oshwa_github:…`). Pool scope: the photo's `legacy_design_ids` contains this design. |
| `candidate_rank` | int64 | 1-based, dense, unique per subject; the frozen ordering. |
| `matcher_batch_index` | int64 | `(candidate_rank - 1) // 8 + 1`. Scheduling unit only. |
| `example_id` | string | Photo-ranking row ID (`photo_assessment_…`). Joins SAM/Gemini observation tables. |
| `file_location_id` | string | **Canonical photo identity** (Stage 1 location ID). Matches the matcher's `photo:<file_location_id>` asset-ID convention. |
| `predicted_route` | string | `PRIMARY` / `FALLBACK` / `DEFERRED` (ADR 0020 semantics; see §7 stopping rules). |
| `predicted_label` | string | One of the seven route-aligned labels (README §5). |
| `sam_max_score` | double | SAM 3.1 `electronics board` max score; `0.0` means no proposal at the 0.01 threshold (an observation, not a rejection). |
| `sam_instance_count` | int64 | Number of SAM proposals persisted (0–10). |
| `top_boxes_xyxy_normalized` | list<list<double>> | 0–2 boxes, each `[x1,y1,x2,y2]` fractional. **Coordinate frame defined in §6.** |
| `top_box_scores` | list<double> | Scores aligned with the boxes. |
| `content_media_sha256_768` | string | SHA-256 of the deterministic 768 px request JPEG; content identity for exact-duplicate detection across paths. |
| `content_design_count` | int64 | Number of distinct designs this exact content appears under. |
| `design_promiscuous_3plus` | bool | `content_design_count >= 3`; demoted in ranking, never excluded. |
| `source_dataset` | string | `hw_corpus` / `oshwa_github`. |
| `source_format` | string | `eagle` / `kicad` / `hw_altium` / `hw_allegro`. |
| `snapshot_id` | string | `legacy_import_2026_07`. |
| `logical_root_id` | string | `legacy_hw` / `legacy_oshwa`. |
| `relative_path` | string | Path relative to the logical root. |
| `source_photo_path` | string | Absolute path (= root + relative path; validated lexically). |
| `catalog_size_bytes` | int64 | Stage 1 catalog size fingerprint. |
| `catalog_mtime_ns` | int64 | Stage 1 catalog mtime fingerprint. |
| `legacy_file_id` | string | Legacy photo `file_…` ID. Joins **legacy** evidence tables (e.g. `candidate_groups.photo_file_id`, legacy match plans, `legacy_accepted_target` derivation). |

**Manifest-bound read rule (ADR 0008):** before opening `source_photo_path`, verify
`source_photo_path == root(logical_root_id) / relative_path`, `S_ISREG`, `st_size ==
catalog_size_bytes`, and `st_mtime_ns == catalog_mtime_ns`. A mismatch is recorded as a structured
drift failure row rather than searching for a replacement.

### 3.2 `candidate_plan_subjects.parquet` — one row per subject, including empty ones

| Column | Type | Semantics |
|---|---|---|
| `normalized_board_id`, `side`, `design_id` | string | As above. All 27,352 base-render subjects appear, even with zero candidates. |
| `candidate_count` | int64 | Pool size (0 for 14,414 CAD-only subjects). |
| `batch_count` | int64 | `ceil(candidate_count / 8)`. |
| `status` | string | `has_candidates` / `no_candidates`. |
| `route_primary` / `route_fallback` / `route_deferred` | int64 | Per-route candidate counts. |
| `has_primary_candidate` | bool | Convenience flag (10,786 true). |
| `render_path` | string | Legacy `renders_v0` **`base`-variant** render. **Subject identity + display/reference only — see §5.** |
| `render_size_bytes` / `render_sha256` | int64 / string | Fingerprint of that base render (verify before display use). |

---

## 4. Identity joins

### 4.1 Subject join (plan ↔ matcher)

```text
plan (normalized_board_id, side)  ==  matcher board_side_group_id "<normalized_board_id>:<F|B>"
```

The matcher's selection unit (`board_group_id` = `normalized_board_id`,
`board_side_group_id` = `f"{normalized_board_id}:{side}"`) is directly constructible from
plan columns. Side vocabulary is identical (`F`/`B`).

### 4.2 Photo join

- Current pipeline evidence (SAM, Gemini, multiplicity): join on `file_location_id` or
  `example_id`.
- Legacy evidence (`legacy_accepted_target`, `legacy_score`, legacy overlay labels):
  join on `legacy_file_id`. **The plan intentionally does not carry legacy
  accepted/score columns** — the matcher already treats them as weak priors, and 42/629
  legacy accepted references are cross-design (see §9); derive them matcher-side from
  the legacy tables and never auto-accept.

### 4.3 CAD content addressing (known gap)

The plan identifies the CAD side only by `normalized_board_id`; it does **not** carry
`cad_content_sha256`, `normalized_board_row_id`, `cad_asset_id`, or legacy `file_id`.
When content addressing is needed (matcher pair IDs, dedup), recover those by joining
`renders_v0/renders.parquet` on `(normalized_board_id, side, render_variant='base',
success=true)` — that table (SHA `38d55e51…`) is exactly the subject source the plan was
built from, so the join is total for plan subjects. If matcher-side experience shows
this join is needed routinely, request `photo_candidate_plan_v2` with the columns
carried through (a new namespace + fingerprint, per change control §11).

---

## 5. Render-bank ownership (do not register against plan renders)

The plan's `render_path`/`render_sha256` reference the legacy `renders_v0` **`base`**
variant. Their roles are: (a) defining which `(normalized_board_id, side)` subjects
exist, and (b) a display/reference image for galleries and reviews.

**They are not the registration representation.** Registration must use the matcher's
ADR 0016 format-specific render bank:

| CAD format | Registration render | Source |
|---|---|---|
| KiCad-normalized | `v3_mask_silk_edge_native` | Derived with KiCad 10.0.3 (matcher-owned; **not** in `renders_v0`) |
| Eagle | `v3_base` legacy custom render (+ `v3_eagle_mask_silk_edge_native` clean-B alternate hypothesis) | Legacy artifacts / matcher-owned derivation |

Even where an Eagle `v3_base` file coincides with the plan's `base` render path, the
matcher's `winning_render_manifest` re-fingerprints its own render inputs; the plan's
render fingerprint is not a substitute. The registration-vs-display split
(`registration_pair_id` / `display_pair_id`, MATCHER_APPROACH §12) is matcher-internal
and unaffected by this plan.

Registering KiCad subjects against the plan's `base` render would discard the measured
73.5% → 81.8% consensus gain and should be avoided.

---

## 6. SAM region hints — coordinate frame

`top_boxes_xyxy_normalized` values are fractional `[x1, y1, x2, y2]` in `[0, 1]`,
normalized by the inference image dimensions, where the inference image was produced as:

```python
image = ImageOps.exif_transpose(PIL.Image.open(path)).convert("RGB")
image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)   # aspect-preserving
```

Because the resize is aspect-preserving, the fractional coordinates are valid for **any
aspect-preserving load of the EXIF-transposed image** — multiply by your loaded width and
height. Two hazards:

1. **EXIF orientation.** If the matcher's photo loader does not apply EXIF transposition
   (e.g. raw `cv2.imread`), boxes for EXIF-rotated photos will be wrong. Either apply
   the same transposition or transform coordinates. (`cv2.imread` ignores EXIF by
   default; PIL + `exif_transpose` matches the producer.)
2. **Hints only.** Boxes may merge multiple boards, cover the wrong object, or miss real
   boards (26,772 photos have zero proposals). They are optional crop/attention variants
   for registration experiments, never a substitute for whole-image matching, and never
   a board-instance polygon (Stage 7).

Only the top two boxes are carried in the plan. All persisted proposals (up to 10, plus
mask-area statistics and `original_width/height`, `inference_width/height`) are in the
SAM observations table (`.sam3_1_full_v1/merged_v1/`, join on `example_id`).

---

## 7. Batch orchestration and stopping contract

The matcher cascade runs *fixed frozen manifests*; adaptivity is an orchestration loop
**owned by the matcher side**, defined here:

1. **Batch k manifest.** For every unresolved subject, select plan rows with
   `matcher_batch_index == k`, build matcher pairs (§8), and run the full cascade
   (LoMa → shortlist → RoMa → consensus → joint selection) on that frozen manifest.
   Each batch run is its own immutable output namespace whose manifest records the plan
   SHA-256, config fingerprint, `k`, and the unresolved-subject set fingerprint.
2. **Resolution rules per side (ADR 0020 semantics):**
   - `accepted` on a **PRIMARY**-route photo → side resolved for populated-annotation
     purposes. Stop expanding.
   - `accepted` on a **FALLBACK**-route photo → record the identity/geometry evidence
     (it is valuable: it can pin side/revision), but the side is **not** closed for
     populated annotation. Continue expansion while PRIMARY candidates remain in later
     batches; whether to continue into FALLBACK/DEFERRED-only batches is a bounded
     matcher-side config, not a plan decision.
   - `uncertain` / `no_plausible_match` → side unresolved; continue to batch k+1 until
     the queue is exhausted or a configured batch cap is reached.
   - Routes guide scheduling rather than gating results: a DEFERRED-route photo that reaches execution and
     registers cleanly is a legitimate result and should be recorded normally.
3. **Batch boundaries are scheduling, not GPU batching.** The matcher may parallelize
   arbitrarily within a batch manifest; it must not pull rank-17 work before rank-9 work
   for the same subject across namespaces (that would corrupt
   comparisons-to-first-success metrics).
4. **Promiscuity caveat.** Demoted (`design_promiscuous_3plus`) photos concentrate in
   late batches. A batch cap silently below a subject's `batch_count` must be recorded
   as `exhausted_at_batch_cap` (a structured reason), not as `no_plausible_match`.
5. **Zero-candidate subjects** (14,414) never produce pairs; report them as
   `no_candidates` from the subjects table so coverage accounting stays complete.
6. **Metrics.** The agreed headline metric is comparisons-to-first-validated-populated
   registration per subject, reported at batch 1, batches 1–2, and exhaustion —
   requires attempts to carry `candidate_rank` and `matcher_batch_index` through to the
   attempt rows.

---

## 8. Plan → matcher pairs mapping

Recipe for building the cascade's `pairs.parquet` rows from a plan row + the matcher
render bank:

| Matcher pairs column | Source |
|---|---|
| `pair_id` | Matcher-owned deterministic hash (implementation version + `board_side_group_id` + render identity + `file_location_id`). Never path-derived. |
| `board_group_id` | plan `normalized_board_id` |
| `board_side_group_id` | `f"{normalized_board_id}:{side}"` |
| `normalized_board_id`, `side` | plan columns, verbatim |
| `render_path`, `render_sha256` | **matcher render bank** (§5), *not* plan subject columns |
| `photo_file_location_id` | plan `file_location_id` |
| `photo_path` | plan `source_photo_path` — after the §3.1 manifest-bound validation |
| `catalog_size_bytes` | plan column (input to matcher `_media_quality_score`, together with `photo_path` name tokens — both available; no extra field needed) |
| `legacy_accepted_target`, `legacy_score`, `legacy_score_tier` | matcher-side join on plan `legacy_file_id` against legacy evidence; weak priors only |
| *(carry-through, new)* `candidate_rank`, `matcher_batch_index`, `predicted_route`, `sam_max_score`, `design_promiscuous_3plus` | plan columns, so attempts/rankings can report per-route and per-rank outcomes without re-joining |

Media-quality scoring, shortlist, consensus thresholds, and selection remain unchanged
matcher policy; nothing in the plan replaces them.

---

## 9. Preconditions before the first integrated run

Run and record these once per plan version (cheap, read-only):

1. **Checksum check** — §2 hashes match.
2. **Subject reconciliation** — join matcher render-bank subjects against
   `candidate_plan_subjects`; report (a) matcher subjects absent from the plan, (b) plan
   subjects the matcher cannot render with its winning recipes, and counts by format.
   The plan is scoped to successful `renders_v0` *base* renders; the matcher bank is
   scoped to its own recipe derivations — the sets overlap heavily but are not proven
   identical. Neither missing set is an error; both must be visible numbers.
3. **Manifest validation sweep** — run the §3.1 stat-fingerprint check over all plan
   rows for the subjects in scope; emit drift failures as structured rows (expected: 0).
4. **Duplicate-content awareness** — group in-scope candidates by
   `content_media_sha256_768`; identical content behind multiple locations can share
   cached features (the matcher's content-addressed feature cache already handles this
   if it keys photos by content rather than location; if keyed by
   `file_location_id`, expect some duplicate extraction — harmless, just cost).
5. **Evaluation seed** — load the 120-subject matcher-feed review labels
   (`/data/ecad-corpus/reviews/matcher_feed_review_v2/decisions/` joined through
   `.matcher_feed_review_v2/review_rows.parquet`) as the human-verified evaluation
   groups. Do **not** use legacy accepted references as clean positives: 42/629 are
   cross-design and several are renders or shared wrong-design gallery photos.

---

## 10. Known hazards (summary)

1. Registering against plan `render_path` (KiCad especially) — §5.
2. EXIF-orientation mismatch when consuming SAM boxes — §6.
3. Treating `accepted`-on-FALLBACK as finishing a side — §7.2.
4. Batch caps recorded as `no_plausible_match` instead of `exhausted_at_batch_cap` — §7.4.
5. Auto-accepting legacy targets or benchmarking against legacy references — §4.2/§9.5.
6. Cross-worktree fragility: the plan lives untracked in the photo-ranking worktree;
   `git clean`/worktree removal there deletes it. Mirror the two plan tables (with
   hashes) before long-running matcher campaigns.
7. Route/label are model observations. Never surface them as human-facing truth labels
   in galleries without marking provenance.

---

## 11. Change control

- `photo_candidate_plan_v1` is immutable. Any ranking, routing, schema, or input change
  produces `photo_candidate_plan_v2` under a new namespace with a new config fingerprint;
  nothing is patched in place.
- Matcher run manifests must record: plan parquet SHA-256, plan config fingerprint,
  batch index, unresolved-subject fingerprint, and the matcher's own model/weight pins.
- Requested-column additions (e.g. `cad_content_sha256` carry-through, §4.3) go through
  a v2 build, not a side-channel join table, if they affect pair identity; pure
  convenience joins may stay matcher-side.
- Contact surface: changes to route semantics or ranking keys require updating
  ADR 0020 (superseding record) and this contract together.
