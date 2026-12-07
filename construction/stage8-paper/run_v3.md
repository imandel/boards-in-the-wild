# Rerunning the canonical Stage 8 chain on the v3 accepted table

The frozen v3 table (`R/match-expand-v3-paper-accepted-mappings-v3`, 9,806 rows, table SHA-256
`ad2bd57a…`) is **not additive**: of the 4,697 v2 relations, 4,185 keep their relation_id, 251
are represented by another (alias) pair and so another relation_id, 261 were dropped (reasons in
`v2_delta.parquet`). It also carries `in_v3_full` (9,806) / `in_v3_safe` (9,449); the published
set is selected before release. Selection v3 and split v4 handle dropped relations (dropped v2
relations stay in the family closure as anchors, so a re-keyed successor keeps its v2 split).
Confirm the target published set before running.

Code: this branch at the canonical commit (80dfe1f for shards/merge; the latest commit for the
selection, split, COCO and public exporters). Run everything from a clean detached worktree;
drivers take `CODE_ROOT`. `R=/data/ecad-corpus-runs`.

Contract expected from the v3 accepted table (same as v2): `success.json` with
`schema_version = stage7-accepted-mappings/v3-success`, `accepted_set_policy_id =
paper-accepted-mappings/v3`, `accepted_mappings` (row count) and
`outputs["accepted_mappings.parquet"]` (table SHA-256); every row `accepted_mapping = true`,
`accepted_set_policy_id = paper-accepted-mappings/v3`, and the v2 columns (relation_id, pair_id,
normalized_object_id, normalized_sha256, normalized_path_runtime, render_meta_path/_sha256,
render_path/render_sha256, photo_path, logical_root_id, relative_path, catalog_size_bytes,
catalog_mtime_ns, q75_homography_json, photo_file_location_id, stage7_instance_cluster_id,
source_format, source_group, side, project_group_ids, source_record_ids,
cad_file_location_ids, raw_content_sha256s). v2 relation IDs must be carried unchanged.

```bash
ACC=<v3 accepted_mappings.parquet>; ACC_RECEIPT=<v3 success.json>; ACC_SHA=<table sha>
POLICY=paper-accepted-mappings/v3

# 1. protected-role tags (metadata only; nothing sealed, decision 0035). New relations inherit
#    tags through shared identity tokens with the v2 census.
ecad-stage8-paper-selection --accepted-mappings $ACC --accepted-mappings-sha256 $ACC_SHA \
  --accepted-receipt $ACC_RECEIPT --accepted-receipt-sha256 $(sha256sum $ACC_RECEIPT|cut -d' ' -f1) \
  --accepted-policy $POLICY --census-relations $R/seg-scale-pool-v1/census/relations.jsonl ... \
  --hq250-manifest ... --output-dir $R/stage8-paper-selection-v3-v1

# 2-6. materialize (explicit inputs v2, matcher photo frame) -> plan v3 (region route) ->
#      marker manifest -> 64 SLURM shards (v6) -> merge on the group partition
ACC=$ACC ACC_RECEIPT=$ACC_RECEIPT ACC_SHA=$ACC_SHA POLICY=$POLICY CODE_ROOT=<worktree@80dfe1f> \
  experiments/stage8_paper/run_arm.sh v3-d-v1 $R/stage8-paper-selection-v3-v1 64 slurm
#   (kill the driver before its local merge step, or run merge_arm.sh; the merge needs ~40 GB)
CODE_ROOT=<worktree@80dfe1f> experiments/stage8_paper/merge_arm.sh v3-d-v1

# 7. split: extend the v1.1 byte-closed v2 split with the same closure (photo SHA-256 from step 2)
ecad-stage8-paper-split-extend --accepted-mappings $ACC --accepted-mappings-sha256 $ACC_SHA \
  --prior-split-dir $R/stage8-paper-development-split-v2-byteclosure-v1 \
  --prior-split-success-sha256 4cec45f69c150333954aa27a8174a081a4b2e6453e25974bfcc305adf1d8a741 \
  --family-identities $R/component-segmentation-pilot-v1/hq-selection/stage8-full-family-identities.json \
  --family-identities-sha256 9d04b028888c4d547892374275588a2683b2c34ef34cf0ddc15a963c8188331c \
  --photo-inputs $R/stage8-paper-full-b-v1-inputs/explicit_inputs.parquet --photo-inputs-sha256 <sha> \
  --photo-inputs $R/stage8-paper-v3-d-v1-inputs/explicit_inputs.parquet --photo-inputs-sha256 <sha> \
  --output-dir $R/stage8-paper-development-split-v3-byteclosure-v1

# 8. nominal COCO (SLURM, ~15 GB), 9. public labels with release's v3 rights table
ecad stage8 export-nominal-coco --merge-directory $R/stage8-paper-v3-d-v1-merge \
  --output-directory $R/stage8-paper-nominal-coco-v3-v1 --split-directory <step 7> --split-success-sha256 <sha>
ecad stage8 export-public-labels --nominal-directory ... --merge-directory ... \
  --rights-directory <release v3 table> --rights-success-sha256 <sha> --accepted-mappings $ACC ...

# 10. funnel, reproduction vs v2 D-r2, validation
experiments/stage8_paper/funnel.py ...; experiments/stage8_paper/compare_arms.py \
  --prior $R/stage8-paper-full-d-v1-merge-r2 --prior-plan $R/stage8-paper-full-d-v1-plan ...
VAL=<copied truth> experiments/stage8_paper/validate_all.sh nominal-coco-v3-v1 v3-d-v1-merge v3-v1
```

Operational notes (learned on v2): run each arm from its own frozen worktree; shard TMPDIR must
be executable local `/tmp` (node `/scratch` is noexec) and 16 CPUs/64 GB per shard keep a 15 GB
`/tmp` from filling with KiCad extractions; check shard transforms for
`marker_fallback_kicad_*` infrastructure failures and rerun such a shard into `-shards-retry`
before merging; merges and COCO exports run on the group partition.
