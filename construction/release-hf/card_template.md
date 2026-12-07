---
pretty_name: Boards in the Wild
license: other
license_name: cc-by-4.0-with-per-file-licenses
license_link: LICENSE.md
language:
- en
tags:
- pcb
- printed-circuit-board
- ecad
- kicad
- electronics
- image-registration
- computer-vision
size_categories:
- 1K<n<10K
task_categories:
- object-detection
- image-segmentation
configs:
- config_name: mappings
  data_files: data/mappings.parquet
  default: true
- config_name: photos
  data_files: data/photos.parquet
- config_name: normalized_objects
  data_files: data/normalized_objects.parquet
- config_name: board_candidates
  data_files: data/board_candidates.parquet
- config_name: cad_files
  data_files: data/cad_files.parquet
- config_name: mirror_files
  data_files: data/mirror_files.parquet
- config_name: sources
  data_files: data/sources.parquet
- config_name: source_records
  data_files: data/source_records.parquet
- config_name: project_groups
  data_files: data/project_groups.parquet
- config_name: license_observations
  data_files: data/license_observations.parquet
- config_name: splits
  data_files: data/splits.parquet
---

# Boards in the Wild

**Boards in the Wild** relates electronic CAD (ECAD) designs of printed circuit boards to
photographs of the fabricated, populated boards built from them. Each accepted
**mapping** links one side of one normalized board design to one photograph region
showing that populated board, with a registration (homography) between the design and the
photograph. It accompanies the paper *Boards in the Wild* (SCF '26,
DOI [10.1145/3828611.3845653](https://doi.org/10.1145/3828611.3845653)).

Code (schemas, loader, rehydration, overlay and projection examples, paper figures):
<https://github.com/imandel/boards-in-the-wild>.

**What is hosted and what is linked.** This repository hosts metadata, mappings, labels,
evaluation data and the **openly licensed CAD files** (raw and normalized). It hosts **no
photographs** and **no CAD bytes** whose recorded terms do not permit redistribution: for
those it records the source URL/page, SHA-256, byte size and a retrieval recipe, and the
code repository downloads and verifies them.

## Counts (release {version}, accepted set `{accepted_set_id}`)

| unit | count |
|---|---:|
| sources | {sources} |
| release-scoped source records | {source_records} ({source_records_scope} CAD-scope records plus {source_records_photo_only} referenced only as photo sources) |
| CAD board-file candidates | {board_candidates} |
| &nbsp;&nbsp;mirrored (openly licensed) / reference-only | {board_candidates_mirrored} / {board_candidates_reference_only} |
| normalized board objects | {normalized_objects} |
| &nbsp;&nbsp;mirrored / reference-only | {normalized_objects_mirrored} / {normalized_objects_reference_only} |
| candidate photographs, links only: distinct images (photo locations) | {photos_distinct} ({photos}) |
| accepted mappings | {mappings} |
| &nbsp;&nbsp;normalized objects / distinct images (photo locations) in accepted mappings | {accepted_objects} / {accepted_photos_distinct} ({accepted_photos}) |
| &nbsp;&nbsp;mappings with mirrored / reference-only CAD | {mappings_mirrored_cad} / {mappings_reference_cad} |
| mirrored raw file locations / unique contents / bytes | {cad_files_mirrored} / {mirrored_unique_raw_contents} / {mirrored_unique_raw_bytes_h} |
| leakage families (train / validation / test) | {leakage_families} ({split_families}) |
| mappings per split (train / validation / test) | {split_mappings} |

Reference-only candidates: {reference_reasons}.

## Files

| path | rows | contents |
|---|---:|---|
{table_rows}
| `mirror/raw/<sha[:2]>/<sha256>` | {mirror_raw_files} | openly licensed raw CAD/project files, byte-identical to the source, named by SHA-256 |
| `mirror/normalized/<sha[:2]>/<sha256>.kicad_pcb` | {mirror_normalized_files} | normalized KiCad boards of mirrored designs |
| `manifest.json` | | tables, row counts, schema versions, input receipts and counts |
| `checksums.sha256` | | SHA-256 of every file in this revision |

Every Parquet file carries `boards_in_the_wild.schema_version` in its file metadata.
Key joins: `mappings.normalized_object_id → normalized_objects`, `mappings.photo_id →
photos`, `mappings.cad_candidate_ids → board_candidates.candidate_id = cad_files.file_id`,
`mappings.leakage_family_id → splits`, `cad_files.mirror_path → mirror_files`.

**Mappings** carry: normalized object, side, photo; the render→photo homography
(`render_to_photo_homography`, registration-render pixels → photo pixels, with the render
recipe in `render_meta_json`); the board-mm→photo transform (`board_to_photo_matrix`,
KiCad SVG board frame in millimetres → photo pixels) where a validated board transform
exists (`board_transform_status`; otherwise only the render→photo homography is
published and the row is flagged); the board polygon in photo pixels; the photo
coordinate frame, size and EXIF orientation; the acceptance cohort, consensus corner
delta and QA fields; the leakage family and split.

## Licensing (mixed)

* **Our metadata, annotations, labels, mappings and code-generated tables**: CC BY 4.0.
* **Mirrored CAD files keep their own licenses**, listed per file in
  `data/mirror_files.parquet` (`license_expressions`, `attribution`, `retrieved_at_earliest`)
  and per location in `data/cad_files.parquet`. They include permissive and copyleft
  open-hardware licenses (e.g. MIT, Apache-2.0, CERN-OHL-P/W/S, TAPR-OHL, CC BY, CC BY-SA,
  GPL) and source-specific grants (Arduino CC BY-SA 4.0, Espressif Apache-2.0,
  Bus Pirate CC0-1.0, Pixhawk CC BY-SA 3.0, u-blox deliverable terms), with the exact
  recorded terms per file.
* **Normalized KiCad files and full pad/net/copper geometry derived from a mirrored design
  follow that design's license**, including share-alike terms (CC BY-SA, GPL, CERN-OHL-S);
  CC BY 4.0 covers only our metadata, mappings and component-level labels.
* **Reference-only CAD** (everything else, including TI designs under noncommercial
  terms and every design with noncommercial license evidence): no CAD bytes, normalized
  files, renders or full geometry are hosted — only URL, SHA-256, size, retrieval recipe,
  our homographies and component-level labels.
* **Photographs** are not hosted. They remain the property of their publishers.

Mirror eligibility follows a frozen submission-time policy (decision snapshot
`rights_submission_v2_87cb7310c35234373667c0f10ec420fe`); it is a release-policy
classification, not legal advice or a guarantee that a file is free of other rights.

## Photo coordinate convention

All photo coordinates are in the EXIF-oriented display frame: OpenCV `cv2.imread` with
`IMREAD_COLOR`, EXIF orientation applied (`matcher_cv2_imread_color_exif_applied/v1`).
Each photo records its original EXIF orientation. {exif_rotated_candidate_photos} of the
{photos} candidate photos, and {exif_rotated_accepted_photos} of the {accepted_photos}
accepted-mapping photos, have a rotation tag (receipt: EXIF census
`match-expand-v3-exif-census-v1`).

## Photographs: links only

Per photo: `direct_url` (download URL recorded at acquisition, a GitHub raw path on the
recorded default branch, or a vendor CDN URL reconstructed from the recorded file name —
the latter published only when the served bytes matched our SHA-256), `page_url`
(product/project/repository page), SHA-256, byte size, display-frame width and height,
EXIF orientation, source record and `url_check` (`sha256_match`, `sha256_mismatch`,
`unreachable:…`, `not_checked`, or `derived_from_document` for images extracted from a
vendor PDF, with `derived_from_url` and `derived_from_page`) with `url_checked_at` and
`url_recovery_method`. Unverified URLs are kept as recorded; a mismatch usually means the
host now serves a re-encoded rendition, so verify before use. Some CDNs serve different
encodings from different edge servers, so even a verified URL can occasionally return other
bytes; the rehydration tool reports this as `hash_mismatch` and a retry later may succeed. URL coverage for accepted-mapping
photos: {photo_url_coverage_images}; by photo location: {photo_url_coverage}.

## Labels

Component labels are **nominal design intent** projected from the CAD: amodal (occluded
parts are included), DNP/DNI footprints flagged rather than removed, and **not
visibility-verified** — they do not establish that a part is present, visible, populated
or assembled as designed. {labels_status}

## Splits

Family-disjoint train / validation / test over transitive leakage families: {families_text} Each family is assigned by rule `{split_rule_id}` (SHA-256 of the family
id, 80/10/10); merged families keep a shared split or take the most protective one
(test > validation > train). The same split table labels the COCO export.

## Evaluation data
{evaluation_headline}
* `data/evaluation/precision_sampling_frame.parquet` — the {eval_frame} eligible mappings
  with format×side strata and inclusion probabilities; `precision_final_labels.parquet` —
  final adjudicated labels of the 600-mapping sample (three anonymous rater slots).
* `data/evaluation/landmark_*.parquet` — blinded landmark correspondences (render pixels
  ↔ photo pixels) and error summaries for 80 mappings (76 usable) and 16 repeats.
* `data/evaluation/multiboard_review.parquet` — direct-review outcomes for the 410
  multi-board candidates (378 accepted).

No reviewer identities are included.{evaluation_note}

## Known limitations

* Coverage reflects sources with attributable public documentation, downloadable ECAD and
  usable photographs; it does not represent all manufactured PCBs or format market share.
* Candidate recall is bounded by provenance links and an early-exit matching schedule;
  precision was evaluated ({precision_text}) but end-to-end recall was not.
* Normalization verifies a nonempty board, not that every design detail survived import.
  SHA-256 identifies bytes, not semantic design or revision identity.
* Projected labels transfer nominal design intent (see Labels); photographs show only the
  outer layers.
* Not every CAD footprint is a component. The `board_hardware` class includes single-copper-pad
  footprints such as stitching vias that designers place as footprints, so a few boards
  contribute thousands of `board_hardware` regions (e.g. the LimeRFE 8001P has 4,741
  `board_hardware` of its 5,716 annotations); footprints that could not be classified
  (`unresolved_component`) can include large non-component regions such as outline or
  artwork footprints. Filter by category and area as your task requires.
* Unhosted photographs and files remain subject to upstream deletion, URL changes and
  license revisions; hashes, dates and recipes improve reproducibility but cannot
  guarantee access.

## Citation

```bibtex
@inproceedings{{mandel2026boards,
  title     = {{Boards in the Wild}},
  author    = {{Mandel, Ilan and Castillo, Joey and Ju, Wendy and Roumen, Thijs}},
  booktitle = {{Proceedings of the 11th ACM Symposium on Computational Fabrication (SCF '26)}},
  year      = {{2026}},
  publisher = {{ACM}},
  doi       = {{10.1145/3828611.3845653}}
}}
```

## Takedown and contact

If you are a rights holder and want a file, link or record removed, or have any question,
write to **im334@cornell.edu**. We act on takedown requests promptly.
