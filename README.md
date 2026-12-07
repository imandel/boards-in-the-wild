# Boards in the Wild

Code, schemas, data loaders, rehydration tools, interactive viewer, and construction scripts
for the **Boards in the Wild** dataset
([`imandel/boards-in-the-wild`](https://huggingface.co/datasets/imandel/boards-in-the-wild)
on Hugging Face), accompanying the SCF '26 paper of the same name.

The Hugging Face repository hosts the dataset tables, mappings, projected component labels,
evaluation data, and openly licensed CAD files. Photographs and CAD files whose licenses do
not allow redistribution are omitted from the Hub; instead, the tables store their source
URLs, SHA-256 hashes, byte sizes, and retrieval recipes so this package can fetch and verify
them locally.

## Quickstart

```bash
git clone https://github.com/imandel/boards-in-the-wild && cd boards-in-the-wild
uv sync                      # or: pip install -e .
```

Load the release tables from Hugging Face:

```python
from boards_in_the_wild.load import load_table

mappings = load_table("mappings", revision="v1.0.0").to_pandas()   # 9,449 accepted mappings (v3-safe)
photos = load_table("photos", revision="v1.0.0").to_pandas()       # candidate photographs (links only)
objects = load_table("normalized_objects", revision="v1.0.0").to_pandas()
m = mappings.iloc[0]
print(m.mapping_id, m.normalized_object_id, m.side, m.photo_id, m.cad_distribution_class)
```

Download and verify photographs or CAD files for a set of mappings. Each downloaded file is
accepted only when its SHA-256 and byte size match the table, and any failures or mismatches
are recorded in the output report:

```bash
uv run python -m boards_in_the_wild.rehydrate photos --out rehydrated --mapping-ids <mapping_id> ...
uv run python -m boards_in_the_wild.rehydrate cad    --out rehydrated --mapping-ids <mapping_id> --project
```

Render a mapping's board polygon and component labels onto its photograph:

```bash
uv run python examples/overlay.py --mapping-id <mapping_id> --out overlays/
```

Project board coordinates in millimetres onto the photograph for a mirrored KiCad board, or
rebuild a reference-only design locally with `kicad-cli`:

```bash
uv run python examples/project_board_mm.py --mapping-id <mapping_id> --out overlays/
cat examples/kicad_cli_import.md
```

Every command accepts `--data-dir <local snapshot>` (the directory containing
`manifest.json`) and `--revision <tag>` to pin a release. `v1.0.0` is the release reported
in the paper (`paper-accepted-mappings/v3-safe`, 9,449 mappings across 3,998 boards).
`v1.0.0-rc2` and `v1.0.0-rc1` are earlier release candidates built on
`paper-accepted-mappings/v2` (4,697 mappings). Omitting `--revision` loads the current
`main` branch.

## Conventions

* **Photo coordinates** use the EXIF-oriented display frame
  (`matcher_cv2_imread_color_exif_applied/v1`), matching OpenCV `cv2.imread` with
  `IMREAD_COLOR` (which applies EXIF rotation). Each photo row also records its original
  EXIF orientation tag.
* **Transforms:** `mappings.render_to_photo_homography` maps registration-render pixels to
  photo pixels. Where a validated board transform is available (`board_transform_status`),
  `mappings.board_to_photo_matrix` maps board millimetres directly to photo pixels.
* **Component labels** represent nominal design intent projected from CAD. They include
  occluded parts and flag DNP footprints without verifying whether a part is visible or
  populated in the photograph.

## Repository layout

| path | contents |
|---|---|
| `src/boards_in_the_wild/schemas.py` | table names, keys, joins, and coordinate conventions |
| `src/boards_in_the_wild/load.py` | PyArrow/pandas loader for local snapshots and the Hugging Face Hub |
| `src/boards_in_the_wild/rehydrate.py` | downloader with SHA-256/size checks, archive extraction, and reporting |
| `src/boards_in_the_wild/geometry.py` | homography and EXIF-frame utilities |
| `examples/` | overlay drawing, board-mm projection, and `kicad-cli` import guide |
| `kistone/` | KiStone browser overlay viewer from the Demonstrations section |
| `paper_figures/` | scripts that generated the paper's figures, tables, and count macros |
| `construction/` | archived code that built dataset `v1.0.0` |

## KiStone

[`kistone/`](kistone/README.md) contains KiStone, the browser-based CAD-over-photo
inspection tool described in the Demonstrations section (live demo at
https://kistone-overlay.pages.dev). It runs XFeat registration in a Web Worker and opens the
warped board in a patched build of KiCanvas.

## Construction code

[`construction/`](construction/README.md) holds the code that built dataset `v1.0.0`, copied
from the commits that produced the release. It covers catalog import, KiCad normalization,
registration rendering, candidate pairing, LoMa-R and RoMa v2 matching, acceptance and
Gemini region checks, COCO label projection, paper evaluations, and the Hugging Face release
builder.

This directory is archived as a record of what ran on a SLURM cluster (using KiCad 10, GPU
matchers, and the Gemini API) rather than packaged as a standalone pipeline, with cluster
paths replaced by placeholders such as `/data/ecad-corpus-runs`. See
[`construction/README.md`](construction/README.md) for a map from paper sections to code and
[`construction/PROVENANCE.md`](construction/PROVENANCE.md) for source commits, runs, and
omissions.

## License and citation

Code in this repository is licensed under Apache-2.0 (see `LICENSE`). In the dataset,
metadata, mappings, and component labels are released under CC BY 4.0, while mirrored CAD
files keep their original licenses (listed per file in the dataset card and tables).

```bibtex
@inproceedings{mandel2026boards,
  title     = {Boards in the Wild},
  author    = {Mandel, Ilan and Castillo, Joey and Ju, Wendy and Roumen, Thijs},
  booktitle = {Proceedings of the 11th ACM Symposium on Computational Fabrication (SCF '26)},
  year      = {2026},
  publisher = {ACM},
  doi       = {10.1145/3828611.3845653}
}
```

Questions and takedown requests: im334@cornell.edu.
