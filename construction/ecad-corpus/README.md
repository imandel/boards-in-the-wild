# ecad-corpus

Core Python package (`ecad_corpus`) used to build Boards in the Wild `v1.0.0`. It handles
catalog import, normalization of Altium, Allegro, Eagle, and KiCad layouts to KiCad via
`kicad-cli` (with `pcb-rnd` for pre-v6 binary Eagle files), Stage 8 projection of CAD
geometry into photographs and COCO exports, and release utilities. Each stage writes an
immutable output directory with a `success.json` receipt.

See [`../README.md`](../README.md) for how this package fits into the rest of the
construction pipeline.

```bash
uv sync --group dev
uv run ecad --help
uv run python -m unittest discover -s tests   # synthetic fixture; no cluster, GPU, or KiCad needed
```
