# KiStone

KiStone overlays a KiCad board onto photographs of the physical PCB directly in the browser.
It is the interactive inspection viewer from the Demonstrations section of the paper, hosted
at https://kistone-overlay.pages.dev.

Drop a `.kicad_pcb` file together with a front and/or back photo. KiStone renders
registration masks (board outline, solder mask, and silkscreen) from the board, aligns each
mask to its photograph using XFeat in a Web Worker (ONNX Runtime Web on WebGPU, falling back
to WASM), and opens the board warped over the photo in KiCanvas so traces, pads, nets, and
footprints can be inspected interactively. All processing stays in the browser.

## Build and run

```bash
cd kistone
git submodule update --init vendor/kicanvas
git -C vendor/kicanvas apply ../../patches/kicanvas-local.patch
bun install
scripts/stage-pages.sh                                   # builds and assembles build/pages/
python3 -m http.server 8771 --directory build/pages
```

Open http://127.0.0.1:8771/web/index.html. Clicking **example** loads the Adafruit ItsyBitsy
RP2040 with precomputed registrations; append `?example=itsybitsy-rp2040&registration=browser`
to rerun registration in the browser. ONNX Runtime Web is loaded from jsDelivr, so running
registration requires a network connection. Registration works best on sharp, straight-on
photos where all board edges are visible.

## Layout

| path | contents |
|---|---|
| `web/main.ts`, `web/index.html` | upload UI, warped KiCanvas viewers, and example loader |
| `web/registration/` | mask rendering, XFeat worker, GPU mutual-nearest-neighbor matching, and homography estimation |
| `web/models/` | XFeat with a learned rotation steerer, exported to ONNX |
| `web/config.json` | precomputed registrations for the bundled example |
| `patches/` | local patch applied to KiCanvas (see `patches/README.md`) |
| `boards/`, `images/` | bundled example board and photographs |
| `scripts/stage-pages.sh` | build and static-site staging script |

Third-party components and licenses are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).
