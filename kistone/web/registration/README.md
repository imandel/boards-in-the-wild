# Browser registration

This directory contains KiStone's in-browser PCB photo registration pipeline.

1. `mask-generator.ts` renders `Edge.Cuts`, the side-specific solder mask, and silkscreen
   from the loaded KiCad board through KiCanvas.
2. The browser applies the `mask_silk_edge_boardfit_browser_v1` canonicalization recipe and
   flips the back mask once.
3. `browser-register.ts` sends each generated mask and photograph to `relock-worker.js`
   through `relock-client.ts`.
4. The worker runs XFeat via ONNX Runtime WebGPU (with a WASM fallback), GPU
   mutual-nearest-neighbor matching, and homography estimation off the main thread.
5. The resulting homographies and edge bounds drive the warped KiCanvas overlays.

Cancelling terminates the worker immediately to stop inference, and main-thread mask
scanning yields between row batches so the interface stays responsive. The XFeat browser
inference and matching modules are adapted from an earlier browser video-overlay tracker by
the same authors.

## Example registration

`web/config.json` stores checked-in homographies and render bounds for the ItsyBitsy example
so loading it skips mask generation and XFeat. Pass
`?example=itsybitsy-rp2040&registration=browser` to recompute the registration in the
browser when the board, photos, or mask recipe change, then copy the updated `H_display`,
`render_bbox`, and match metadata back into `web/config.json`.
