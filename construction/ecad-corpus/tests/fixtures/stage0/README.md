# Stage 0 synthetic fixture contract

`stage0_synthetic_ecad_v1` is a tiny, deterministic, synthetic-only corpus for
Milestone B contract work. It contains no scraped, downloaded, or production
board assets. The files are intentionally small and redistributable. Licensing
adjudication is deferred; `provenance` records test provenance rather than a
publication decision.

## Layout

- `manifest.json` — the machine-readable inventory and semantic case contract.
- `cad/kicad_native/controller.kicad_pcb` — a KiCad-shaped native fixture with
  top- and bottom-side footprints and an outline.
- `cad/eagle_xml/controller.brd` — a small Eagle XML fixture.
- `cad/imported_altium/representative.PcbDoc.fixture` — an explicitly synthetic
  Altium/imported-format representative. It is text, not a production Altium
  binary and is not evidence that an importer accepts it.
- `cad/failures/malformed.kicad_pcb` — intentional parse/normalization failure.
- `cad/failures/no_outline.kicad_pcb` — intentional render-contract failure after
  a nominal normalization success.
- `photos/*.svg` — dependency-free synthetic front, back, mixed bare/populated,
  and multi-board images. Board-instance polygons and population states are in
  `manifest.json`, not inferred from filenames.
- `expected/projection_regression.json` — a small affine projection oracle.

## Intended stage assertions

Future implementations may consume the manifest through their normal schema
adapters. The fixture contract intentionally does **not** import or presume
scanner, schema, CAD, image-model, GPU, or KiCad APIs. Those implementations
should eventually assert, using their own stage contracts:

1. every manifest asset resolves by a relative path and retains fixture
   provenance;
2. native KiCad, Eagle XML, and the imported-format representative remain
   distinct source-format observations;
3. front/back is an explicit side dimension, not a filename convention;
4. mixed and multi-board photos produce separate board-instance candidates,
   including bare versus populated state;
5. normalization and render failures remain queryable with their declared reason
   codes rather than disappearing;
6. projection preserves component IDs, finite positive geometry, and the exact
   expected boxes in `expected/projection_regression.json`;
7. an identical fixture run is a no-op, while input/config changes invalidate
   only dependent outputs; and
8. fixture-to-derived-COCO validation uses board-instance geometry and does not
   treat this synthetic fixture as evidence of production rendering quality.

The exact schema names, IDs, attempt fields, and stage fingerprints belong to the
future package contract. This fixture tests semantic coverage and path safety,
not production CAD parser compatibility.
