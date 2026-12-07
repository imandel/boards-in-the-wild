# Stage 7 paper evaluation review guidelines

## Unit and blinding

Each item tests one proposed correspondence between the **CAD reference** and the physical board
region shown in the photograph. The sample order is randomized. Matcher scores, source, format,
route, threshold stratum, prior decisions, and model predictions are hidden. Do not infer quality
from item order.

The four panes are derived from the same frozen candidate:

1. **CAD reference** — the selected front or back registration render.
2. **Candidate in context** — the source photograph with the projected board region outlined.
3. **Candidate crop** — an axis-aligned crop around that projected region.
4. **Registration overlay** — CAD evidence warped into the photograph in magenta.

Judge the visible correspondence, not the aesthetic quality of the CAD renderer. Text/artwork
revision differences count as a wrong revision only when they provide convincing identity/revision
evidence; small rendering-style differences alone do not.

## Labels

- **g — Correct populated board instance:** the physical board is visibly populated; board family
  and revision are compatible; the requested side is correct; and the registration is usable for
  downstream projection.
- **b — Correct bare/unpopulated:** identity, side, and registration are correct, but the selected
  physical board region is bare or materially unpopulated.
- **r — Correct render/ECAD media:** identity and registration are correct, but the candidate is an
  ECAD screenshot, drawing, or synthetic/rendered board rather than a physical photographed board.
- **p — Population unclear:** identity, side, and registration appear correct, but image evidence is
  insufficient to decide whether the physical region is populated.
- **s — Wrong side:** the board identity may be correct, but the photographed face does not match
  the CAD side.
- **w — Wrong board/revision:** the region is another board or an incompatible revision. Use this
  rather than `h` when geometry merely aligns a similar outline from the wrong design.
- **h — Bad homography:** identity and side may be correct, but the warped CAD does not align well
  enough for downstream projection.
- **n — No visible candidate board:** the outlined region does not contain a usable corresponding
  physical board instance.
- **x — Unclear:** evidence is insufficient for any more specific label. Add a short comment when
  possible.

## Tie-breaking rules

1. Identity/revision and side take precedence over registration quality: use `w` or `s` when those
   are clearly wrong, even if the overlay is also poor.
2. Use `h` only when identity/side are plausible and registration itself is the primary defect.
3. Bare boards and render/ECAD media are valid identity evidence but are not populated physical
   instances; use `b` or `r`, not `g`.
4. A collage is acceptable only if the outlined/warped region unambiguously identifies one valid
   populated instance.
5. Occlusion is acceptable for `g` only when population, identity, side, and registration remain
   sufficiently clear for downstream projection. Otherwise use `p`, `h`, or `x` as appropriate.
6. Never resolve uncertainty by consulting matcher scores, source files, previous decisions, or
   another reviewer.

## Keyboard

`g/b/r/p/s/w/h/n/x` select a label, `Enter` saves, `j/k` move next/previous, and `c` edits the
optional comment. Decisions are append-only and may be revised without erasing history.
