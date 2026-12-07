# KiCanvas patch

`kicanvas-local.patch` applies to KiCanvas at commit `b031159` (the `vendor/kicanvas`
submodule):

    git -C vendor/kicanvas apply ../../patches/kicanvas-local.patch

- `src/base/math/arc.ts`: boards converted from Allegro and Altium contain arcs whose three
  points are collinear or coincident, and upstream KiCanvas throws while parsing them. They
  are drawn as straight segments (a full circle when the start equals the end), and
  `Arc.bbox` bounds the drawn arc.
- `src/kc-ui/element.ts`, `src/kc-ui/range.ts`: scrollbar colors from CSS variables and a
  flatter range slider, to match KiStone's interface.
