# Vendored render assets

## Little Character

- Upstream: <https://github.com/disastrid/LittleCharacter>
- Pinned commit: `04dfd3e00bd565054af735eb66bd016eaf9789c5`
- File: `LittleCharacterRegular.ttf`
- SHA-256: `1081a0f2351053b413870950f4a451fe1a9b5710733976914f4a09cb37be64d9`
- License: SIL Open Font License 1.1; see `LittleCharacter.LICENSE.txt`.

Little Character is a hand-redrawn modern reconstruction of Eagle's classic LITT.CHR-derived
appearance. It is one non-authoritative visual face in the mutable Eagle feedback renderer, with metrics
supplied by the source-imported semantic SVG rather than accepted from the TTF defaults: imported
size is mapped through the measured 0.793-em cap height, source ratio controls the outline, and
each glyph is centered on a 0.90-times-source-size legacy advance grid. This avoids the TTF's
proportional advances, which made centered lines appear directionally shifted according to their
character mix. Rasterization runs in a fresh 4x CairoSVG/fontconfig subprocess and is downsampled
once.

## osifont monoline hypothesis

- Upstream: <https://github.com/hikikomori82/osifont>
- Pinned commit: `2e9aa86a8a09b044e08c00f5a4a2505dc3ca9f6e`
- File: upstream `osifont-lgpl3fe.ttf`, vendored under the same name
- SHA-256: `81880ba0a1ba2e15752f5ec536f227a69bec98b73ae8200780804b66750320b6`
- License: GNU LGPL 3.0 with the upstream GPL font exception; see
  `osifont.LICENSE.txt` and `osifont.LGPL-3.0.txt`.

osifont is an independent ISO 3098-style engineering monoline face. It is rendered with the
same source-derived anchors, 0.90-times-source-size advance grid, source ratio, S/M/R semantics,
and isolated 4x rasterizer as Little Character. Its measured cap height is 0.737 em and its
native stroke is approximately 0.074 em. It is a competing visual hypothesis only: it is not
Eagle font data and must not be described as authoritative source geometry.

## Borland BGI LITT.CHR stroke geometry

- Decoded source: <https://github.com/sunsided/bgi-stroked-fonts>
- Pinned commit: `0668f51692295785b6bc0ab4fce2423af86517ca`
- Upstream file: `c/litt.h`
- Upstream SHA-256: `1b02bd3f2223d9b7dbef62e2381c28c64f5fd9f4817a810dddf1e8261f653358`
- Derived CP437 table: `litt_chr_strokes.json`
- Derived-table SHA-256: `cbb0aeb97776ad4031e2584f23fd1174abf3251152c4cb9a7f7d82604aed746c`
- License: zlib; see `LITT_CHR_STROKES.LICENSE.txt`.

The derived JSON preserves decoded BGI LITT.CHR centerline segments and native advances for each
CP437 glyph; it does not contain the Little Character TTF outlines. It remains a pinned diagnostic
reference and parser fixture. Directly substituting these generic decoded centerlines did not match
the observed Eagle board glyph geometry or metrics closely enough and was superseded in the working
feedback renderer. This does not establish that the SDL_bgi-derived table is byte-identical to the
specific font data embedded by the Eagle versions represented in the corpus.
