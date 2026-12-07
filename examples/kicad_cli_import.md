# Rebuilding a reference-only design locally with `kicad-cli`

Reference-only CAD files are not hosted on Hugging Face. To work with one locally, fetch the
original file from its recorded source and convert it to KiCad with the same command used
for the corpus:

1. **Retrieve and verify the source file** (checked against the recorded SHA-256 and byte
   size):

   ```bash
   uv run python -m boards_in_the_wild.rehydrate cad --out rehydrated --candidate-ids <candidate_id> --project
   ```

   `rehydrated/rehydrate_report.jsonl` records each file as `ok`, `hash_mismatch`,
   `download_failed`, `archive_member_not_found`, or `manual_retrieval_required`.

2. **Convert to KiCad** using KiCad 10 (the corpus ran KiCad 10.0.4, with a 10.0.0 fallback
   for a small Allegro subset). Pass the format from `board_candidates.probable_format`:

   ```bash
   kicad-cli pcb import --format <altium|eagle|allegro|pads|...> \
       --output board.kicad_pcb --report-format json --report-file import_report.json \
       <retrieved source file>
   ```

   Native KiCad files (`.kicad_pcb` and legacy `.brd`) need no import. Binary (pre-v6) Eagle
   boards were converted with `pcb-rnd` beforehand.

3. **Check the converted board** against the release tables. Because different importer
   versions can produce slightly different bytes, compare geometry rather than file hashes:
   check footprint and pad counts against `normalized_objects.footprint_count` and
   `pad_count`, and verify the `Edge.Cuts` outline extent against the mapping's board
   polygon.

4. **Project into photo coordinates** using `board_to_photo_matrix` (board millimetres in
   the KiCad SVG frame to photo pixels), as shown in `examples/project_board_mm.py`. Pass
   your local board with `--kicad-pcb`; only mirrored boards are downloaded automatically
   from the dataset.

Component-level labels (position, box/polygon, category, reference designator, and DNP flag)
are published for all mappings, including reference-only ones. Full pad, net, and copper
geometry is published only for mirrored designs and can be regenerated from a locally
converted board.
