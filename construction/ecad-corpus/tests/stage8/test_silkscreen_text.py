"""Text placement is the signal; these tests pin what would silently destroy it."""

from __future__ import annotations

import json
import math
import unittest

from ecad_corpus.stage8.geometry import parse_component_geometry
from ecad_corpus.stage8.silkscreen import TEXT_IMPLEMENTATION_VERSION, parse_board_text

SHA = "a" * 64

BOARD = """(kicad_pcb
 (version 20240108)
 (generator "pcbnew")
 (footprint "Resistor_SMD:R_0402"
  (layer "F.Cu")
  (at 100 50 0)
  (property "Reference" "R13"
   (at 0 -2.5 0)
   (layer "F.SilkS")
   (effects (font (size 0.8 0.8) (thickness 0.12)))
  )
  (property "Value" "10k"
   (at 0 2.5 0)
   (layer "F.Fab")
   (effects (font (size 0.8 0.8) (thickness 0.12)))
  )
  (property "Footprint" "Resistor_SMD:R_0402"
   (at 0 0 0)
   (layer "F.Fab")
   (hide yes)
   (effects (font (size 1.27 1.27)))
  )
  (fp_rect (start -0.5 -0.25) (end 0.5 0.25) (layer "F.Fab"))
  (pad "1" smd rect (at -0.5 0) (size 0.5 0.5) (layers "F.Cu"))
 )
 (footprint "Capacitor_SMD:C_0402"
  (layer "B.Cu")
  (at 20 30 90)
  (property "Reference" "C7"
   (at 1 0 90)
   (layer "B.SilkS")
   (hide yes)
   (effects (font (size 0.6 0.6)))
  )
  (property "Value" "100n"
   (at 0 0 0)
   (layer "B.Fab")
   (effects (font (size 0.6 0.6)))
  )
 )
 (footprint "Artwork:Label"
  (layer "F.Cu")
  (at 5 5 0)
  (property "Reference" "kibuzzard-670445F0"
   (at 0 0 0)
   (layer "F.SilkS")
   (effects (font (size 1 1)))
  )
  (fp_text user "USB" (at 0 1 0) (layer "F.SilkS") (effects (font (size 1.5 1.5))))
 )
 (gr_text "Rev B" (at 10 90 0) (layer "F.SilkS") (effects (font (size 2 2) (thickness 0.3))))
)
"""


def by_string(records, string):
    return next(record for record in records if record.text_string == string)


class BoardTextTest(unittest.TestCase):
    def setUp(self) -> None:
        self.records = parse_board_text(BOARD, normalized_sha256=SHA, source_format="KiCad")

    def test_layer_decides_whether_text_is_printed_not_its_existence(self) -> None:
        """A reference on Fab is documentation; only silkscreen becomes ink."""
        self.assertTrue(by_string(self.records, "R13").printed)
        value = by_string(self.records, "10k")
        self.assertFalse(value.printed)
        self.assertFalse(value.is_silkscreen)
        self.assertEqual(value.source_layer, "F.Fab")

    def test_hidden_silkscreen_text_is_carried_but_not_printed(self) -> None:
        """Hidden text exists in CAD and not on the board; dropping it loses the reason."""
        hidden = by_string(self.records, "C7")
        self.assertTrue(hidden.hidden)
        self.assertTrue(hidden.is_silkscreen)
        self.assertFalse(hidden.printed)

    def test_metadata_properties_are_not_mistaken_for_printed_text(self) -> None:
        self.assertNotIn(
            "Resistor_SMD:R_0402", [record.text_string for record in self.records]
        )

    def test_placement_offset_survives_and_is_measured(self) -> None:
        """The offset between footprint origin and label is the entire signal."""
        record = by_string(self.records, "R13")
        self.assertAlmostEqual(record.anchor_x_mm, 100.0)
        self.assertAlmostEqual(record.anchor_y_mm, 47.5)
        self.assertAlmostEqual(record.offset_from_component_mm, 2.5)

    def test_a_rotated_footprint_carries_its_label_around_with_it(self) -> None:
        record = by_string(self.records, "C7")
        # local (1, 0) under the parser's -rotation board-frame convention.
        self.assertAlmostEqual(record.anchor_x_mm, 20.0)
        self.assertAlmostEqual(record.anchor_y_mm, 29.0)

    def test_box_is_a_polygon_scaled_by_the_string_not_a_point(self) -> None:
        """OCR evaluation needs a box, and a longer string must produce a wider one."""
        short = by_string(self.records, "R13")
        polygon = json.loads(short.polygon_mm_json)
        self.assertEqual(len(polygon), 4)
        width = max(x for x, _ in polygon) - min(x for x, _ in polygon)
        height = max(y for _, y in polygon) - min(y for _, y in polygon)
        self.assertAlmostEqual(height, 0.8, places=6)
        self.assertAlmostEqual(width, 3 * 0.8, places=6)
        self.assertTrue(short.box_valid)

    def test_rotated_text_rotates_its_box(self) -> None:
        record = by_string(self.records, "USB")
        rotated = parse_board_text(
            BOARD.replace('(fp_text user "USB" (at 0 1 0)', '(fp_text user "USB" (at 0 1 90)'),
            normalized_sha256=SHA,
            source_format="KiCad",
        )
        upright = json.loads(record.polygon_mm_json)
        turned = json.loads(by_string(rotated, "USB").polygon_mm_json)
        span = lambda box, axis: max(p[axis] for p in box) - min(p[axis] for p in box)  # noqa: E731
        self.assertAlmostEqual(span(upright, 0), span(turned, 1), places=6)
        self.assertAlmostEqual(span(upright, 1), span(turned, 0), places=6)

    def test_board_level_graphic_text_is_kept_and_owns_no_component(self) -> None:
        """gr_text is larger and rarely occluded, so it validates projection first."""
        record = by_string(self.records, "Rev B")
        self.assertEqual(record.text_kind, "graphic")
        self.assertIsNone(record.component_id)
        self.assertIsNone(record.offset_from_component_mm)
        self.assertTrue(record.printed)

    def test_fp_text_user_is_kept_as_its_own_kind(self) -> None:
        """On boards whose reference sits on Fab, this is the label that is printed."""
        self.assertEqual(by_string(self.records, "USB").text_kind, "user")

    def test_text_is_absent_from_component_geometry(self) -> None:
        """Label text beside a part must never join its body hull."""
        _, geometry = parse_component_geometry(
            BOARD, normalized_sha256=SHA, source_format="KiCad"
        )
        for row in geometry:
            polygon = json.loads(row.polygon_mm_json)
            for x, y in polygon:
                self.assertLess(
                    math.hypot(x - 100, y - 47.5), 100.0, "no geometry should sit at the label"
                )
        self.assertNotIn("board_text", {row.geometry_source for row in geometry})

    def test_identity_is_stable_and_carries_the_implementation_version(self) -> None:
        again = parse_board_text(BOARD, normalized_sha256=SHA, source_format="KiCad")
        self.assertEqual(
            [record.text_id for record in self.records], [record.text_id for record in again]
        )
        self.assertEqual(
            {record.text_implementation_version for record in self.records},
            {TEXT_IMPLEMENTATION_VERSION},
        )

    def test_component_ids_are_joined_not_re_derived(self) -> None:
        components, _ = parse_component_geometry(
            BOARD, normalized_sha256=SHA, source_format="KiCad"
        )
        mapping = {row.source_component_key: row.component_id for row in components}
        joined = parse_board_text(
            BOARD, normalized_sha256=SHA, source_format="KiCad", component_ids=mapping
        )
        self.assertEqual(by_string(joined, "R13").component_id, mapping["R13"])

    def test_a_board_that_is_not_kicad_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            parse_board_text("(eagle)", normalized_sha256=SHA, source_format="Eagle")


if __name__ == "__main__":
    unittest.main()
