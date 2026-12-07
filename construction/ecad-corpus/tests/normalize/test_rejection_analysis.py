from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ecad_corpus.normalize.rejection_analysis import (
    _alternate_reason,
    _empty_reason,
    _triage_content,
    inspect_board_geometry,
)


class RejectionAnalysisTest(unittest.TestCase):
    def test_alternate_outline_geometry_is_conservative_and_contains_footprints(self) -> None:
        board = """(kicad_pcb (version 20240108)
  (footprint "R" (layer "F.Cu") (at 15 15) (pad "1" thru_hole circle (at 0 0)))
  (gr_line (start 10 10) (end 20 10) (stroke (width 0.1) (type default)) (layer "Dwgs.User"))
  (gr_line (start 20 10) (end 20 20) (stroke (width 0.1) (type default)) (layer "Dwgs.User"))
  (gr_line (start 20 20) (end 10 20) (stroke (width 0.1) (type default)) (layer "Dwgs.User"))
  (gr_line (start 10 20) (end 10 10) (stroke (width 0.1) (type default)) (layer "Dwgs.User"))
)"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "board.kicad_pcb"
            path.write_text(board)
            structure, layers, _ = inspect_board_geometry(path, "a" * 64)
        self.assertEqual(structure["improved_footprint_count"], 1)
        self.assertEqual(structure["improved_pad_count"], 1)
        candidate = next(row for row in layers if row["layer"] == "Dwgs.User")
        self.assertEqual(candidate["closed_component_count"], 1)
        self.assertEqual(candidate["footprint_anchor_bbox_containment_fraction"], 1.0)
        self.assertTrue(candidate["conservative_candidate"])
        self.assertEqual(
            _alternate_reason(layers),
            ("alternate_outline_single_conservative_candidate", ["Dwgs.User"]),
        )

    def test_empty_taxonomy_distinguishes_false_negative_tracks_and_mechanical(self) -> None:
        self.assertEqual(
            _empty_reason(
                {
                    "board_read_status": "parsed",
                    "improved_footprint_count": 1,
                    "improved_pad_count": 2,
                    "track_segment_count": 0,
                    "via_count": 0,
                    "zone_count": 0,
                    "graphic_primitive_count": 0,
                    "graphic_text_count": 0,
                },
                "board.kicad_pcb",
            ),
            "baseline_parser_counting_false_negative",
        )
        self.assertEqual(
            _empty_reason(
                {
                    "board_read_status": "parsed",
                    "improved_footprint_count": 0,
                    "improved_pad_count": 3,
                    "track_segment_count": 2,
                    "via_count": 0,
                    "zone_count": 0,
                    "graphic_primitive_count": 0,
                    "graphic_text_count": 0,
                },
                "board.kicad_pcb",
            ),
            "tracks_or_pads_without_usable_footprints",
        )
        self.assertEqual(
            _empty_reason(
                {
                    "board_read_status": "parsed",
                    "improved_footprint_count": 0,
                    "improved_pad_count": 0,
                    "track_segment_count": 0,
                    "via_count": 0,
                    "zone_count": 0,
                    "graphic_primitive_count": 12,
                    "graphic_text_count": 1,
                },
                "font-board.kicad_pcb",
            ),
            "mechanical_tooling_or_font_asset",
        )

    def test_render_probe_failure_does_not_override_structural_validity(self) -> None:
        triage, reason, layers = _triage_content(
            {"reason_code": "edge_export_failed", "relative_path": "x.kicad_pcb"},
            {},
            [],
            [],
            {"valid": True, "reason_code": "validated"},
        )
        self.assertEqual(
            (triage, reason, layers),
            ("safely_recoverable", "normalization_valid_render_probe_failed", []),
        )

    def test_eagle_source_fallback_requires_exact_identity_and_no_collision(self) -> None:
        row = {
            "reason_code": "kicad_import_failed",
            "relative_path": "x.brd",
            "content_sha256": "a" * 64,
        }
        audit = {
            "legacy_normalizer_name": "eagle_source_materialize",
            "legacy_artifact_identity_safe": True,
            "legacy_board_actual_sha256": "a" * 64,
        }
        self.assertEqual(
            _triage_content(row, {}, [], [audit], None)[:2],
            ("safely_recoverable", "eagle_source_preservation_fallback"),
        )
        audit["legacy_artifact_identity_safe"] = False
        self.assertEqual(_triage_content(row, {}, [], [audit], None)[0], "review_required")


if __name__ == "__main__":
    unittest.main()
