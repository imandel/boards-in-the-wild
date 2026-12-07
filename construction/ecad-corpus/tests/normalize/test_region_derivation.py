from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ecad_corpus.normalize.region_derivation import (
    AlternateLoopApproval,
    RegionDerivationConfig,
    derive_board_regions,
    derive_board_regions_from_text,
)


def fp(ref: str, x: float, y: float, pads: int = 2, *, rot: float = 0, dnp: bool = False) -> str:
    pad_text = "\n".join(
        f'    (pad "{idx}" smd rect (at {idx * 2} {idx}) (size 1 1) (layers "F.Cu" "F.Mask"))'
        for idx in range(pads)
    )
    attr = ' (property "DNP" "yes")' if dnp else ""
    return f'  (footprint "{ref}" (layer "F.Cu") (at {x} {y} {rot}){attr}\n{pad_text}\n  )'


def fp_custom(
    ref: str, x: float, y: float, pads: list[tuple[float, float]], *, rot: float = 0
) -> str:
    pad_text = "\n".join(
        f'    (pad "{idx}" smd rect (at {px} {py}) (size 1 1) (layers "F.Cu" "F.Mask"))'
        for idx, (px, py) in enumerate(pads, 1)
    )
    return f'  (footprint "{ref}" (layer "F.Cu") (at {x} {y} {rot})\n{pad_text}\n  )'


def rect(layer: str, x1: float, y1: float, x2: float, y2: float) -> str:
    return "\n".join(
        [
            f'  (gr_line (start {x1} {y1}) (end {x2} {y1}) (layer "{layer}"))',
            f'  (gr_line (start {x2} {y1}) (end {x2} {y2}) (layer "{layer}"))',
            f'  (gr_line (start {x2} {y2}) (end {x1} {y2}) (layer "{layer}"))',
            f'  (gr_line (start {x1} {y2}) (end {x1} {y1}) (layer "{layer}"))',
        ]
    )


def board(*parts: str) -> str:
    return "(kicad_pcb (version 20240108)\n" + "\n".join(parts) + "\n)"


class RegionDerivationTests(unittest.TestCase):
    def test_clean_edge_cuts_loop_matches_source_outline(self) -> None:
        result = derive_board_regions_from_text(
            board(rect("Edge.Cuts", 0, 0, 50, 50), fp("R1", 20, 20), fp("C1", 32, 28))
        )
        self.assertEqual(result.status, "derived")
        self.assertEqual(len(result.regions), 1)
        region = result.regions[0]
        self.assertEqual(region.outline_source, "auto_edge_cuts")
        self.assertEqual(region.matched_layer, "Edge.Cuts")
        self.assertEqual(region.reason_code, "matched_auto_edge_cuts")

    def test_alternate_layer_requires_explicit_approval_to_define_geometry(self) -> None:
        text = board(
            rect("Cmts.User", 0, 0, 50, 50),
            rect("Cmts.User", 200, 200, 230, 230),
            '(gr_line (start -20 -20) (end 180 180) (layer "Cmts.User"))',
            fp("U1", 15, 15),
            fp("U2", 30, 32),
        )
        unapproved = derive_board_regions_from_text(text)
        self.assertEqual(unapproved.closed_loops_by_layer, {"Cmts.User": 2})
        self.assertEqual(unapproved.regions[0].outline_source, "synthetic_bbox")
        self.assertIn(
            "unapproved_alternate_candidate",
            {
                row["policy_status"]
                for row in unapproved.candidate_loops
                if row.get("layer") == "Cmts.User" and "policy_status" in row
            },
        )
        populated_candidate = next(
            row for row in unapproved.candidate_loops if row.get("population_containment") == 1.0
        )
        self.assertEqual(populated_candidate["enclosed_footprint_count"], 2)
        self.assertEqual(populated_candidate["enclosed_pad_center_count"], 4)
        self.assertEqual(populated_candidate["pad_center_containment_fraction"], 1.0)

        loop_id = next(
            row["loop_id"]
            for row in unapproved.candidate_loops
            if row.get("policy_status") == "unapproved_alternate_candidate"
            and row.get("population_containment") == 1.0
        )
        approved = derive_board_regions_from_text(
            text,
            alternate_loop_approval=AlternateLoopApproval(
                input_sha256=unapproved.input_sha256,
                loop_ids=(loop_id,),
                provenance="fixture-human-review/v1",
            ),
        )
        region = approved.regions[0]
        self.assertEqual(region.outline_source, "approved_alternate_loop")
        self.assertEqual(region.matched_layer, "Cmts.User")
        self.assertEqual(region.bbox.max_x, 50)

    def test_confirmed_wrong_alternate_candidates_stay_synthetic_without_approval(self) -> None:
        # Regression names mirror the second-look false matches from the 138-item review:
        # 2a7e... Cmts.User, a865... User.1, c35c... User.10, ba6c... Cmts.User.
        for content_sha, layer in (
            ("2a7e799a68d4", "Cmts.User"),
            ("a865bfecb4b8", "User.1"),
            ("c35c2801929c", "User.10"),
            ("ba6cc39d168d", "Cmts.User"),
        ):
            with self.subTest(content_sha=content_sha, layer=layer):
                result = derive_board_regions_from_text(
                    board(rect(layer, 0, 0, 60, 60), fp("R1", 10, 10), fp("C1", 30, 30))
                )
                self.assertEqual(result.regions[0].outline_source, "synthetic_bbox")
                self.assertEqual(result.regions[0].matched_layer, None)
                self.assertEqual(
                    result.candidate_loops[0]["policy_status"], "unapproved_alternate_candidate"
                )

    def test_off_side_documentation_geometry_is_not_claimed_as_outline(self) -> None:
        result = derive_board_regions_from_text(
            board(rect("Dwgs.User", 300, 300, 360, 360), fp("R1", 10, 10), fp("C1", 18, 14))
        )
        self.assertEqual(result.status, "derived")
        self.assertEqual(result.regions[0].outline_source, "synthetic_bbox")
        self.assertIsNone(result.regions[0].matched_layer)

    def test_empty_panel_copy_geometry_records_panel_evidence_but_not_region(self) -> None:
        result = derive_board_regions_from_text(
            board(
                rect("Edge.Cuts", 0, 0, 40, 40),
                rect("Edge.Cuts", 80, 0, 120, 40),
                fp("R1", 10, 10),
                fp("C1", 25, 25),
            )
        )
        self.assertEqual(len(result.regions), 1)
        self.assertTrue(result.panel_evidence)
        self.assertEqual(result.regions[0].matched_loop_bbox.max_x, 40)

    def test_nested_trusted_loops_do_not_duplicate_populated_regions(self) -> None:
        result = derive_board_regions_from_text(
            board(
                rect("Edge.Cuts", 0, 0, 100, 50),
                rect("Edge.Cuts", 2, 2, 45, 48),
                rect("Edge.Cuts", 55, 2, 98, 48),
                fp("A1", 8, 8),
                fp("A2", 30, 30),
                fp("B1", 65, 8),
                fp("B2", 88, 30),
            )
        )
        self.assertEqual(len(result.regions), 2)
        self.assertEqual(sorted(region.footprint_count for region in result.regions), [2, 2])
        self.assertNotIn(100, [region.bbox.max_x for region in result.regions])

    def test_close_populated_panel_copies_partition_by_trusted_loops_not_distance(self) -> None:
        result = derive_board_regions_from_text(
            board(
                rect("Edge.Cuts", 0, 0, 35, 35),
                rect("Edge.Cuts", 38, 0, 73, 35),
                fp("A1", 8, 8),
                fp("A2", 24, 24),
                fp("B1", 46, 8),
                fp("B2", 62, 24),
            )
        )
        self.assertEqual(len(result.regions), 2)
        self.assertTrue(result.panel_evidence)
        self.assertEqual(
            [r.outline_source for r in result.regions], ["auto_edge_cuts", "auto_edge_cuts"]
        )

    def test_sparse_single_board_without_trusted_partition_is_not_split_by_proximity(self) -> None:
        result = derive_board_regions_from_text(
            board(fp("A1", 0, 0), fp("A2", 120, 0), fp("A3", 240, 0))
        )
        self.assertEqual(len(result.regions), 1)
        self.assertEqual(result.regions[0].outline_source, "synthetic_bbox")
        self.assertGreater(result.regions[0].bbox.width, 240)

    def test_open_fragmented_outline_uses_labeled_synthetic_fallback(self) -> None:
        result = derive_board_regions_from_text(
            board(
                '  (gr_line (start 0 0) (end 50 0) (layer "Edge.Cuts"))',
                '  (gr_line (start 50 0) (end 50 50) (layer "Edge.Cuts"))',
                fp("R1", 10, 10),
                fp("C1", 24, 20),
            )
        )
        self.assertEqual(result.regions[0].outline_source, "synthetic_bbox")
        self.assertEqual(result.regions[0].reason_code, "no_trusted_closed_loop_synthetic_bbox")
        self.assertEqual(result.closed_loops_by_layer, {})

    def test_rotated_footprint_pad_coordinates_define_population_extent(self) -> None:
        text = board(
            fp_custom("J1", 10, 10, [(0, 0), (0, 10)], rot=90),
            fp_custom("J2", 20, 10, [(0, 0), (0, 10)], rot=90),
        )
        result = derive_board_regions_from_text(text)
        bbox = result.regions[0].populated_bbox
        self.assertLessEqual(bbox.min_x, 0.000001)
        self.assertEqual(result.total_pads, 4)

    def test_dnp_only_board_is_rejected_for_population(self) -> None:
        result = derive_board_regions_from_text(
            board(
                rect("Edge.Cuts", 0, 0, 50, 50),
                fp("DNP1", 10, 10, dnp=True),
                fp("DNP2", 20, 20, dnp=True),
            )
        )
        self.assertEqual(result.status, "no_populated_region")
        self.assertEqual(result.total_footprints, 0)

    def test_dnp_text_in_ordinary_footprint_name_does_not_exclude_population(self) -> None:
        result = derive_board_regions_from_text(
            board(fp("Package:DNP-compatible", 10, 10), fp("R2", 20, 20))
        )
        self.assertEqual(result.status, "derived")
        self.assertEqual(result.total_footprints, 2)

    def test_nonrectangular_polygon_uses_point_containment_not_bbox(self) -> None:
        triangle = '  (gr_poly (pts (xy 0 0) (xy 50 0) (xy 0 50)) (layer "Edge.Cuts"))'
        result = derive_board_regions_from_text(board(triangle, fp("IN1", 8, 8), fp("IN2", 12, 10)))
        self.assertEqual(result.regions[0].outline_source, "auto_edge_cuts")
        outside = derive_board_regions_from_text(
            board(triangle, fp("OUT1", 45, 45), fp("OUT2", 40, 42))
        )
        self.assertEqual(outside.regions[0].outline_source, "synthetic_bbox")

    def test_branched_even_degree_documentation_cruft_is_rejected_as_loop(self) -> None:
        branched = "\n".join(
            [
                '  (gr_line (start 0 0) (end 50 0) (layer "Edge.Cuts"))',
                '  (gr_line (start 50 0) (end 50 50) (layer "Edge.Cuts"))',
                '  (gr_line (start 50 50) (end 0 50) (layer "Edge.Cuts"))',
                '  (gr_line (start 0 50) (end 0 0) (layer "Edge.Cuts"))',
                '  (gr_line (start 0 0) (end 50 50) (layer "Edge.Cuts"))',
                '  (gr_line (start 50 50) (end 0 0) (layer "Edge.Cuts"))',
            ]
        )
        result = derive_board_regions_from_text(board(branched, fp("R1", 10, 10), fp("C1", 20, 20)))
        self.assertEqual(result.closed_loops_by_layer, {})
        self.assertEqual(result.regions[0].outline_source, "synthetic_bbox")
        self.assertIn(
            "not_simple_cycle", {row.get("reason_code") for row in result.candidate_loops}
        )

    def test_distant_copper_cruft_does_not_inflate_synthetic_region(self) -> None:
        distant_track = (
            '  (segment (start 1000 1000) (end 1100 1000) (width 0.25) (layer "F.Cu") (net 1))'
        )
        result = derive_board_regions_from_text(
            board(fp("R1", 10, 10), fp("R2", 25, 25), distant_track)
        )
        region = result.regions[0]
        self.assertEqual(region.outline_source, "synthetic_bbox")
        self.assertLess(region.bbox.max_x, 100)
        self.assertEqual(region.evidence["discarded_distant_support_point_count"], 2)

    def test_edge_cuts_hole_is_not_panel_evidence(self) -> None:
        hole = '  (gr_circle (center 25 25) (end 27 25) (layer "Edge.Cuts"))'
        result = derive_board_regions_from_text(
            board(
                rect("Edge.Cuts", 0, 0, 50, 50),
                hole,
                fp("R1", 10, 10),
                fp("R2", 35, 35),
            )
        )
        self.assertEqual(result.regions[0].outline_source, "auto_edge_cuts")
        self.assertFalse(result.panel_evidence)
        self.assertEqual(result.evidence["panel_evidence_reason"], "no_distinct_panel_geometry")

    def test_cubic_graphic_curve_uses_bezier_geometry(self) -> None:
        curved_outline = "\n".join(
            [
                '  (gr_curve (pts (xy 0 0) (xy 0 -20) (xy 50 -20) (xy 50 0)) (layer "Edge.Cuts"))',
                '  (gr_line (start 50 0) (end 50 50) (layer "Edge.Cuts"))',
                '  (gr_line (start 50 50) (end 0 50) (layer "Edge.Cuts"))',
                '  (gr_line (start 0 50) (end 0 0) (layer "Edge.Cuts"))',
            ]
        )
        result = derive_board_regions_from_text(
            board(curved_outline, fp("R1", 10, 10), fp("R2", 35, 35))
        )
        region = result.regions[0]
        self.assertEqual(region.outline_source, "auto_edge_cuts")
        self.assertGreater(region.bbox.min_y, -16)
        self.assertLess(region.bbox.min_y, -14)

    def test_mechanically_empty_board_is_rejected(self) -> None:
        result = derive_board_regions_from_text(board(rect("Edge.Cuts", 0, 0, 10, 10)))
        self.assertEqual(result.status, "no_populated_region")
        self.assertEqual(result.reason_code, "no_region_meets_population_threshold")
        self.assertEqual(result.total_footprints, 0)

    def test_malformed_and_non_kicad_inputs_fail_safely(self) -> None:
        malformed = derive_board_regions_from_text("(kicad_pcb (version 20240108) (footprint")
        self.assertEqual(malformed.status, "invalid_input")
        self.assertEqual(malformed.reason_code, "malformed_kicad_s_expression")
        non_kicad = derive_board_regions_from_text("<eagle><drawing><board/></drawing></eagle>")
        self.assertEqual(non_kicad.status, "invalid_input")
        self.assertEqual(non_kicad.reason_code, "not_kicad_s_expression")

    def test_output_is_deterministic_and_input_fingerprint_is_stable(self) -> None:
        text = board(rect("Cmts.User", 0, 0, 50, 50), fp("R1", 10, 10), fp("C1", 25, 25))
        first = derive_board_regions_from_text(text).to_dict()
        second = derive_board_regions_from_text(text).to_dict()
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(first["input_sha256"], hashlib.sha256(text.encode("utf-8")).hexdigest())

    def test_approval_is_bound_to_exact_input_sha256(self) -> None:
        original = derive_board_regions_from_text(
            board(rect("Cmts.User", 0, 0, 50, 50), fp("R1", 10, 10), fp("R2", 20, 20))
        )
        loop_id = next(row["loop_id"] for row in original.candidate_loops if "loop_id" in row)
        approval = AlternateLoopApproval(
            input_sha256=original.input_sha256,
            loop_ids=(loop_id,),
            provenance="fixture-human-review/v1",
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            derive_board_regions_from_text(
                board(rect("Cmts.User", 0, 0, 50, 50), fp("R1", 11, 10), fp("R2", 20, 20)),
                alternate_loop_approval=approval,
            )

    def test_threshold_and_config_behavior(self) -> None:
        text = board(rect("Edge.Cuts", 0, 0, 50, 50), fp("R1", 10, 10), fp("C1", 25, 25))
        strict_population = derive_board_regions_from_text(
            text, config=RegionDerivationConfig(min_footprints=3)
        )
        self.assertEqual(strict_population.status, "no_populated_region")
        strict_loop = derive_board_regions_from_text(
            text, config=RegionDerivationConfig(loop_area_max_ratio=0.01)
        )
        self.assertEqual(strict_loop.status, "derived")
        self.assertEqual(strict_loop.regions[0].outline_source, "synthetic_bbox")

    def test_fixture_integration_from_repository_kicad_board(self) -> None:
        fixture = Path("tests/fixtures/stage0/cad/kicad_native/controller.kicad_pcb")
        result = derive_board_regions(fixture)
        self.assertEqual(result.status, "derived")
        self.assertEqual(result.regions[0].outline_source, "auto_edge_cuts")
        self.assertEqual(result.regions[0].matched_layer, "Edge.Cuts")
        self.assertIsNotNone(result.input_sha256)

    def test_path_read_failure_is_structured(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = derive_board_regions(Path(directory) / "missing.kicad_pcb")
        self.assertEqual(result.status, "invalid_input")
        self.assertEqual(result.reason_code, "board_read_failed")


if __name__ == "__main__":
    unittest.main()
