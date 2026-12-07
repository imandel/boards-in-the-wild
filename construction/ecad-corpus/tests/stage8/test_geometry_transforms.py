from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from ecad_corpus.schema.ids import derive_id
from ecad_corpus.stage8.contracts import SCHEMAS
from ecad_corpus.stage8.geometry import (
    GEOMETRY_COORDINATE_CONVENTION,
    GEOMETRY_IMPLEMENTATION_VERSION,
    edge_bbox,
    edge_bbox_with_source,
    graphic_edge_bbox,
    parse_component_geometry,
)
from ecad_corpus.stage8.transforms import (
    RENDER_FRAME_EXACT_TOLERANCE_MM,
    RENDER_FRAME_MIL_TOLERANCE_MM,
    board_svg_affine_to_render_matrix,
    board_to_render_matrix,
    homography_from_json,
    multiply,
    project_polygon,
    transform_point,
)

BOARD = '''(kicad_pcb (version 20240108)
  (gr_rect (start 10 20) (end 110 70) (layer "Edge.Cuts"))
  (footprint "Pkg:R_0603-DNP-compatible" (layer "F.Cu") (at 20 30 90)
    (property "Reference" "R1") (property "Value" "10k")
    (fp_rect (start -2 -1) (end 2 1) (layer "F.Fab"))
    (fp_arc (start -2 0) (mid 0 -2) (end 2 0) (layer "F.Fab"))
    (fp_rect (start -3 -2) (end 3 2) (layer "F.CrtYd"))
    (fp_rect (start -2.2 -1.2) (end 2.2 1.2) (layer "F.SilkS"))
    (pad "1" smd rect (at -1 0) (size 1 1) (layers "F.Cu")))
  (footprint "Pkg:C" (layer "B.Cu") (at 50 40)
    (property "Reference" "C1") (property "DNP" "yes")
    (fp_rect (start -1 -2) (end 1 2) (layer "B.Fab"))
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "B.Cu")))
)'''


def metadata(*, side: str = "F", width: int = 200, height: int = 100) -> dict[str, object]:
    return {
        "schema_version": "unified-registration-render-metadata/v1",
        "render_policy": "mask_silk_edge_boardfit_v1",
        "side": side,
        "svg_viewbox": "0 0 100 50",
        "svg_width": "100mm",
        "svg_height": "50mm",
        "source_raster_size": [width, height],
        "content_crop_xywh": [0, 0, width, height],
        "resize_scale": 2.0,
        "resized_size": [width * 2, height * 2],
        "pad_xy": [10, 20],
        "canvas_size": max(500, width * 2 + 20, height * 2 + 40),
        "flip_x": side == "B",
    }


def test_parses_all_geometry_sources_and_exact_dnp_without_category_fallback() -> None:
    components, geometries = parse_component_geometry(
        BOARD, normalized_sha256="ab" * 32, source_format="Eagle"
    )
    assert [row.reference for row in components] == ["R1", "C1"]
    assert components[0].cad_expected_population == "expected_present"
    assert components[1].cad_expected_population == "expected_absent_dnp"
    assert all(row.category_name is None for row in components)
    assert all(row.category_status == "unmapped_no_fallback" for row in components)
    sources = {row.geometry_source for row in geometries}
    assert sources == {"fab", "courtyard", "silk", "pad"}
    assert all(not row.body_geometry_authority for row in geometries)
    arc = next(row for row in geometries if row.source_primitive == "fp_arc")
    assert not arc.geometry_valid and not arc.body_geometry_authority
    assert len({row.geometry_id for row in geometries}) == len(geometries)
    assert {row.electrical_pad_number for row in geometries if row.geometry_source == "pad"} == {"1"}
    assert all(
        row.electrical_pad_number is None for row in geometries if row.geometry_source != "pad"
    )
    with_count_summary = BOARD.replace("(gr_rect", "(modules 2)\n  (gr_rect", 1)
    counted_components, _ = parse_component_geometry(
        with_count_summary, normalized_sha256="ac" * 32, source_format="KiCad"
    )
    assert [row.reference for row in counted_components] == ["R1", "C1"]


def test_component_geometry_schema_versions_the_coordinate_convention() -> None:
    schema = SCHEMAS["component_geometries"]
    assert "geometry_implementation_version" in schema.names
    assert "coordinate_convention" in schema.names
    assert "electrical_pad_number" in schema.names
    assert schema.metadata[b"ecad_corpus.table_schema_version"] == b"ecad-corpus.stage8.component_geometries/v3"


def test_duplicate_pad_numbers_remain_distinct_physical_geometries() -> None:
    board = '''(kicad_pcb
      (footprint "Pkg:Thermal" (layer "F.Cu") (at 10 20)
        (property "Reference" "U1")
        (pad "1" smd rect (at -1 0) (size 1 1) (layers "F.Cu"))
        (pad "1" smd rect (at 1 0) (size 1 1) (layers "F.Cu"))))'''
    _, geometries = parse_component_geometry(
        board, normalized_sha256="cd" * 32, source_format="KiCad"
    )
    assert len(geometries) == 2
    assert len({row.geometry_id for row in geometries}) == 2
    assert [row.electrical_pad_number for row in geometries] == ["1", "1"]


def test_stable_ids_across_kicad_versions_and_malformed_is_failure() -> None:
    old = BOARD.replace("20240108", "20171130").replace("(footprint", "(module")
    first, _ = parse_component_geometry(BOARD, normalized_sha256="11" * 32, source_format="KiCad")
    again, _ = parse_component_geometry(BOARD, normalized_sha256="11" * 32, source_format="KiCad")
    assert [row.component_id for row in first] == [row.component_id for row in again]
    parsed_old, _ = parse_component_geometry(old, normalized_sha256="22" * 32, source_format="Eagle")
    assert [row.reference for row in parsed_old] == ["R1", "C1"]
    with pytest.raises(ValueError, match="malformed_unbalanced_kicad"):
        parse_component_geometry(BOARD[:-1], normalized_sha256="33" * 32, source_format="KiCad")
    missing_at = '(kicad_pcb (footprint "R" (layer "F.Cu") (pad "1" smd rect (at 2 3) (size 1 1))))'
    with pytest.raises(ValueError, match="component_missing_at"):
        parse_component_geometry(missing_at, normalized_sha256="44" * 32, source_format="KiCad")


def test_non_square_meet_crop_resize_pad_and_single_b_flip() -> None:
    front, details = board_to_render_matrix((10, 20, 110, 70), metadata(width=300, height=300), side="F")
    # 100x50 viewBox into 300x300 uses scale 3 and y letterbox 75, never y-stretch 6.
    assert details["meet_scale"] == 3
    assert transform_point(front, (10, 20)) == pytest.approx((10, 170))
    back, back_details = board_to_render_matrix((10, 20, 110, 70), metadata(side="B", width=300, height=300), side="B")
    assert back_details["b_side_flip_count"] == 1
    assert transform_point(back, (10, 20))[0] == pytest.approx(629)
    with pytest.raises(ValueError, match="render_flip_contract_mismatch"):
        bad = {**metadata(side="B"), "flip_x": False}
        board_to_render_matrix((10, 20, 110, 70), bad, side="B")
    with pytest.raises(ValueError, match="region_boardfit_abstain"):
        bad = {**metadata(), "render_policy": "mask_silk_region_boardfit_v1"}
        board_to_render_matrix((10, 20, 110, 70), bad, side="F")


def test_only_the_assuming_path_abstains_on_a_region_boardfit_render() -> None:
    """The abstain belongs to the path that trusts the frame, not to the one that measures it.
    ``board_to_render_matrix`` takes frame-equals-extent on trust, so it must keep refusing a
    render whose frame was never fitted to the outline. The marker path derives board-mm to
    SVG from injected markers and separately requires the re-render to be decoded-pixel
    identical to the frozen render, so it has nothing to take on trust: a region render that
    is not really a board fit fails that identity check instead of being waved through here.
    """
    region = {**metadata(), "render_policy": "mask_silk_region_boardfit_v1"}
    with pytest.raises(ValueError, match="region_boardfit_abstain"):
        board_to_render_matrix((10, 20, 110, 70), region, side="F")
    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    matrix, details = board_svg_affine_to_render_matrix(identity, region, side="F")
    assert details["render_frame_validation"] == "marker_affine_rerender_parity/v1"
    # The policy was only ever deciding whether to refuse. It never altered the composition,
    # so an admitted region render composes identically to the edge render beside it.
    assert matrix == board_svg_affine_to_render_matrix(identity, metadata(), side="F")[0]
    # Every other contract the marker path does rely on still fails closed.
    with pytest.raises(ValueError, match="render_flip_contract_mismatch"):
        board_svg_affine_to_render_matrix(
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)), {**region, "flip_x": True}, side="F"
        )
    with pytest.raises(ValueError, match="unsupported_render_metadata_schema"):
        board_svg_affine_to_render_matrix(
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)), {**region, "schema_version": "other/v1"}, side="F"
        )


def test_marker_svg_affine_composes_viewbox_origin_meet_and_single_flip() -> None:
    marker_metadata = {
        **metadata(side="B", width=300, height=300),
        "svg_viewbox": "50 25 100 50",
        "svg_width": "100mm",
        "svg_height": "50mm",
        "content_crop_xywh": [0, 0, 300, 300],
        "resize_scale": 1.0,
        "resized_size": [300, 300],
        "pad_xy": [0, 0],
        "canvas_size": 300,
    }
    # Board (10, 20) maps to viewBox (50, 25). xMidYMid meet puts that at
    # source (0, 75), then the Stage-7 B-side cv2.flip maps x=0 to x=299.
    matrix, details = board_svg_affine_to_render_matrix(
        ((1, 0, 40), (0, 1, 5), (0, 0, 1)), marker_metadata, side="B"
    )
    assert transform_point(matrix, (10, 20)) == pytest.approx((299, 75))
    assert details["b_side_flip_count"] == 1
    with pytest.raises(ValueError, match="not_affine"):
        board_svg_affine_to_render_matrix(
            ((1, 0, 0), (0, 1, 0), (0.01, 0, 1)), marker_metadata, side="B"
        )


def test_edge_curve_extrema_and_render_frame_mismatch_fail_closed() -> None:
    circle = '(kicad_pcb (gr_circle (center 5 7) (end 8 7) (layer "Edge.Cuts")))'
    assert edge_bbox(circle) == pytest.approx((2, 4, 8, 10))
    arc = '(kicad_pcb (gr_arc (start 1 0) (mid 0 1) (end -1 0) (layer "Edge.Cuts")))'
    assert edge_bbox(arc) == pytest.approx((-1, 0, 1, 1))
    curve = '(kicad_pcb (gr_curve (pts (xy 0 0) (xy 0 2) (xy 2 2) (xy 2 0)) (layer "Edge.Cuts")))'
    assert edge_bbox(curve) == pytest.approx((0, 0, 2, 1.5))
    unsupported = '(kicad_pcb (gr_arc (start 0 0) (mid 1 1) (end 1 0) (angle 90) (layer "Edge.Cuts")))'
    with pytest.raises(ValueError, match="edge_cuts_arc_unsupported_syntax"):
        edge_bbox(unsupported)
    # Board extent v2: a zero-radius arc is drawn as its centre point. On its own that is
    # still no outline (a point has no extent), so the board keeps failing closed; beside a
    # real outline it just contributes its point.
    degenerate = '(kicad_pcb (gr_arc (start 4 4) (end 4 4) (angle 90) (layer "Edge.Cuts")))'
    with pytest.raises(ValueError, match="edge_cuts_missing_or_nonfinite"):
        edge_bbox(degenerate)
    with_outline = (
        '(kicad_pcb (gr_arc (start 4 4) (end 4 4) (angle 90) (layer "Edge.Cuts"))'
        ' (gr_rect (start 0 0) (end 10 5) (layer "Edge.Cuts")))'
    )
    assert edge_bbox(with_outline) == pytest.approx((0, 0, 10, 5))
    collinear = (
        '(kicad_pcb (gr_arc (start 0 0) (mid 1 0) (end 2 0) (layer "Edge.Cuts"))'
        ' (gr_rect (start 0 -1) (end 1 1) (layer "Edge.Cuts")))'
    )
    assert edge_bbox(collinear) == pytest.approx((0, -1, 2, 1))
    footprint_edge = '''(kicad_pcb
      (footprint "Outline" (layer "F.Cu") (at 0 0)
        (fp_arc (start 0 0) (mid 1 1) (end 1 0) (angle 90) (layer "Edge.Cuts"))))'''
    with pytest.raises(ValueError, match="edge_cuts_arc_unsupported_syntax"):
        edge_bbox(footprint_edge)
    combined = BOARD.replace(
        '(property "Reference" "R1")',
        '(property "Reference" "R1")\n'
        # Placed through R1's own (at 20 30 90) this lands at (50, 40)-(55, 40): an
        # interior cutout, which is what a footprint Edge.Cuts primitive usually is.
        '    (fp_line (start -10 30) (end -10 35) (layer "Edge.Cuts"))',
    )
    # An interior cutout leaves the extent alone, but it is no longer a reason to refuse
    # the whole board and fall back to a graphics-only extent.
    assert edge_bbox(combined) == pytest.approx((10, 20, 110, 70))
    assert graphic_edge_bbox(combined) == pytest.approx((10, 20, 110, 70))
    with pytest.raises(ValueError, match="render_frame_edge_extrema_mismatch"):
        # Wider than one mil, so it is a real frame mismatch and not page quantization.
        board_to_render_matrix((10, 20, 109.9, 70), metadata(), side="F")
    with pytest.raises(ValueError, match="render_frame_edge_extrema_mismatch"):
        board_to_render_matrix(
            (10, 20, 110, 70), {**metadata(), "svg_width": "100.01mm"}, side="F"
        )


def test_kicad_rotation_uses_opposite_sign_for_asymmetric_front_and_back_pads() -> None:
    board = '''(kicad_pcb
      (footprint "F" (layer "F.Cu") (at 10 10 90)
        (property "Reference" "F1")
        (pad "1" smd rect (at 2 1) (size 2 1) (layers "F.Cu")))
      (footprint "B" (layer "B.Cu") (at 30 10 -90)
        (property "Reference" "B1")
        (pad "1" smd rect (at 2 1) (size 2 1) (layers "B.Cu"))))'''
    _, geometries = parse_component_geometry(board, normalized_sha256="66" * 32, source_format="KiCad")
    pads = {row.component_id: json.loads(row.polygon_mm_json) for row in geometries if row.geometry_source == "pad"}
    # With the previous +rotation implementation these asymmetric centers were
    # (9, 12) and (31, 8), respectively: opposite physical contacts.
    centers = sorted((sum(point[0] for point in points) / 4, sum(point[1] for point in points) / 4) for points in pads.values())
    assert centers == pytest.approx([(11.0, 8.0), (29.0, 12.0)])


def test_kicad10_cli_fixture_proves_asymmetric_b_local_semantics_and_one_mirror() -> None:
    fixture = Path(__file__).parents[1] / "fixtures" / "stage8"
    board = (fixture / "kicad_b_side_asymmetric.kicad_pcb").read_text()
    exported = (fixture / "kicad_b_side_asymmetric.kicad10-cli.svg").read_text()
    components, geometries = parse_component_geometry(
        board, normalized_sha256="55" * 32, source_format="KiCad"
    )
    assert [(row.reference, row.side) for row in components] == [("B1", "B")]
    fab = next(row for row in geometries if row.geometry_source == "fab")
    local_to_board = json.loads(fab.polygon_mm_json)
    assert local_to_board == [
        [27.0, 9.0], [32.0, 9.0], [32.0, 11.0], [29.0, 11.0], [27.0, 10.0]
    ]
    svg_path = re.search(r'd="M ([^"]+) Z"', exported, re.S)
    assert svg_path is not None
    plotted = [
        (float(x) - 0.1, float(y) - 0.1)
        for x, y in re.findall(r"([0-9.]+),([0-9.]+)", svg_path[1])
    ]
    assert set(plotted) == {tuple(point) for point in local_to_board}
    matrix, details = board_to_render_matrix(
        (0, 0, 40, 20),
        {
            **metadata(side="B", width=40, height=20),
            "svg_viewbox": "0 0 40 20",
            "svg_width": "40mm",
            "svg_height": "20mm",
            "content_crop_xywh": [0, 0, 40, 20],
            "resize_scale": 1.0,
            "resized_size": [40, 20],
            "pad_xy": [0, 0],
            "canvas_size": 40,
        },
        side="B",
    )
    assert details["b_side_flip_count"] == 1
    assert transform_point(matrix, (27, 9)) == pytest.approx((12, 9))


def test_kicad10_cli_fixture_proves_front_back_pad_centers_and_board_frame_angles() -> None:
    fixture = Path(__file__).parents[1] / "fixtures" / "stage8"
    board = (fixture / "kicad_front_back_rotated_pads.kicad_pcb").read_text()
    exported = (fixture / "kicad_front_back_rotated_pads.kicad10-cli.svg").read_text()
    components, geometries = parse_component_geometry(
        board, normalized_sha256="77" * 32, source_format="KiCad"
    )
    component_by_reference = {component.reference: component.component_id for component in components}
    pads = {
        component_id: json.loads(geometry.polygon_mm_json)
        for geometry in geometries
        if geometry.geometry_source == "pad"
        for component_id in [geometry.component_id]
    }
    pad_geometries = [geometry for geometry in geometries if geometry.geometry_source == "pad"]
    assert {geometry.geometry_implementation_version for geometry in geometries} == {
        GEOMETRY_IMPLEMENTATION_VERSION
    }
    assert {geometry.coordinate_convention for geometry in geometries} == {
        GEOMETRY_COORDINATE_CONVENTION
    }
    # Geometry IDs bind the implementation and coordinate convention, so v2 IDs
    # cannot label the corrected v3 polygons.
    for geometry in pad_geometries:
        legacy_id = derive_id(
            "component_geometry",
            geometry.component_id.encode("ascii"),
            geometry.geometry_source.encode("ascii"),
            geometry.source_primitive.encode("ascii"),
            str(geometry.source_primitive_index).encode("ascii"),
            bytes.fromhex(geometry.source_primitive_sha256),
        )
        assert geometry.geometry_id != legacy_id
    expected = {
        "F1": [[9.017949, 8.566987], [12.482051, 6.566987], [12.982051, 7.433013], [9.517949, 9.433013]],
        "B1": [[27.017949, 12.566987], [30.482051, 10.566987], [30.982051, 11.433013], [27.517949, 13.433013]],
    }
    for reference, corners in expected.items():
        assert pads[component_by_reference[reference]] == [pytest.approx(corner) for corner in corners]
    # KiCad 10's real F.Cu/B.Cu paths establish every corner, including the
    # 4 mm long axis at -30 degrees. A compounded pad+footprint rotation would
    # instead make it -60 degrees.
    svg_paths = re.findall(r'd="M (.*?)Z"', exported, re.S)[:2]
    plotted = [
        [(float(x) - 0.05, float(y) - 0.05) for x, y in re.findall(r"([0-9.]+),([0-9.]+)", path)]
        for path in svg_paths
    ]
    for points, path in zip((pads[component_by_reference["F1"]], pads[component_by_reference["B1"]]), plotted, strict=True):
        assert len(path) == 4
        assert all(any(point == pytest.approx(svg_point, abs=1e-4) for point in points) for svg_point in path)
        long_axis = (points[1][0] - points[0][0], points[1][1] - points[0][1])
        assert long_axis == pytest.approx((2 * 3**0.5, -2.0), abs=1e-6)
    # Canonical B polygons remain unmirrored until the Stage-7 canvas transform.
    matrix, details = board_to_render_matrix(
        (0, 0, 40, 20),
        {
            **metadata(side="B", width=40, height=20),
            "svg_viewbox": "0 0 40 20",
            "svg_width": "40mm",
            "svg_height": "20mm",
            "content_crop_xywh": [0, 0, 40, 20],
            "resize_scale": 1.0,
            "resized_size": [40, 20],
            "pad_xy": [0, 0],
            "canvas_size": 40,
        },
        side="B",
    )
    assert details["b_side_flip_count"] == 1
    assert transform_point(matrix, (29, 12)) == pytest.approx((10, 12))


def test_homography_clip_singular_nonfinite_and_horizon_fail_closed() -> None:
    identity = homography_from_json("[[1,0,0],[0,1,0],[0,0,1]]")
    result = project_polygon([(1, 1), (3, 1), (3, 3), (1, 3)], identity, image_width=5, image_height=5)
    assert json.loads(result["projected_bbox_xywh_json"]) == [1.0, 1.0, 2.0, 2.0]
    with pytest.raises(ValueError, match="out_of_frame"):
        project_polygon([(-1, 1), (3, 1), (3, 3), (-1, 3)], identity, image_width=5, image_height=5)
    with pytest.raises(ValueError, match="accepted_homography_singular"):
        homography_from_json("[[1,0,0],[0,1,0],[0,0,0]]")
    with pytest.raises(ValueError, match="nonfinite"):
        homography_from_json([[1, 0, 0], [0, float("nan"), 0], [0, 0, 1]])
    horizon = homography_from_json([[1, 0, 0], [0, 1, 0], [1, 0, -2]])
    with pytest.raises(ValueError, match="crosses_horizon"):
        project_polygon([(1, 1), (3, 1), (3, 3), (1, 3)], horizon, image_width=50, image_height=50)
    assert multiply(identity, identity) == identity


def test_a_mil_quantized_render_frame_is_accepted_and_a_larger_mismatch_is_not() -> None:
    """Stage-7 frames are whole mils, so a metric board misses exact parity by up to one mil."""
    frame = 84.9884  # 3346 mil, the frame kicad-cli emits for an 85 mm board edge
    metadata = {
        "schema_version": "unified-registration-render-metadata/v1",
        "render_policy": "mask_silk_edge_boardfit_v1",
        "side": "F",
        "svg_viewbox": f"0 0 {frame} {frame}",
        "svg_width": f"{frame}mm",
        "svg_height": f"{frame}mm",
        "source_raster_size": [1000, 1000],
        "content_crop_xywh": [0, 0, 1000, 1000],
        "resize_scale": 1.0,
        "resized_size": [1000, 1000],
        "pad_xy": [0, 0],
        "canvas_size": 1000,
        "flip_x": False,
    }
    _, details = board_to_render_matrix((0, 0, 85, 85), metadata, side="F")
    assert details["render_frame_tolerance_mm"] == RENDER_FRAME_MIL_TOLERANCE_MM
    assert details["render_frame_extent_residual_mm"] == pytest.approx([0.0116, 0.0116])
    # The superseded exact gate is still reachable, and still refuses the same board.
    with pytest.raises(ValueError, match="render_frame_edge_extrema_mismatch"):
        board_to_render_matrix(
            (0, 0, 85, 85),
            metadata,
            side="F",
            render_frame_tolerance_mm=RENDER_FRAME_EXACT_TOLERANCE_MM,
        )
    # One mil is the quantum, not a licence: two mils is a real mismatch.
    with pytest.raises(ValueError, match="render_frame_edge_extrema_mismatch"):
        board_to_render_matrix((0, 0, 85 + 2 * RENDER_FRAME_MIL_TOLERANCE_MM, 85), metadata, side="F")

def test_legacy_angle_arc_sweeps_the_way_kicad_sweeps_it() -> None:
    """Pin the legacy centre/endpoint/sweep arc, and pin its direction.
    Each fixture's expected bbox is wrong under the opposite sign convention, which is the
    only thing that makes them worth writing: a mirrored bulge still parses, still looks
    like an arc, and silently moves every component on the board.
    """
    # Centre (0, 0), endpoint (1, 0), swept 180 degrees. The bulge is the whole answer:
    # the chord's own bbox is flat, so the y extent comes only from the 90-degree axis
    # crossing. Under the opposite sign this is (-1, -1, 1, 0).
    half = '(kicad_pcb (gr_arc (start 0 0) (end 1 0) (angle 180) (layer "Edge.Cuts")))'
    assert edge_bbox(half) == pytest.approx((-1, 0, 1, 1))
    # The same arc swept the other way, which must give the mirrored extent.
    assert edge_bbox(half.replace("(angle 180)", "(angle -180)")) == pytest.approx((-1, -1, 1, 0))
    # A quarter sweep crosses no axis, so the endpoints alone decide it.
    quarter = '(kicad_pcb (gr_arc (start 0 0) (end 2 0) (angle 90) (layer "Edge.Cuts")))'
    assert edge_bbox(quarter) == pytest.approx((0, 0, 2, 2))
    # A sweep of a full turn is a circle regardless of where it starts.
    turn = '(kicad_pcb (gr_arc (start 5 7) (end 8 7) (angle 360) (layer "Edge.Cuts")))'
    assert edge_bbox(turn) == pytest.approx((2, 4, 8, 10))
    # Observed on a real board: a rounded corner whose centre is above its endpoint.
    corner = '(kicad_pcb (gr_arc (start 68 112) (end 68 115) (angle 90) (layer "Edge.Cuts") (width 0.15)))'
    assert edge_bbox(corner) == pytest.approx((65, 112, 68, 115))
    # A corner of the KiCad 5 board behind stage7_relation_6e1e, whose outline closes only
    # under this direction: the arc's far endpoint is exactly (104.14, 73.66), which is
    # where that board's adjacent Edge.Cuts line ends. The opposite sweep would put it at
    # (104.14, 68.58), meeting nothing and leaving the outline open.
    rounded = (
        "(kicad_pcb (gr_arc (start 104.14 71.12) (end 101.6 71.12) (angle -90)"
        ' (layer "Edge.Cuts") (width 0.05)))'
    )
    assert edge_bbox(rounded) == pytest.approx((101.6, 71.12, 104.14, 73.66))
    # Legacy and modern arcs in one outline both contribute their true extrema.
    mixed = (
        "(kicad_pcb "
        '(gr_arc (start 0 0) (end 1 0) (angle 180) (layer "Edge.Cuts")) '
        '(gr_arc (start 4 0) (mid 5 -1) (end 6 0) (layer "Edge.Cuts")))'
    )
    assert edge_bbox(mixed) == pytest.approx((-1, -1, 6, 1))

def test_footprint_hosted_outline_is_measured_after_placement() -> None:
    """Pin the placed-footprint extent, and pin that it is placed before it is measured.
    Eagle conversion and outline-as-a-part templates put the entire outline inside a
    footprint, where the coordinates mean nothing until the footprint's own ``(at x y rot)``
    is applied. An unrotated fixture passes under either order and proves nothing, so every
    case here is rotated.
    """
    def outline(rotation: float, primitive: str) -> str:
        return (
            "(kicad_pcb (footprint \"Outline\" (layer \"F.Cu\") "
            f'(at 100 50 {rotation:g}) {primitive}))'
        )
    rect = '(fp_rect (start -10 -5) (end 10 5) (layer "Edge.Cuts"))'
    assert edge_bbox(outline(0, rect)) == pytest.approx((90, 45, 110, 55))
    # A quarter turn swaps the extent. Measuring before placement would keep it 20 by 10.
    assert edge_bbox(outline(90, rect)) == pytest.approx((95, 40, 105, 60))
    # At 45 degrees the corners must be formed in footprint-local coordinates first. Placing
    # the two stored opposite corners and re-forming an axis-aligned rectangle from them
    # would give a height of 7.07 instead of 21.21.
    half = 15 / math.sqrt(2)
    assert edge_bbox(outline(45, rect)) == pytest.approx(
        (100 - half, 50 - half, 100 + half, 50 + half)
    )
    # A circle's radius survives rotation, so its extrema stay on the board axes.
    circle = '(fp_circle (center 4 0) (end 7 0) (layer "Edge.Cuts"))'
    assert edge_bbox(outline(90, circle)) == pytest.approx((97, 43, 103, 49))
    # The legacy sweep keeps its sign through placement, because placement is a rotation.
    arc = '(fp_arc (start 0 0) (end 10 0) (angle 90) (layer "Edge.Cuts"))'
    assert edge_bbox(outline(0, arc)) == pytest.approx((100, 50, 110, 60))
    assert edge_bbox(outline(90, arc)) == pytest.approx((100, 40, 110, 50))
    # An outline split across board graphics and a footprint is the union of both.
    split = (
        "(kicad_pcb "
        '(gr_line (start 80 50) (end 80 60) (layer "Edge.Cuts")) '
        '(footprint "Outline" (layer "F.Cu") (at 100 50 90) '
        '(fp_rect (start -10 -5) (end 10 5) (layer "Edge.Cuts"))))'
    )
    assert edge_bbox(split) == pytest.approx((80, 40, 105, 60))
def test_board_extent_source_names_the_route_that_produced_it() -> None:
    """A placed-footprint extent must never be recorded as a board-graphics one."""
    graphics = '(kicad_pcb (gr_rect (start 0 0) (end 10 5) (layer "Edge.Cuts")))'
    footprint = (
        '(kicad_pcb (footprint "Outline" (layer "F.Cu") (at 100 50 45) '
        '(fp_rect (start -10 -5) (end 10 5) (layer "Edge.Cuts"))))'
    )
    assert edge_bbox_with_source(graphics)[1] == "all_supported_edge_extrema"
    assert edge_bbox_with_source(footprint)[1] == "placed_footprint_edge_extrema"
    assert (
        edge_bbox_with_source(graphics[:-1] + footprint[len("(kicad_pcb") :])[1]
        == "all_supported_edge_extrema_with_placed_footprint_outline"
    )


def test_pad_attributes_decide_copper_without_changing_geometry_ids() -> None:
    from ecad_corpus.stage8.geometry import (
        parse_component_geometry,
        parse_component_geometry_with_pads,
    )

    board = """(kicad_pcb (version 20240108)
 (footprint "MountingHole" (layer "F.Cu") (at 5 5)
  (property "Reference" "H1")
  (pad "" np_thru_hole circle (at 0 0) (size 3 3) (drill 3) (layers "*.Cu" "*.Mask")))
 (footprint "TestPoint" (layer "F.Cu") (at 9 5)
  (property "Reference" "TP1")
  (pad "1" smd circle (at 0 0) (size 1 1) (layers "F.Cu" "F.Mask")))
 (footprint "Pin" (layer "B.Cu") (at 20 5)
  (property "Reference" "J1")
  (pad "1" thru_hole oval (at 0 0) (size 1 2) (drill oval 0.6 1.2) (layers *.Cu *.Mask))))"""
    sha = "ab" * 32
    components, geometries = parse_component_geometry(
        board, normalized_sha256=sha, source_format="KiCad"
    )
    again, same_geometries, pads = parse_component_geometry_with_pads(
        board, normalized_sha256=sha, source_format="KiCad"
    )
    assert again == components and same_geometries == geometries
    assert sorted(row["geometry_id"] for row in pads) == sorted(
        row.geometry_id for row in geometries if row.geometry_source == "pad"
    )
    by_component = {row.component_id: row.reference for row in components}
    copper = {by_component[row["component_id"]]: row["has_copper"] for row in pads}
    assert copper == {"H1": False, "TP1": True, "J1": True}
    types = {by_component[row["component_id"]]: row["pad_type"] for row in pads}
    assert types == {"H1": "np_thru_hole", "TP1": "smd", "J1": "thru_hole"}


def test_v4_reference_text_variable_renamed_copper_and_unknown_side() -> None:
    """Regression for geometry v4 on the three real-corpus shapes that v3 mishandled."""
    from ecad_corpus.schema.ids import derive_id
    from ecad_corpus.stage8.geometry import (
        GEOMETRY_IMPLEMENTATION_VERSION,
        parse_component_geometry_with_pads,
    )

    assert GEOMETRY_IMPLEMENTATION_VERSION == "stage8-kicad-component-geometry/v4"
    sha = "cd" * 32
    # Allegro import: a hidden Fab "${REFERENCE}" property follows the real designator.
    allegro = """(kicad_pcb (version 20240108)
 (footprint "" (layer "F.Cu") (at 10 10)
  (property "Reference" "R29" (at 0 0) (layer "F.SilkS"))
  (property "Value" "" (at 0 0) (layer "F.Fab"))
  (property "Reference" "${REFERENCE}" (at 0 0) (layer "F.Fab") (hide yes))
  (pad "1" smd rect (at -1 0) (size 1 1) (layers "F.Cu"))
  (pad "2" smd rect (at 1 0) (size 1 1) (layers "F.Cu"))))"""
    components, _, _ = parse_component_geometry_with_pads(
        allegro, normalized_sha256=sha, source_format="Allegro"
    )
    assert [row.reference for row in components] == ["R29"]
    # Component identity keeps the v3 key, so IDs do not move between geometry versions.
    assert components[0].component_id == derive_id(
        "component", bytes.fromhex(sha), b"Allegro", b"${REFERENCE}", b"1"
    )
    # KiCad 4 renamed copper layers; plus one footprint on no copper side at all.
    legacy = """(kicad_pcb (version 4) (host pcbnew 4.0.2-stable)
  (layers (0 Front signal) (1 Inner1 signal) (31 Back signal) (37 F.SilkS user))
  (module SMD0402 (layer Back) (at 5 5)
    (fp_text reference C9 (at 0 0) (layer B.SilkS))
    (pad 1 smd rect (at -0.5 0) (size 0.5 0.5) (layers Back B.Paste B.Mask))
    (pad 2 smd rect (at 0.5 0) (size 0.5 0.5) (layers Back B.Paste B.Mask)))
  (module Odd (layer Inner1) (at 9 9)
    (fp_text reference X1 (at 0 0) (layer F.SilkS))
    (pad 1 smd rect (at 0 0) (size 0.5 0.5) (layers Inner1))))"""
    components, geometries, pads = parse_component_geometry_with_pads(
        legacy, normalized_sha256=sha, source_format="KiCad"
    )
    sides = {row.reference: row.side for row in components}
    assert sides == {"C9": "B", "X1": "UNKNOWN"}
    c9 = next(row.component_id for row in components if row.reference == "C9")
    assert {row.component_id for row in geometries} == {c9}  # no geometry for the unknown side
    assert all(row["has_copper"] for row in pads)
    assert {row["copper_layers_json"] for row in pads} == {'["B.Cu"]'}
