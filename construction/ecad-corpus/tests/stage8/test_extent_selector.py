from __future__ import annotations

import json

import pytest

from ecad_corpus.stage8.extent_selector import (
    BODY,
    INSTANCE,
    _is_mated_receptacle,
    select_extents,
)
from ecad_corpus.stage8.geometry import parse_component_geometry


def board(footprint: str, primitives: str, pads: str = "", *, rotation: float = 0) -> str:
    return f'''(kicad_pcb
      (footprint "{footprint}" (layer "F.Cu") (at 10 10 {rotation})
        (property "Reference" "J1") {primitives} {pads}))'''


def selected(text: str):
    components, geometries = parse_component_geometry(
        text, normalized_sha256="11" * 32, source_format="Eagle"
    )
    return select_extents(
        components[0].__dict__
        if hasattr(components[0], "__dict__")
        else {name: getattr(components[0], name) for name in components[0].__dataclass_fields__},
        geometries,
    )


def polygon(candidate):
    return json.loads(candidate.polygon_mm_json) if candidate.polygon_mm_json else None


def test_closed_fab_body_and_pad_land_envelope_keep_authority_separate() -> None:
    body, instance = selected(
        board(
            "Pkg:IC",
            '(fp_rect (start -2 -1) (end 2 1) (layer "F.Fab"))',
            '(pad "1" smd rect (at 4 0) (size 1 1) (layers "F.Cu"))',
        )
    )
    assert body.semantics == BODY and body.status == "candidate"
    assert body.selector_source == "closed_fab_contour"
    assert polygon(body) == [[8.0, 9.0], [12.0, 9.0], [12.0, 11.0], [8.0, 11.0]]
    assert instance.semantics == INSTANCE == "body_plus_pad_land_envelope_candidate"
    assert instance.status == "candidate"
    assert max(point[0] for point in polygon(instance)) == pytest.approx(14.5)
    assert "pad_lands_proxy_not_physical_leads" in instance.selector_checks
    assert not body.body_geometry_authority and not body.instance_geometry_authority
    assert not instance.body_geometry_authority and not instance.instance_geometry_authority


def test_mixed_closed_and_open_fab_includes_open_housing_evidence() -> None:
    # Regression for crop02: a closed Fab symbol must not cause the open body outline
    # to disappear from the candidate.
    primitives = """
      (fp_rect (start -.5 -.5) (end .5 .5) (layer "F.Fab"))
      (fp_line (start -3 -2) (end 3 -2) (layer "F.Fab"))
      (fp_line (start 3 -2) (end 3 2) (layer "F.Fab"))
      (fp_arc (start 3 2) (mid 0 4) (end -3 2) (layer "F.Fab"))
      (fp_line (start -3 2) (end -3 -2) (layer "F.Fab"))"""
    body, _ = selected(board("Pkg:IC", primitives))
    assert body.status == "candidate"
    assert body.selector_source == "closed_fab_contour_plus_open_primitives"
    assert "supported_open_line_arc_curve_geometry" in body.selector_checks
    assert max(point[1] for point in polygon(body)) == pytest.approx(14.0)


def test_pad_replica_closed_rows_stay_excluded_when_open_fab_exists() -> None:
    pads = '(pad "1" smd rect (at -2 0) (size 1 1) (layers "F.Cu"))'
    primitives = """
      (fp_rect (start -2.5 -.5) (end -1.5 .5) (layer "F.Fab"))
      (fp_line (start 0 0) (end 3 0) (layer "F.Fab"))
      (fp_line (start 3 0) (end 1.5 2) (layer "F.Fab"))
      (fp_line (start 1.5 2) (end 0 0) (layer "F.Fab"))"""
    body, _ = selected(board("Pkg:IC", primitives, pads))
    assert body.status == "candidate"
    assert body.selector_source == "open_fab_primitives"
    assert "closed_fab_pad_replica_rejected" in body.selector_checks
    assert min(point[0] for point in polygon(body)) == pytest.approx(10.0)


def test_line_loop_arc_extrema_and_connector_housing_are_candidates() -> None:
    primitives = """
      (fp_line (start -3 -2) (end 3 -2) (layer "F.Fab"))
      (fp_line (start 3 -2) (end 3 2) (layer "F.Fab"))
      (fp_arc (start 3 2) (mid 0 4) (end -3 2) (layer "F.Fab"))
      (fp_line (start -3 2) (end -3 -2) (layer "F.Fab"))"""
    body, instance = selected(
        board(
            "Connector:USB-C",
            primitives,
            '(pad "A1" smd rect (at 0 0 90) (size 1 3) (layers "F.Cu"))',
        )
    )
    assert body.status == instance.status == "candidate"
    assert body.selector_source == "open_fab_primitives"
    assert max(point[1] for point in polygon(body)) == pytest.approx(14.0)
    assert instance.selector_source == "housing_plus_pad_land_envelope"
    assert (
        "connector_housing_proven_by_open_fab_hull_encloses_origin_and_exceeds_largest_pad_land"
        in instance.selector_checks
    )


def test_connector_closed_housing_accepts_signal_pads_outside_body() -> None:
    primitives = '(fp_rect (start -4 -2) (end 4 2) (layer "F.Fab"))'
    pads = '(pad "1" smd rect (at 5 0) (size 1 1) (layers "F.Cu")) (pad "2" smd rect (at 6 0) (size 1 1) (layers "F.Cu"))'
    body, instance = selected(board("Connector:JST", primitives, pads))
    assert body.status == instance.status == "candidate"
    assert (
        "connector_housing_proven_by_closed_fab_encloses_origin_and_exceeds_largest_pad_land"
        in body.selector_checks
    )


def test_connector_tiny_closed_marker_and_open_fragment_refuse() -> None:
    primitives = """
      (fp_rect (start -.1 -.1) (end .1 .1) (layer "F.Fab"))
      (fp_line (start -3 -2) (end 3 2) (layer "F.Fab"))"""
    pads = '(pad "1" smd rect (at 3 0) (size 1 1) (layers "F.Cu"))'
    body, instance = selected(board("Connector:JST", primitives, pads))
    assert body.status == "refused"
    assert instance.status == "candidate"
    assert instance.selector_source == "pad_land_only_proxy"
    assert body.refusal_reason == "connector_no_fab_housing"
    assert "connector_closed_fab_housing_not_larger_than_largest_pad_land" in body.selector_checks


def test_connector_open_hull_accepts_fragmented_outline() -> None:
    primitives = """
      (fp_line (start -3 -2) (end 3 -2) (layer "F.Fab"))
      (fp_line (start 3 -2) (end 3 2) (layer "F.Fab"))
      (fp_line (start -3 2) (end -3 -2) (layer "F.Fab"))"""
    body, instance = selected(
        board(
            "Connector:USB-C", primitives, '(pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu"))'
        )
    )
    assert body.status == instance.status == "candidate"
    assert (
        "connector_housing_proven_by_open_fab_hull_encloses_origin_and_exceeds_largest_pad_land"
        in body.selector_checks
    )


def test_connector_lone_open_fragment_refuses_without_closed_housing() -> None:
    body, instance = selected(
        board("Connector:JST", '(fp_line (start -3 -2) (end 3 2) (layer "F.Fab"))')
    )
    assert body.status == instance.status == "refused"
    assert body.refusal_reason == instance.refusal_reason == "connector_no_fab_housing"
    assert "connector_housing_not_proven" in body.selector_checks


def test_connector_tiny_open_marker_cycle_refuses_even_with_external_pads() -> None:
    marker = """
      (fp_line (start -.1 -.1) (end .1 -.1) (layer "F.Fab"))
      (fp_line (start .1 -.1) (end .1 .1) (layer "F.Fab"))
      (fp_line (start .1 .1) (end -.1 .1) (layer "F.Fab"))
      (fp_line (start -.1 .1) (end -.1 -.1) (layer "F.Fab"))"""
    pads = '(pad "1" smd rect (at 3 0) (size 1 1) (layers "F.Cu"))'
    body, instance = selected(board("Connector:JST", marker, pads))
    assert body.status == "refused"
    assert instance.status == "candidate"
    assert instance.selector_source == "pad_land_only_proxy"
    assert body.refusal_reason == "connector_no_fab_housing"
    assert (
        "connector_open_fab_hull_housing_not_larger_than_largest_pad_land" in body.selector_checks
    )


def test_connector_tiny_open_marker_cycle_without_pads_refuses() -> None:
    marker = """
      (fp_line (start -.1 -.1) (end .1 -.1) (layer "F.Fab"))
      (fp_line (start .1 -.1) (end .1 .1) (layer "F.Fab"))
      (fp_line (start .1 .1) (end -.1 .1) (layer "F.Fab"))
      (fp_line (start -.1 .1) (end -.1 -.1) (layer "F.Fab"))"""
    body, instance = selected(board("Connector:JST", marker))
    assert body.status == instance.status == "refused"
    assert "connector_open_fab_hull_housing_no_pad_lands" in body.selector_checks


def test_connector_open_cycle_without_pads_abstains() -> None:
    shell = """
      (fp_line (start -3 -2) (end 3 -2) (layer "F.Fab"))
      (fp_line (start 3 -2) (end 3 2) (layer "F.Fab"))
      (fp_line (start 3 2) (end -3 2) (layer "F.Fab"))
      (fp_line (start -3 2) (end -3 -2) (layer "F.Fab"))"""
    body, instance = selected(board("Connector:JST", shell))
    assert body.status == instance.status == "refused"
    assert "connector_open_fab_hull_housing_no_pad_lands" in body.selector_checks


def test_fab_pad_replicas_and_no_body_connector_refuse() -> None:
    pads = '(pad "1" smd rect (at -2 0) (size 1 1) (layers "F.Cu")) (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu"))'
    replicas = '(fp_rect (start -2.5 -.5) (end -1.5 .5) (layer "F.Fab")) (fp_rect (start 1.5 -.5) (end 2.5 .5) (layer "F.Fab"))'
    body, instance = selected(board("Connector:JST", replicas, pads))
    assert body.status == "refused"
    assert instance.status == "candidate"
    assert instance.selector_source == "pad_land_only_proxy"
    assert body.refusal_reason == "connector_no_fab_housing"
    assert "closed_fab_pad_replica_rejected" in body.selector_checks
    empty_body, empty_instance = selected(board("Connector:USB", "", pads))
    assert empty_body.status == "refused"
    assert empty_body.refusal_reason == "connector_no_fab_housing"
    assert empty_instance.status == "candidate"
    assert empty_instance.selector_source == "pad_land_only_proxy"


def test_rotated_extent_is_component_polygon_not_board_axis_aabb() -> None:
    body, instance = selected(
        board("Pkg:IC", '(fp_rect (start -2 -1) (end 2 1) (layer "F.Fab"))', rotation=45)
    )
    points = polygon(body)
    assert body.status == instance.status == "candidate"
    assert len(points) == 4
    assert all(
        not (point[0] == following[0] or point[1] == following[1])
        for point, following in zip(points, points[1:] + points[:1], strict=True)
    )
    assert "no_pad_land_evidence" in instance.selector_checks
    assert instance.selector_source == "body_only_no_pad_lands"


@pytest.mark.parametrize(
    ("primitive", "reason"),
    [
        ('(fp_arc (start 0 0) (mid 1 0) (end 2 0) (layer "F.Fab"))', "fab_arc_degenerate"),
        (
            '(fp_curve (pts (xy 0 0) (xy 0 2) (xy 2 0)) (layer "F.Fab"))',
            "fab_curve_unsupported_syntax",
        ),
    ],
)
def test_unsupported_or_degenerate_open_fab_refuses(primitive: str, reason: str) -> None:
    body, instance = selected(board("Pkg:IC", primitive))
    assert body.status == instance.status == "refused"
    assert body.refusal_reason == instance.refusal_reason == reason


def test_cubic_fab_curve_uses_bezier_extrema_not_control_hull() -> None:
    curve = '(fp_curve (pts (xy 0 0) (xy 0 2) (xy 2 2) (xy 2 0)) (layer "F.Fab"))'
    body, _ = selected(board("Pkg:IC", curve))
    assert body.status == "candidate"
    assert max(point[1] for point in polygon(body)) == pytest.approx(11.5)


def test_oversized_courtyard_is_not_physical_fallback() -> None:
    text = board(
        "Pkg:IC",
        '(fp_rect (start -100 -100) (end 100 100) (layer "F.CrtYd"))',
        '(pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu"))',
    )
    body, instance = selected(text)
    assert body.status == "refused"
    assert body.refusal_reason == "no_fab_geometry"
    assert instance.status == "candidate"
    assert instance.selector_source == "pad_land_only_proxy"


def test_no_fab_pad_lands_yield_only_an_authority_false_instance_proxy() -> None:
    pads = """
      (pad "1" smd rect (at -2 0) (size 1 1) (layers "F.Cu"))
      (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu"))"""
    body, instance = selected(board("Pkg:IC", "", pads))
    assert body.status == "refused"
    assert body.refusal_reason == "no_fab_geometry"
    assert body.polygon_mm_json is None
    assert instance.status == "candidate"
    assert instance.selector_source == "pad_land_only_proxy"
    assert polygon(instance) == [
        [7.5, 9.5],
        [12.5, 9.5],
        [12.5, 10.5],
        [7.5, 10.5],
    ]
    assert "pad_land_only_proxy_no_body_or_instance_authority" in instance.selector_checks
    assert "pad_lands_not_visible_contacts_or_occupancy_truth" in instance.selector_checks
    assert "pad_land_extent_finite_plausible_and_near_origin" in instance.selector_checks
    assert not body.body_geometry_authority and not body.instance_geometry_authority
    assert not instance.body_geometry_authority and not instance.instance_geometry_authority


def test_pad_land_only_proxy_keeps_extent_checks_and_refuses_without_usable_geometry() -> None:
    body, far_instance = selected(
        board(
            "Pkg:IC",
            "",
            '(pad "1" smd rect (at 50 0) (size 1 1) (layers "F.Cu"))',
        )
    )
    assert body.status == "refused"
    assert far_instance.status == "refused"
    assert far_instance.refusal_reason == "pad_land_extent_implausible_or_far_away"
    assert far_instance.selector_source == "pad_land_only_proxy"

    empty_body, empty_instance = selected(board("Pkg:IC", ""))
    assert empty_body.status == empty_instance.status == "refused"
    assert empty_body.refusal_reason == empty_instance.refusal_reason == "no_fab_geometry"


def _pad(points, index=0):
    return {
        "geometry_source": "pad",
        "geometry_valid": True,
        "polygon_mm_json": json.dumps(points),
        "source_primitive": "pad",
        "pad_index": index,
    }


def _fab(points):
    return {
        "geometry_source": "fab",
        "geometry_valid": True,
        "polygon_mm_json": json.dumps(points),
        "source_primitive": "fp_poly",
    }


def _microsd_component():
    return {"footprint": "MICROSD", "value": "", "x_mm": 0.0, "y_mm": 0.0}


def test_mated_receptacle_body_follows_pad_lands_not_the_card_envelope():
    pads = [
        _pad([(-3.0, -1.0), (-2.0, -1.0), (-2.0, 1.0), (-3.0, 1.0)], 0),
        _pad([(2.0, -1.0), (3.0, -1.0), (3.0, 1.0), (2.0, 1.0)], 1),
    ]
    card_envelope = _fab([(-4.0, -8.0), (4.0, -8.0), (4.0, 8.0), (-4.0, 8.0)])
    body, instance = select_extents(_microsd_component(), [*pads, card_envelope])
    assert body.status == "candidate"
    assert body.selector_source == "pad_land_housing_mated_receptacle"
    assert instance.selector_source == "pad_land_housing_mated_receptacle"
    ys = [point[1] for point in json.loads(body.polygon_mm_json)]
    assert max(ys) <= 1.0 and min(ys) >= -1.0
    assert any("mated_receptacle_fab_outline_encloses" in check for check in body.selector_checks)


def test_mated_receptacle_without_pad_lands_is_refused():
    card_envelope = _fab([(-4.0, -8.0), (4.0, -8.0), (4.0, 8.0), (-4.0, 8.0)])
    body, instance = select_extents(_microsd_component(), [card_envelope])
    assert body.status == "refused"
    assert instance.status == "refused"
    assert body.refusal_reason == "mated_receptacle_no_pad_lands"


def test_ordinary_footprints_are_untouched_by_the_mated_receptacle_policy():
    pads = [
        _pad([(-1.5, -0.5), (-1.0, -0.5), (-1.0, 0.5), (-1.5, 0.5)], 0),
        _pad([(1.0, -0.5), (1.5, -0.5), (1.5, 0.5), (1.0, 0.5)], 1),
    ]
    outline = _fab([(-1.2, -0.8), (1.2, -0.8), (1.2, 0.8), (-1.2, 0.8)])
    component = {"footprint": "QFN32_5MM", "value": "", "x_mm": 0.0, "y_mm": 0.0}
    body, _ = select_extents(component, [*pads, outline])
    assert body.selector_source != "pad_land_housing_mated_receptacle"
    assert body.status == "candidate"


def test_usb_and_header_connectors_are_not_treated_as_mated_receptacles():
    for footprint in ("USB_C_CUSB31", "JST_SH4", "1X05_ROUND_70", "QWIIC_CONN"):
        assert not _is_mated_receptacle({"footprint": footprint, "value": ""})
    for footprint in (
        "MICROSD",
        "MICRO-SD-SOCKET",
        "NANO_SIM_WURTH_693043020611",
        "M.2-CONNECTOR-E",
        "ML414H_IV01E",
    ):
        assert _is_mated_receptacle({"footprint": footprint, "value": ""})


def test_fab_text_beside_the_part_does_not_inflate_the_body():
    """A stroke-drawn label placed clear of the part must not join the body hull."""
    pads = [
        _pad([(-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)], 0),
    ]
    body_outline = _fab([(-1.6, -1.6), (1.6, -1.6), (1.6, 1.6), (-1.6, 1.6)])

    # A reference designator drawn as strokes, and a pin-1 dot, 3mm to the left.
    def _stroke(points):
        return {
            "geometry_source": "fab",
            "geometry_valid": True,
            "polygon_mm_json": json.dumps(points),
            "source_primitive": "fp_line",
        }

    label = [
        _stroke([(-5.0, -0.4), (-4.6, -0.4)]),
        _stroke([(-4.6, -0.4), (-4.6, 0.4)]),
        _stroke([(-4.4, -0.5), (-4.0, -0.5)]),
    ]
    component = {"footprint": "QFN24-3X3", "value": "", "x_mm": 0.0, "y_mm": 0.0}
    body, instance = select_extents(component, [*pads, body_outline, *label])
    assert body.status == "candidate"
    xs = [point[0] for point in json.loads(body.polygon_mm_json)]
    assert min(xs) >= -2.0, "body hull reached out to the label"
    assert "fab_primitives_disconnected_from_component_discarded" in body.selector_checks
    xs_instance = [point[0] for point in json.loads(instance.polygon_mm_json)]
    assert min(xs_instance) >= -2.0
