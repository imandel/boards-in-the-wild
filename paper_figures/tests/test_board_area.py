from __future__ import annotations

from types import SimpleNamespace

from ecad_paper_figures.board_area import area_from_derivation, robust_box_area

CONFIG = {"guard_factor": 4.0, "trim_low": 0.02, "trim_high": 0.98, "margin_mm": 2.0}


def _box(x0, y0, x1, y1):
    return SimpleNamespace(min_x=x0, min_y=y0, max_x=x1, max_y=y1, area=(x1 - x0) * (y1 - y0))


def test_robust_box_small_sets_use_min_max() -> None:
    assert robust_box_area([(0, 0), (10, 5)], 0.02, 0.98, 2.0) == 14 * 9


def test_trusted_loop_kept_and_oversized_loop_guarded() -> None:
    population = [(float(x), float(y)) for x in range(10) for y in range(10)]
    ok = SimpleNamespace(status="derived", reason_code="r", regions=[SimpleNamespace(outline_source="auto_edge_cuts", bbox=_box(-2, -2, 12, 12))])
    got = area_from_derivation(ok, population, CONFIG)
    assert got["area_source"] == "trusted_loop" and got["area_mm2"] == 196
    big = SimpleNamespace(status="derived", reason_code="r", regions=[SimpleNamespace(outline_source="auto_edge_cuts", bbox=_box(-100, -100, 200, 200))])
    got = area_from_derivation(big, population, CONFIG)
    assert got["guard_fired"] and got["area_source"] == "component_box_guard" and got["area_mm2"] == 13 * 13


def test_no_region_is_unknown() -> None:
    none = SimpleNamespace(status="no_populated_region", reason_code="r", regions=[])
    assert area_from_derivation(none, [], CONFIG)["area_mm2"] is None
