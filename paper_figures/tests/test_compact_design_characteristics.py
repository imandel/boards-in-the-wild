from __future__ import annotations

from ecad_paper_figures.compact_design_characteristics import panel_values


def _row(object_id: str, area: str, layers: str = "2") -> dict:
    return {
        "normalized_object_id": object_id,
        "copper_layer_category": layers,
        "component_category": "11–25",
        "area_category": area,
        "normalized_parse_status": "ok",
        "passive_sizes": ["0603"],
    }


def test_exclusion_changes_only_the_area_panel() -> None:
    designs = [_row("a", "<250"), _row("b", "<250"), _row("c", "250–500", layers="4")]
    before = panel_values(designs)
    after = panel_values(designs, {"a"})
    assert after[0] == before[0]
    assert after[1] == before[1]
    assert after[3] == before[3]
    assert before[2] == (["<250", "250–500"], [2.0, 1.0])
    assert after[2] == (["<250", "250–500"], [1.0, 1.0])
