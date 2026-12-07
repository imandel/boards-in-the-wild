from photo_ranking.gemini_batch_smoke import derive_route


def test_derive_route_uses_visible_board_facts() -> None:
    populated = {
        "image_kind": "physical_photo",
        "board_regions": [
            {
                "physicality": "physical",
                "population": "populated",
                "visible_board_surface": "yes",
            }
        ],
    }
    assert derive_route(populated) == "PRIMARY"

    render = {
        "image_kind": "render_or_pinout",
        "board_regions": [
            {
                "physicality": "rendered_or_drawn",
                "population": "uncertain",
                "visible_board_surface": "yes",
            }
        ],
    }
    assert derive_route(render) == "FALLBACK"

    enclosed = {
        "image_kind": "physical_photo",
        "board_regions": [
            {
                "physicality": "physical",
                "population": "uncertain",
                "visible_board_surface": "no",
            }
        ],
    }
    assert derive_route(enclosed) == "DEFERRED"
