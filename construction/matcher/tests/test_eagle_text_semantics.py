from __future__ import annotations

from pathlib import Path

from ecad_match_bench.eagle_text_semantics import (
    inspect_board_text,
    parse_rotation,
    plan_native_face_variants,
    resolve_native_face_route,
)


def test_rotation_flags_keep_spin_and_mirror_independent() -> None:
    assert parse_rotation("SMR270") == {
        "rotation": "SMR270",
        "rotation_degrees": 270.0,
        "spin": True,
        "mirror": True,
        "automatic_readability": False,
    }
    assert parse_rotation("MR180")["automatic_readability"] is True


def test_source_font_enum_is_distinct_from_physical_cam_font(tmp_path: Path) -> None:
    board = tmp_path / "board.brd"
    board.write_text(
        '<eagle version="6.6.0"><drawing><settings>'
        '<setting alwaysvectorfont="yes" verticaltext="up"/>'
        '</settings><layers><layer number="22" name="bPlace" color="7" fill="1"/>'
        '</layers><board><plain>'
        '<text x="1" y="2" size="1.016" layer="22" rot="SMR270" '
        'align="center">Bluefruit</text>'
        '</plain></board></drawing></eagle>',
        encoding="utf-8",
    )

    evidence, records = inspect_board_text(board)

    assert evidence["vector_face_regime"] == "legacy"
    assert evidence["alwaysvectorfont"] is True
    assert evidence["native_face_candidates_json"] == '["legacy"]'
    record = records[0]
    assert record["source_font"] == "proportional"
    assert record["source_font_explicit"] is False
    assert record["effective_display_font"] == "vector"
    assert record["physical_cam_font"] == "vector"
    assert record["embedded_glyph_payload"] is False
    assert record["spin"] is True
    assert record["automatic_readability"] is False


def test_keepoldvectorfont_classifies_explicit_vector_as_legacy(tmp_path: Path) -> None:
    board = tmp_path / "board.brd"
    board.write_text(
        '<eagle version="9.6.2"><drawing><settings>'
        '<setting alwaysvectorfont="no" keepoldvectorfont="yes"/>'
        '</settings><layers><layer number="21" name="tPlace" color="7" fill="1"/>'
        '</layers><board><plain>'
        '<text x="13.208" y="16.383" size="1.4732" layer="21" '
        'font="vector" ratio="15" align="center">LTR390</text>'
        '</plain></board></drawing></eagle>',
        encoding="utf-8",
    )

    evidence, records = inspect_board_text(board)

    assert evidence["vector_face_regime"] == "legacy"
    assert records[0]["source_font"] == "vector"
    assert evidence["native_face_candidates_json"] == '["legacy","modern"]'
    assert evidence["native_face_alternate"] == "modern"
    assert records[0]["effective_display_font"] == "vector"
    assert records[0]["physical_cam_font"] == "vector"
    assert records[0]["vector_face_regime"] == "legacy"


def test_native_face_plan_uses_only_legacy_before_eagle_8_3() -> None:
    plan = plan_native_face_variants(
        eagle_version="6.6.0", keepoldvectorfont=False
    )

    assert plan["declared_face"] == "legacy"
    assert plan["candidate_faces"] == ("legacy",)
    assert plan["alternate_face"] is None
    assert plan["render_pixels_photo_conditioned"] is False


def test_native_face_plan_retains_both_native_faces_after_eagle_8_3() -> None:
    legacy = plan_native_face_variants(
        eagle_version="9.6.2", keepoldvectorfont=True
    )
    modern = plan_native_face_variants(
        eagle_version="9.6.2", keepoldvectorfont=False
    )

    assert legacy["candidate_faces"] == ("legacy", "modern")
    assert modern["candidate_faces"] == ("modern", "legacy")


def test_native_face_route_separates_face_mismatch_from_revision_mismatch() -> None:
    alternate = resolve_native_face_route(
        declared_matches=False,
        alternate_matches=True,
        non_text_geometry_matches=True,
    )
    revision = resolve_native_face_route(
        declared_matches=False,
        alternate_matches=False,
        non_text_geometry_matches=True,
    )

    assert alternate["route"] == "alternate_face_registration_hypothesis"
    assert alternate["canonical_render"] == "native_declared"
    assert alternate["registration_variant"] == "native_alternate"
    assert alternate["reason_code"] == "fabrication_face_differs_from_file_setting"
    assert alternate["relation_status"] == "requires_fabrication_validation"
    assert revision["route"] == "text_suppressed_registration_only"
    assert revision["reason_code"] == "text_revision_or_layout_mismatch"
    assert revision["relation_status"] == "requires_revision_validation"


def test_alternate_face_with_wrong_layout_uses_textless_registration() -> None:
    result = resolve_native_face_route(
        declared_matches=False,
        alternate_matches=True,
        non_text_geometry_matches=True,
        text_layout_matches=False,
    )

    assert result["canonical_render"] == "native_declared"
    assert result["route"] == "text_suppressed_registration_only"
    assert result["registration_variant"] == "text_suppressed"
    assert result["reason_code"] == "fabrication_face_and_text_layout_mismatch"


def test_native_face_route_defers_when_non_text_geometry_also_fails() -> None:
    result = resolve_native_face_route(
        declared_matches=False,
        alternate_matches=False,
        non_text_geometry_matches=False,
    )

    assert result["route"] == "defer_relation"
    assert result["relation_status"] == "deferred"
