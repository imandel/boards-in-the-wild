from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from ecad_match_bench.eagle_render_recipe import (
    EAGLE_VARIANTS,
    FONT_HYPOTHESES,
    _align_eagle_masks_to_board_crop,
    _classic_eagle_font_evidence,
    _classify_custom_layer,
    _compose_mask_silk_with_outlined_edge,
    _compose_silk_with_outlined_edge,
    _compose_visual_with_outlined_edge,
    _compose_visual_with_size_aware_edge,
    _final_canvas_mask,
    _litt_chr_svg,
    _little_character_svg,
    _mask_outline,
    _orient_eagle_mask_for_photo_view,
    _outline_filled_edge_features,
    _remap_eagle_xml,
    _replace_visual_text,
    _rotate_spin_text,
    _source_spin_corrections,
    _source_text_line_styles,
    _write_little_character_fontconfig,
)


def test_classify_custom_layers() -> None:
    assert _classify_custom_layer("170", "Pinguin_tPlace") == "front_silk"
    assert _classify_custom_layer("171", "Pinguin_bPlace") == "back_silk"
    assert _classify_custom_layer("172", "Pinguin_tBackup") == "hidden"
    assert _classify_custom_layer("200", "200bmp") == "front_silk"
    assert _classify_custom_layer("201", "201bmp") == "back_silk"
    assert _classify_custom_layer("199", "assembly") == "hidden"


def test_unpromoted_monoline_face_is_not_in_the_corpus_render_bank() -> None:
    assert EAGLE_VARIANTS == ("eagle_working_mask",)


def test_eagle_back_mask_is_mirrored_once_for_photo_view() -> None:
    image = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    assert np.array_equal(_orient_eagle_mask_for_photo_view(image, "F"), image)
    assert np.array_equal(
        _orient_eagle_mask_for_photo_view(image, "B"),
        np.asarray([[3, 2, 1], [6, 5, 4]], dtype=np.uint8),
    )


def test_eagle_masks_align_edge_bbox_to_legacy_board_crop() -> None:
    edge = np.zeros((6, 6), dtype=np.uint8)
    edge[1:3, 2:4] = 255
    mask = np.zeros((6, 6), dtype=np.uint8)
    mask[1, 2] = 255
    metadata = {
        "raster": {
            "crop_xywh": [0, 0, 4, 2],
            "resize_scale": 1.0,
            "pad_xy": [1, 2],
            "size": 6,
        }
    }
    aligned_edge, [aligned_mask] = _align_eagle_masks_to_board_crop(edge, [mask], metadata)
    assert cv2.boundingRect(cv2.findNonZero(aligned_edge)) == (1, 2, 4, 2)
    assert aligned_mask.shape == (6, 6)
    assert np.count_nonzero(aligned_mask) > 0


def test_remap_eagle_xml(tmp_path: Path) -> None:
    source = tmp_path / "board.brd"
    source.write_text(
        """<?xml version="1.0"?>
<eagle><drawing><layers>
<layer number="20" name="Dimension"/><layer number="21" name="tPlace"/>
<layer number="22" name="bPlace"/><layer number="25" name="tNames"/>
<layer number="27" name="tValues"/><layer number="28" name="bValues"/>
<layer number="46" name="Milling"/><layer number="170" name="Pinguin_tPlace"/>
<layer number="171" name="Pinguin_bPlace"/><layer number="172" name="Pinguin_tBackup"/>
</layers><board><plain>
<wire layer="46"/><wire layer="170"/><wire layer="171"/><wire layer="172"/>
<text layer="25">R1</text><text layer="27">10K</text><text layer="28">20K</text>
</plain></board></drawing></eagle>""",
        encoding="utf-8",
    )
    destination = tmp_path / "remapped.brd"
    evidence = _remap_eagle_xml(source, destination, hide_names=True)
    layers = [
        element.get("layer")
        for element in ET.parse(destination).getroot().iter()
        if element.get("layer") is not None
    ]
    assert layers == ["20", "21", "22", "47", "47", "47", "47"]
    assert evidence["element_remaps"] == {
        "170->21": 1,
        "171->22": 1,
        "172->47": 1,
        "25->47": 1,
        "27->47": 1,
        "28->47": 1,
        "46->20": 1,
    }


def test_plain_spin_mirror_repair_does_not_change_package_text(tmp_path: Path) -> None:
    source = tmp_path / "board.brd"
    source.write_text(
        """<eagle><drawing><layers><layer number="22" name="bPlace"/></layers>
<board><plain><text x="1" y="2" layer="22" rot="SMR90">VCC</text></plain>
<libraries><library name="l"><packages><package name="p">
<text x="0" y="0" layer="22" rot="SMR270">PACKAGE</text>
</package></packages></library></libraries></board></drawing></eagle>""",
        encoding="utf-8",
    )
    destination = tmp_path / "repaired.brd"

    evidence = _remap_eagle_xml(
        source,
        destination,
        hide_names=False,
        repair_plain_spin_mirror=True,
    )

    rotations = [
        element.get("rot")
        for element in ET.parse(destination).getroot().iter("text")
    ]
    assert rotations == ["MR90", "SMR270"]
    assert evidence["plain_spin_mirror_text_repairs"] == [
        {
            "text": "VCC",
            "layer": "22",
            "x": "1",
            "y": "2",
            "source_rotation": "SMR90",
            "import_rotation": "MR90",
        }
    ]


def test_source_multiline_styles_and_all_spin_angles_are_preserved(
    tmp_path: Path,
) -> None:
    source = tmp_path / "board.brd"
    source.write_text(
        """<eagle><drawing><layers><layer number="21" name="tPlace"/><layer number="22" name="bPlace"/></layers>
<board><plain>
<text x="1" y="2" size="1.2" ratio="12" layer="22" rot="SMR270">A\nB </text>
<text x="3" y="4" size="1.4" ratio="15" layer="22" rot="SMR0">ZERO</text>
<text x="7" y="8" layer="21" rot="SR90">FRONT</text>
</plain><libraries><library><packages><package>
<text x="5" y="6" layer="22" rot="SMR90">PACKAGE</text>
</package></packages></library></libraries></board></drawing></eagle>""",
        encoding="utf-8",
    )

    styles = _source_text_line_styles(source, "B")
    corrections = _source_spin_corrections(source)

    assert styles["A"] == (1.2, 12.0)
    assert styles["B "] == (1.2, 12.0)
    assert styles["B"] == (1.2, 12.0)
    assert [item["source_rotation"] for item in corrections["B"]] == [
        "SMR270",
        "SMR0",
    ]
    assert "F" not in corrections
    assert all(item["literal"] != "PACKAGE" for item in corrections["B"])


def test_spin_rotation_selects_exact_multiline_source_anchor() -> None:
    pcb = """(kicad_pcb
  (gr_text "A\\nB" (at 1 -2 270) (layer "B.SilkS"))
  (gr_text "A\\nB" (at 9 -9 270) (layer "B.SilkS"))
)"""

    corrected, count = _rotate_spin_text(
        pcb,
        literal="A\nB",
        layer="B.SilkS",
        x_mm=1.0,
        y_mm=2.0,
    )

    assert count == 1
    assert '(gr_text "A\\nB" (at 1 -2 90)' in corrected
    assert '(gr_text "A\\nB" (at 9 -9 270)' in corrected


def test_mask_outline_preserves_black_hole_interior() -> None:
    mask = np.zeros((41, 41), dtype=np.uint8)
    cv2.circle(mask, (20, 20), 12, 255, -1)
    outline = _mask_outline(mask, width=5)
    assert outline[20, 20] == 0
    assert np.count_nonzero(outline) > 0
    assert outline[20, 8] > 0


def test_filled_edge_drills_become_outlines_but_board_edge_is_preserved() -> None:
    edge = np.zeros((61, 61), dtype=np.uint8)
    cv2.rectangle(edge, (2, 2), (58, 58), 255, 1)
    cv2.circle(edge, (30, 30), 8, 255, -1)
    outlined = _outline_filled_edge_features(edge, width=5)
    assert outlined[30, 30] == 0
    assert outlined[30, 22] > 0
    assert outlined[2, 2] > 0


def test_silk_drill_flash_is_cleared_before_edge_outline() -> None:
    edge = np.zeros((41, 41), dtype=np.uint8)
    cv2.circle(edge, (20, 20), 8, 255, -1)
    silk = edge.copy()
    output = _compose_silk_with_outlined_edge(silk, edge)
    assert output[20, 20] == 0
    assert output[20, 12] > 0


def test_mask_pads_survive_when_edge_drill_interiors_are_cleared() -> None:
    edge = np.zeros((61, 61), dtype=np.uint8)
    cv2.rectangle(edge, (2, 2), (58, 58), 255, 1)
    cv2.circle(edge, (30, 30), 8, 255, -1)
    mask_silk = edge.copy()
    cv2.rectangle(mask_silk, (8, 20), (17, 28), 255, -1)

    output = _compose_mask_silk_with_outlined_edge(mask_silk, edge)

    assert output[30, 30] == 0
    assert output[30, 22] > 0
    assert output[24, 12] == 255
    assert output[2, 2] > 0


def test_custom_chevron_and_single_label_survive_hole_correction() -> None:
    edge = np.zeros((81, 81), dtype=np.uint8)
    cv2.rectangle(edge, (2, 2), (78, 78), 255, 1)
    cv2.circle(edge, (60, 60), 7, 255, -1)
    custom = edge.copy()
    chevron_points = np.array([[12, 20], [20, 28], [12, 36]], dtype=np.int32)
    cv2.polylines(custom, [chevron_points], False, 255, 2)
    cv2.rectangle(custom, (28, 20), (42, 24), 255, -1)

    output = _compose_visual_with_outlined_edge(custom, edge)

    assert np.array_equal(output[18:39, 10:23], custom[18:39, 10:23])
    assert np.array_equal(output[18:27, 26:45], custom[18:27, 26:45])
    assert output[60, 60] == 0
    assert output[60, 53] > 0


def test_size_aware_edge_keeps_large_hole_filled_and_outlines_small_hole() -> None:
    edge = np.zeros((101, 101), dtype=np.uint8)
    cv2.rectangle(edge, (2, 2), (98, 98), 128, 1)
    cv2.circle(edge, (30, 50), 14, 255, -1)
    cv2.circle(edge, (75, 50), 6, 255, -1)

    output = _compose_visual_with_size_aware_edge(
        edge, edge, final_pixels_per_mm=10.0
    )

    assert output[50, 30] == 255
    assert output[50, 75] == 0
    assert output[50, 69] > 0
    assert output[2, 2] == 128


def test_keepoldvectorfont_selects_little_character_for_eagle_9(tmp_path: Path) -> None:
    board = tmp_path / "board.brd"
    board.write_text(
        '<eagle version="9.0.1"><drawing><settings>'
        '<setting alwaysvectorfont="no"/><setting keepoldvectorfont="yes"/>'
        "</settings></drawing></eagle>"
    )

    evidence = _classic_eagle_font_evidence(board)

    assert evidence["legacy_vector_face"] is True
    assert evidence["keepoldvectorfont"] == "yes"
    assert evidence["legacy_metric_divisor"] == 8.0


def test_native_pre83_litt_chr_uses_visible_six_unit_metrics(tmp_path: Path) -> None:
    board = tmp_path / "board.brd"
    board.write_text('<eagle version="7.7.0"><drawing/></eagle>')

    evidence = _classic_eagle_font_evidence(board)

    assert evidence["legacy_vector_face"] is True
    assert evidence["legacy_metric_divisor"] == 6.0


def test_eagle_83_uses_modern_vector_face_unless_legacy_is_requested(
    tmp_path: Path,
) -> None:
    board = tmp_path / "board.brd"
    board.write_text(
        '<eagle version="8.3.0"><drawing><settings>'
        '<setting alwaysvectorfont="yes" keepoldvectorfont="no"/>'
        '</settings></drawing></eagle>'
    )

    evidence = _classic_eagle_font_evidence(board)

    assert evidence["legacy_vector_face"] is False


def test_legacy_eagle_cam_uses_internal_vector_face_for_all_silk_text(
    tmp_path: Path,
) -> None:
    source = tmp_path / "board.brd"
    source.write_text(
        '<eagle version="9.6.2"><drawing><settings>'
        '<setting alwaysvectorfont="no" keepoldvectorfont="yes"/>'
        '</settings><layers><layer number="21" name="tPlace" color="7" fill="1"/>'
        '<layer number="47" name="Measures" color="7" fill="1"/></layers>'
        '<board><plain><text x="1" y="2" size="1.016" layer="21" '
        'font="vector" ratio="15">OLD0</text>'
        '<text x="2" y="3" size="1.27" layer="21">DEFAULT</text>'
        '<text x="3" y="4" size="1.27" layer="21" font="fixed">FIXED</text>'
        '</plain></board></drawing></eagle>',
        encoding="utf-8",
    )
    destination = tmp_path / "tagged.brd"

    evidence = _remap_eagle_xml(
        source,
        destination,
        hide_names=True,
        legacy_vector_text_mode="tagged",
    )

    texts = list(ET.parse(destination).getroot().iter("text"))
    assert texts[0].text == "ECADTXT000000"
    assert texts[0].get("layer") == "21"
    assert texts[1].text == "ECADTXT000001"
    assert texts[1].get("layer") == "21"
    assert texts[2].text == "ECADTXT000002"
    assert texts[2].get("layer") == "21"
    tag_map = evidence["legacy_vector_tag_map"]
    assert [tag_map[key]["text"] for key in sorted(tag_map)] == [
        "OLD0",
        "DEFAULT",
        "FIXED",
    ]
    assert tag_map["ECADTXT000001"]["font"] == "proportional"
    assert tag_map["ECADTXT000002"]["font"] == "fixed"
    assert evidence["text_font_counts"]["action:legacy_face_reconstruction"] == 3


def test_alwaysvectorfont_overrides_a_texts_default_proportional_font(
    tmp_path: Path,
) -> None:
    source = tmp_path / "board.brd"
    source.write_text(
        '<eagle version="9.6.2"><drawing><settings>'
        '<setting alwaysvectorfont="yes" keepoldvectorfont="yes"/>'
        '</settings><layers><layer number="21" name="tPlace" color="7" fill="1"/>'
        '</layers><board><plain><text x="1" y="2" size="1" layer="21">0</text>'
        '</plain></board></drawing></eagle>',
        encoding="utf-8",
    )

    evidence = _remap_eagle_xml(
        source,
        tmp_path / "tagged.brd",
        hide_names=True,
        legacy_vector_text_mode="tagged",
    )

    tagged = evidence["legacy_vector_tag_map"]["ECADTXT000000"]
    assert tagged["font"] == "proportional"
    assert tagged["effective_font"] == "vector"


def test_modern_vector_text_is_not_replaced_by_little_character(tmp_path: Path) -> None:
    source = tmp_path / "board.brd"
    source.write_text(
        '<eagle version="9.6.2"><drawing><settings>'
        '<setting alwaysvectorfont="no" keepoldvectorfont="no"/>'
        '</settings><layers><layer number="21" name="tPlace" color="7" fill="1"/>'
        '</layers><board><plain><text x="1" y="2" size="1" layer="21" '
        'font="vector">NEW</text></plain></board></drawing></eagle>',
        encoding="utf-8",
    )
    destination = tmp_path / "tagged.brd"

    evidence = _remap_eagle_xml(
        source,
        destination,
        hide_names=True,
        legacy_vector_text_mode="tagged",
    )

    text = next(ET.parse(destination).getroot().iter("text"))
    assert text.text == "NEW"
    assert text.get("layer") == "47"
    assert evidence["legacy_vector_tag_map"] == {}


def test_little_character_svg_replaces_kicad_stroke_paths() -> None:
    source = (
        '<svg><text x="1" y="2" textLength="3" lengthAdjust="spacingAndGlyphs" '
        'font-size="1.0" '
        'opacity="0" stroke-opacity="0">VCC</text>'
        '<g class="stroked-text"><desc>VCC</desc><path d="M0 0L1 1" /></g></svg>'
    )

    output = _little_character_svg(source)

    assert 'class="stroked-text"' not in output
    assert 'font-family="Little Character"' in output
    assert 'font-size="0.950000"' in output
    assert 'textLength="3"' in output
    assert 'lengthAdjust="spacing"' in output
    assert 'stroke-width="0.070000em"' in output
    assert ">VCC</text>" in output


def test_osifont_hypothesis_uses_same_source_grid_with_own_cap_metrics() -> None:
    source = (
        '<svg><text x="1" y="2" text-anchor="middle" font-size="1.0" '
        'opacity="0">A</text></svg>'
    )

    output = _little_character_svg(
        source,
        {"A": (1.0, 15.0)},
        font=FONT_HYPOTHESES["osifont_monoline"],
    )

    assert 'font-family="osifont"' in output
    assert 'font-size="1.356852"' in output
    assert 'stroke-width="0.018275em"' in output
    assert 'x="1.000000"' in output


def test_litt_chr_svg_uses_exact_centerlines_and_native_advances() -> None:
    source = (
        '<svg><text x="10" y="20" textLength="99" '
        'lengthAdjust="spacingAndGlyphs" font-size="8" text-anchor="middle" '
        'opacity="0">A0</text><g class="stroked-text"><desc>A0</desc>'
        '<path d="M0 0L1 1" /></g></svg>'
    )

    output = _litt_chr_svg(source, {"A0": (8.0, 15.0)}, size_divisor=6.0)

    assert 'class="stroked-text"' not in output
    assert "<text" not in output
    assert 'class="litt-chr-stroke"' in output
    assert 'stroke-width="1.200000"' in output
    assert 'textLength="99"' not in output
    # A and 0 each have a six-unit native advance. Eagle's size maps to the
    # six-unit capital height, so an eight-unit request produces a 16-unit line.
    assert 'd="M2.000000' in output


def test_little_character_svg_uses_source_ratio_outline() -> None:
    source = (
        '<svg><text x="1" y="2" text-anchor="middle" font-size="1.0" textLength="3" '
        'lengthAdjust="spacingAndGlyphs" opacity="0">VCC</text></svg>'
    )

    output = _little_character_svg(source, {"VCC": (1.016, 15.0)})

    assert 'font-size="1.261034"' in output
    assert 'stroke-width="0.024475em"' in output
    assert 'textLength="3"' not in output
    assert 'letter-spacing=' not in output
    assert output.count('font-family="Little Character"') == 3
    assert 'x="0.085600"' in output
    assert 'x="1.000000"' in output
    assert 'x="1.914400"' in output
    assert ">V</text>" in output
    assert ">C</text>" in output


def test_little_character_svg_restores_eagle_tilde_escape() -> None:
    source = (
        '<svg><text x="10" y="2" text-anchor="middle" font-size="1" '
        'opacity="0">Gyro ~~2000</text></svg>'
    )

    output = _little_character_svg(source, {"Gyro ~2000": (1.0, 12.0)})

    assert output.count(">~</text>") == 1
    assert "~~" not in output


def test_size_aware_edge_preserves_antialiasing_on_small_hole_outline() -> None:
    edge = np.zeros((61, 61), dtype=np.uint8)
    cv2.circle(edge, (30, 30), 9, 128, -1)
    cv2.circle(edge, (30, 30), 8, 255, -1)

    output = _compose_visual_with_size_aware_edge(
        edge, edge, final_pixels_per_mm=10.0
    )

    assert output[30, 30] == 0
    assert output[30, 21] == 128
    assert output[30, 22] > 0


def test_little_character_svg_restores_tagged_source_literal() -> None:
    source = (
        '<svg><text font-size="1.0" opacity="0">ECADTXT000012</text>'
        '<g class="stroked-text"><desc>ECADTXT000012</desc>'
        '<path d="M0 0L1 1" /></g></svg>'
    )

    output = _little_character_svg(
        source,
        {"ECADTXT000012": (1.016, 15.0)},
        {"ECADTXT000012": "RP2040 & QT"},
    )

    assert "ECADTXT000012" not in output
    assert "RP2040 &amp; QT" in output
    assert 'font-family="Little Character"' in output


def test_font_rasterization_uses_vendored_slashed_zero_after_cairo_warmup(
    tmp_path: Path,
) -> None:
    metadata = {
        "raster": {
            "size": 200,
            "crop_xywh": [0, 0, 200, 200],
            "resize_scale": 1.0,
            "pad_xy": [0, 0],
            "flip_x": False,
        }
    }
    warmup = tmp_path / "warmup.svg"
    warmup.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">'
        '<text y="150" font-size="120">warmup</text></svg>'
    )
    _final_canvas_mask(warmup, metadata)

    zero = tmp_path / "zero.svg"
    zero.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">'
        '<text x="35" y="160" font-family="Little Character" '
        'font-size="150">0</text></svg>'
    )
    fontconfig = tmp_path / "fonts.conf"
    _write_little_character_fontconfig(fontconfig)
    image = _final_canvas_mask(zero, metadata, fontconfig_path=fontconfig)

    assert image[100, 90] > 0


def test_visual_text_replacement_preserves_non_text_geometry() -> None:
    visual = np.zeros((31, 31), dtype=np.uint8)
    visual[4:8, 4:8] = 255
    visual[15:18, 10:14] = 255
    old_text = np.zeros_like(visual)
    old_text[15:18, 10:14] = 255
    little_character = np.zeros_like(visual)
    little_character[14:20, 20:23] = 255

    output = _replace_visual_text(visual, old_text, little_character)

    assert np.all(output[4:8, 4:8] == 255)
    assert np.all(output[15:18, 10:14] == 0)
    assert np.all(output[14:20, 20:23] == 255)
