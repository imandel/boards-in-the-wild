from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from ecad_match_bench.eagle_native_benchmark import (
    _balanced_selection,
    _choose_source_location,
)
from ecad_match_bench.eagle_native_benchmark_analysis import (
    _encode_hashed_image,
    _mask_crop,
)
from ecad_match_bench.eagle_native_render_benchmark import (
    _apply_baseline_geometry,
    _apply_native_mask_affine,
    _edge_metrics,
    _estimate_native_mask_affine,
    _mask_boundary_alignment_improved,
    _minimum_native_mask_ransac_inliers,
    _native_alignment_geometry,
    _prepare_native_board,
    _prepare_text_only_board,
    _set_native_face,
)


def test_source_location_accepts_catalog_file_and_prefers_board() -> None:
    catalog = {
        "other": {
            "entry_type": "file",
            "stat_status": "ok",
            "suffix": ".sch",
            "logical_root_id": "root",
            "relative_path": "design.sch",
        },
        "board": {
            "entry_type": "file",
            "stat_status": "ok",
            "suffix": ".brd",
            "logical_root_id": "root",
            "relative_path": "design.brd",
        },
    }

    selected = _choose_source_location(["other", "board"], catalog)

    assert selected is catalog["board"]


def test_balanced_selection_spans_face_buckets_and_unique_sources() -> None:
    rows = []
    for face_index, face in enumerate(
        (
            "pre_8_3_legacy",
            "post_8_3_declared_legacy",
            "post_8_3_declared_modern",
        )
    ):
        for index in range(6):
            rows.append(
                {
                    "semantic_status": "parsed",
                    "selected_text_records": 1,
                    "face_bucket": face,
                    "side": "B" if index % 2 else "F",
                    "source_logical_root_id": "legacy_hw" if index % 3 else "legacy_oshwa",
                    "stress_score": index % 4,
                    "normalized_subject_id": f"subject_{face_index}_{index}",
                    "source_file_location_id": f"source_{face_index}_{index}",
                }
            )

    selected = _balanced_selection(rows, count=9, seed="test")

    assert len(selected) == 9
    assert len({row["source_file_location_id"] for row in selected}) == 9
    assert {
        face: sum(row["face_bucket"] == face for row in selected)
        for face in {row["face_bucket"] for row in selected}
    } == {
        "pre_8_3_legacy": 3,
        "post_8_3_declared_legacy": 3,
        "post_8_3_declared_modern": 3,
    }


def test_set_native_face_updates_or_inserts_setting() -> None:
    root = ET.fromstring(
        '<eagle version="9.6.2"><drawing><settings>'
        '<setting alwaysvectorfont="no"/>'
        "</settings></drawing></eagle>"
    )

    _set_native_face(root, "legacy")
    assert (
        root.find("drawing/settings/setting[@keepoldvectorfont]").get(
            "keepoldvectorfont"
        )
        == "yes"
    )
    _set_native_face(root, "modern")
    assert (
        root.find("drawing/settings/setting[@keepoldvectorfont]").get(
            "keepoldvectorfont"
        )
        == "no"
    )


def test_prepare_text_only_board_keeps_text_and_removes_invalid_polygons(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.brd"
    destination = tmp_path / "text.brd"
    source.write_text(
        '<eagle version="9.6.2"><drawing><settings>'
        '<setting keepoldvectorfont="yes"/>'
        '</settings><layers>'
        '<layer number="20" name="Dimension" color="7" fill="1"/>'
        '<layer number="21" name="tPlace" color="7" fill="1"/>'
        '<layer number="200" name="tPlace Extra" color="7" fill="1"/>'
        '</layers><board><plain>'
        '<wire x1="0" y1="0" x2="10" y2="0" width="0.1" layer="20"/>'
        '<text x="1" y="2" size="1" layer="21">MAIN</text>'
        '<wire x1="0" y1="1" x2="2" y2="1" width="0.1" layer="21"/>'
        '<text x="3" y="4" size="1" layer="200">CUSTOM</text>'
        '<polygon width="0.1" layer="1"><vertex x="0" y="0"/>'
        '<vertex x="1" y="0"/><vertex x="0" y="1"/></polygon>'
        '</plain></board></drawing></eagle>',
        encoding="utf-8",
    )

    evidence = _prepare_text_only_board(
        source, destination, side="F", face="modern"
    )
    root = ET.parse(destination).getroot()
    visible_text = [
        element.text
        for element in root.iter("text")
        if element.get("layer") == "21"
    ]

    assert sorted(visible_text) == ["CUSTOM", "MAIN"]
    assert not list(root.iter("polygon"))
    assert evidence["text_elements_kept"] == 2
    assert evidence["non_dimension_polygons_removed"] == 1
    assert (
        root.find("drawing/settings/setting[@keepoldvectorfont]").get(
            "keepoldvectorfont"
        )
        == "no"
    )


def test_edge_metric_compares_boundaries_not_filled_hole_policy() -> None:
    filled = np.zeros((200, 200), dtype=np.uint8)
    outlined = np.zeros_like(filled)
    cv2.rectangle(filled, (20, 20), (180, 180), 255, 1)
    cv2.rectangle(outlined, (20, 20), (180, 180), 255, 1)
    cv2.circle(filled, (100, 100), 25, 255, -1)
    cv2.circle(outlined, (100, 100), 25, 255, 1)

    metrics = _edge_metrics(filled, outlined)

    assert metrics["edge_boundary_support_within_3px"] > 0.9


def test_review_masks_use_lossless_png_and_shared_content_crop(tmp_path: Path) -> None:
    first = np.zeros((100, 120), dtype=np.uint8)
    second = np.zeros_like(first)
    first[20:50, 30:60] = 255
    second[45:80, 55:95] = 255

    crop = _mask_crop(first, second)
    path, digest = _encode_hashed_image(
        tmp_path,
        "subject",
        "canonical_declared_mask",
        cv2.cvtColor(first, cv2.COLOR_GRAY2BGR),
    )

    assert crop[0] <= 30 and crop[1] <= 20
    assert crop[2] >= 95 and crop[3] >= 80
    assert path.endswith(f"{digest[:16]}.png")
    assert cv2.imread(path, cv2.IMREAD_GRAYSCALE) is not None


def test_native_preparation_separates_text_and_mirrored_package_artwork(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.brd"
    source.write_text(
        '<eagle version="9.6.2"><drawing><settings>'
        '<setting keepoldvectorfont="yes"/>'
        '</settings><layers>'
        '<layer number="20" name="Dimension" color="7" fill="1"/>'
        '<layer number="21" name="tPlace" color="7" fill="1"/>'
        '<layer number="22" name="bPlace" color="7" fill="1"/>'
        '</layers><board><plain>'
        '<wire x1="0" y1="0" x2="10" y2="0" width="0.1" layer="20"/>'
        '<rectangle x1="1" y1="1" x2="2" y2="2" layer="21"/>'
        '<wire x1="2" y1="2" x2="3" y2="3" width="0.1" layer="22"/>'
        '<text x="1" y="2" size="1" layer="21">FRONT</text>'
        '<text x="3" y="4" size="1" layer="22">BACK</text>'
        '<text x="4" y="5" size="1" layer="21">&gt;NAME</text>'
        '</plain></board></drawing></eagle>',
        encoding="utf-8",
    )

    outputs = {}
    for mode in ("full_silk", "text_only", "artwork_only"):
        destination = tmp_path / f"{mode}.brd"
        _prepare_native_board(
            source, destination, side="B", face="legacy", mode=mode
        )
        outputs[mode] = ET.parse(destination).getroot()

    text_physical = [
        element
        for element in outputs["text_only"].iter()
        if element.get("layer") in {"21", "22"}
    ]
    artwork_physical = [
        element
        for element in outputs["artwork_only"].iter()
        if element.get("layer") in {"21", "22"}
    ]
    full_physical = [
        element
        for element in outputs["full_silk"].iter()
        if element.get("layer") in {"21", "22"}
    ]

    assert [(element.tag, element.text) for element in text_physical] == [
        ("text", "FRONT"),
        ("text", "BACK"),
    ]
    assert {element.tag for element in artwork_physical} == {"rectangle", "wire"}
    assert {element.tag for element in full_physical} == {
        "rectangle",
        "wire",
        "text",
    }
    assert all((element.text or "") != ">NAME" for element in full_physical)


def test_generic_package_bitmaps_are_mapped_once_before_element_mirroring(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.brd"
    destination = tmp_path / "full.brd"
    source.write_text(
        '<eagle version="9.6.2"><drawing><settings>'
        '<setting keepoldvectorfont="yes"/>'
        '</settings><layers>'
        '<layer number="20" name="Dimension" color="7" fill="1"/>'
        '<layer number="21" name="tPlace" color="7" fill="1"/>'
        '<layer number="22" name="bPlace" color="7" fill="1"/>'
        '<layer number="200" name="200bmp" color="7" fill="1"/>'
        '<layer number="201" name="201bmp" color="7" fill="1"/>'
        '</layers><board><plain>'
        '<rectangle x1="0" y1="0" x2="1" y2="1" layer="200"/>'
        '</plain><libraries><library name="silks"><packages>'
        '<package name="TOP"><rectangle x1="1" y1="1" x2="2" y2="2" '
        'layer="200"/></package>'
        '<package name="BOTTOM"><rectangle x1="3" y1="3" x2="4" y2="4" '
        'layer="201"/></package>'
        '</packages></library></libraries><elements>'
        '<element name="TOP" library="silks" package="TOP" x="0" y="0"/>'
        '<element name="BOTTOM" library="silks" package="BOTTOM" x="10" '
        'y="0" rot="MR0"/>'
        '</elements></board></drawing></eagle>',
        encoding="utf-8",
    )

    evidence = _prepare_native_board(
        source, destination, side="F", face="legacy", mode="full_silk"
    )
    root = ET.parse(destination).getroot()
    packages = root.findall("./drawing/board/libraries/library/packages/package")
    package_layers = [
        rectangle.get("layer")
        for package in packages
        for rectangle in package.findall("rectangle")
    ]
    plain_layer = root.find("./drawing/board/plain/rectangle").get("layer")

    assert package_layers == ["21", "21"]
    assert plain_layer == "47"
    assert (
        evidence["remap_evidence"]["generic_bitmap_policy"]
        == "package-local-front/v2"
    )
    assert evidence["remap_evidence"]["element_remaps"] == {
        "200->21:package-local-front": 1,
        "200->47:plain-side-unresolved": 1,
        "201->21:package-local-front": 1,
    }


def test_apply_baseline_geometry_reuses_frozen_crop_pad_and_mirror() -> None:
    image = np.zeros((8, 10), dtype=np.uint8)
    image[1:5, 2:6] = 255
    metadata = {
        "schema_version": "unified-registration-render-metadata/v1",
        "source_raster_size": [10, 8],
        "content_crop_xywh": [2, 1, 4, 4],
        "resized_size": [4, 4],
        "canvas_size": 8,
        "pad_xy": [1, 2],
        "flip_x": True,
    }

    result = _apply_baseline_geometry(image, metadata)

    expected = np.zeros((8, 8), dtype=np.uint8)
    expected[2:6, 1:5] = 255
    expected = cv2.flip(expected, 1)
    assert np.array_equal(result, expected)


def test_native_alignment_targets_normalized_edge_inside_baseline_canvas() -> None:
    imported_edge = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(imported_edge, (12, 23), (71, 76), 255, 1)
    metadata = {
        "schema_version": "unified-registration-render-metadata/v1",
        "resized_size": [80, 70],
        "pad_xy": [10, 15],
        "canvas_size": 100,
        "flip_x": False,
    }

    native_geometry, evidence = _native_alignment_geometry(
        imported_edge, metadata
    )

    assert native_geometry["pad_xy"] == [12, 23]
    assert native_geometry["resized_size"] == [60, 54]
    assert evidence["native_target_xywh_preflip"] == [12, 23, 60, 54]
    assert metadata["resized_size"] == [80, 70]


def test_native_mask_affine_recovers_normalized_cad_frame() -> None:
    native = np.zeros((900, 1000), dtype=np.uint8)
    for row in range(3):
        for column in range(5):
            center = (180 + column * 140, 180 + row * 210)
            cv2.circle(native, center, 18 + (row + column) % 5, 255, -1)
    expected = np.asarray(
        [[1.04, 0.0, -18.0], [0.0, 1.08, -42.0]], dtype=np.float64
    )
    normalized = _apply_native_mask_affine(native, expected)

    observed, evidence = _estimate_native_mask_affine(native, normalized)

    assert evidence["status"] == "applied"
    assert np.allclose(observed, expected, atol=0.5)
    assert evidence["mask_boundary_metrics_after"][
        "edge_boundary_support_within_3px"
    ] > evidence["mask_boundary_metrics_before"][
        "edge_boundary_support_within_3px"
    ]


def test_native_mask_affine_accepts_bounded_distance_regression() -> None:
    accepted, evidence = _mask_boundary_alignment_improved(
        {
            "edge_boundary_support_within_3px": 0.266,
            "edge_symmetric_mean_distance_px": 15.283,
        },
        {
            "edge_boundary_support_within_3px": 0.393,
            "edge_symmetric_mean_distance_px": 15.435,
        },
    )

    assert accepted
    assert evidence["mask_boundary_support_gain"] > 0.12
    assert evidence["mask_boundary_mean_distance_regression_px"] < 0.5
    assert _minimum_native_mask_ransac_inliers(105) == 27


def test_native_mask_affine_rejects_material_distance_regression() -> None:
    accepted, _ = _mask_boundary_alignment_improved(
        {
            "edge_boundary_support_within_3px": 0.25,
            "edge_symmetric_mean_distance_px": 5.0,
        },
        {
            "edge_boundary_support_within_3px": 0.40,
            "edge_symmetric_mean_distance_px": 5.6,
        },
    )

    assert not accepted


def test_native_mask_affine_falls_back_when_geometry_is_sparse() -> None:
    native = np.zeros((200, 200), dtype=np.uint8)
    normalized = np.zeros_like(native)
    cv2.circle(native, (50, 50), 10, 255, -1)
    cv2.circle(normalized, (55, 55), 10, 255, -1)

    observed, evidence = _estimate_native_mask_affine(native, normalized)

    assert evidence["status"] == "insufficient_components"
    assert np.array_equal(
        observed,
        np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    )
