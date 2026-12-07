"""The OCR half of FPIC: text instances and their component association.

The published archive carries `ocr_annotation.zip` alongside the component annotations.
Earlier registrations listed it in the member inventory and never opened it, so the text
instances -- and the silkscreen-to-component association that only human annotation can
supply -- were absent from every downstream table.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from ecad_corpus.sources import fpic

IMAGE = "pcb_0f_cc_11.png"
OCR_CSV = (
    "Instance ID,Image File,Vertices,Component Locator,Class,Text,Logo,Orientation,Validated,Notes\n"
    f'0,{IMAGE},"[[[10, 10], [10, 20], [30, 20], [30, 10]]]","[]",Board,94V-0,,0,True,\n'
    f'1,{IMAGE},"[[[40, 40], [40, 50], [60, 50], [60, 40]]]","[[45, 70]]",Board,R13,,90,True,\n'
    f'2,{IMAGE},"[[[70, 70], [70, 80], [90, 80], [90, 70]]]","[[75, 95]]",Device,LM358,,0,True,\n'
    f'3,{IMAGE},"[[[11, 11], [11, 21], [31, 21], [31, 11]]]","[]",Board,??,,270,False,Text: Unsure\n'
    f'4,{IMAGE},"[[[12, 12], [12, 22], [32, 22], [32, 12]]]","[[13, 40], [99, 40]]",Board,HOUSING,,0,True,\n'
)


def test_component_locator_is_points_not_identifiers() -> None:
    """FPIC points at the associated component; it does not name it."""
    assert fpic.parse_component_locator("[[45, 70]]") == [[45.0, 70.0]]
    assert fpic.parse_component_locator("[]") == []
    assert fpic.parse_component_locator("") == []
    assert fpic.parse_component_locator("[[1, 2], [3, 4]]") == [[1.0, 2.0], [3.0, 4.0]]


def test_a_text_instance_may_name_several_components() -> None:
    """The direction CAD is structurally blind to, so it must survive parsing."""
    rows = fpic.parse_ocr_csv(OCR_CSV.encode(), "ocr_annotation.zip::x_ocr.csv")
    housing = next(row for row in rows if row["text"] == "HOUSING")
    assert housing["component_locator_count"] == 2


def test_unreadable_instances_are_kept_not_dropped() -> None:
    """An instance the annotator saw but could not read is evidence, not absence."""
    rows = fpic.parse_ocr_csv(OCR_CSV.encode(), "member")
    unsure = next(row for row in rows if row["text"] == "??")
    assert unsure["validated"] is False
    assert unsure["notes"] == "Text: Unsure"
    assert len(rows) == 5


def test_board_and_device_text_stay_distinguishable() -> None:
    """Silkscreen on laminate and a marking on a package are different problems."""
    rows = fpic.parse_ocr_csv(OCR_CSV.encode(), "member")
    assert {row["text"]: row["text_class"] for row in rows}["R13"] == "Board"
    assert {row["text"]: row["text_class"] for row in rows}["LM358"] == "Device"


def test_orientation_is_carried_and_optional() -> None:
    rows = fpic.parse_ocr_csv(OCR_CSV.encode(), "member")
    assert next(row for row in rows if row["text"] == "R13")["orientation_deg"] == 90.0
    assert fpic._optional_float("") is None
    assert fpic._optional_float("bad") is None


def _nested_zip(tmp_path: Path) -> Path:
    """Build the published nested layout, including the archive that was never opened."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (120, 100), (10, 10, 10)).save(buffer, format="PNG")
    png = buffer.getvalue()

    def inner(members: dict[str, bytes]) -> bytes:
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, "w") as archive:
            for name, payload in members.items():
                archive.writestr(name, payload)
        return raw.getvalue()

    outer = tmp_path / "FPIC_Full.zip"
    smd = (
        "Image File,Designator,Vertices\n"
        f'{IMAGE},R,"[[[1, 1], [1, 9], [9, 9], [9, 1]]]"\n'
    )
    with zipfile.ZipFile(outer, "w") as archive:
        archive.writestr("pcb_image.zip", inner({f"pcb_image/{IMAGE}": png}))
        archive.writestr("smd_annotation.zip", inner({"smd_annotation/a.csv": smd.encode()}))
        archive.writestr("metadata.zip", inner({"metadata/pcb.csv": b"a,b\n1,2\n"}))
        archive.writestr("ocr_annotation.zip", inner({"ocr_annotation/x_ocr.csv": OCR_CSV.encode()}))
        archive.writestr("vtp_annotation.zip", inner({"vtp_annotation/v.csv": b"a\n1\n"}))
    return outer


def test_registration_now_records_text_instances(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    zip_path = _nested_zip(tmp_path)
    registration = fpic.register_fpic(
        zip_path=zip_path,
        output=tmp_path / "registration",
        extracted_root=tmp_path / "extracted",
    )
    rows = [
        json.loads(line)
        for line in (registration.directory / "text-instances.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert len(rows) == 5
    assert all(row["image_id"] and row["board_id"] == "0_cc_11" for row in rows)

    receipt = registration.receipt
    assert receipt["counts"]["text_instances"] == 5
    assert receipt["counts"]["text_with_component_association"] == 3
    assert receipt["counts"]["text_naming_multiple_components"] == 1
    assert receipt["source"]["license"] == "CC BY-NC-ND 4.0"
    # The earlier receipt attached FPIC-Component's documented counts to these bytes.
    assert "provenance_correction" in receipt

    inventory = json.loads((registration.directory / "text-inventory.json").read_text())
    assert inventory["counts"]["Device"] == 1
    assert inventory["unreadable_instances"] == 0
    assert inventory["unvalidated_instances"] == 1

    members = [row["name"] for row in json.loads((registration.directory / "member-list.json").read_text())]
    assert any(name.startswith("ocr_annotation.zip::") for name in members)
    assert any(name.startswith("vtp_annotation.zip::") for name in members)

    extracted = [row["member_path"] for row in json.loads((registration.directory / "extracted-members.json").read_text())]
    assert any(path.startswith("ocr_annotation.zip::") for path in extracted)


def test_rerunning_the_same_registration_is_a_no_op(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    zip_path = _nested_zip(tmp_path)
    first = fpic.register_fpic(
        zip_path=zip_path, output=tmp_path / "r", extracted_root=tmp_path / "e"
    )
    second = fpic.register_fpic(
        zip_path=zip_path, output=tmp_path / "r", extracted_root=tmp_path / "e"
    )
    assert first.receipt == second.receipt


def test_association_usability_separates_absence_from_negative() -> None:
    """Three published conditions make an association absent, not negative."""
    rows = [
        {"image_name": "a.png", "text_class": "Board", "text": "R13", "component_locator_count": 1},
        {"image_name": "a.png", "text_class": "Board", "text": "94V-0", "component_locator_count": 0},
        {"image_name": "a.png", "text_class": "Unassigned", "text": "AB03", "component_locator_count": 0},
        {"image_name": "a.png", "text_class": "Board", "text": "12V", "component_locator_count": 2},
        # An image where the annotator recorded text and skipped associations entirely.
        {"image_name": "b.png", "text_class": "Board", "text": "T8", "component_locator_count": 0},
        {"image_name": "b.png", "text_class": "Board", "text": "R25", "component_locator_count": 0},
    ]
    fpic.apply_association_usability(rows)
    by_text = {row["text"]: row for row in rows}
    assert by_text["R13"]["usable_for_association"] is True
    assert by_text["R13"]["association_reason"] == "associated"
    assert by_text["12V"]["association_reason"] == "associated_multiple_components"
    assert by_text["12V"]["usable_for_association"] is True
    assert by_text["94V-0"]["association_reason"] == "board_level_text"
    assert by_text["AB03"]["association_reason"] == "class_unassigned"
    # R25 would normally carry a locator; on this image nothing does, so its absence is
    # a gap in the annotation rather than evidence that it names nothing.
    assert by_text["R25"]["association_reason"] == "image_annotated_without_associations"
    assert by_text["T8"]["usable_for_association"] is False


def test_unreadable_text_is_flagged_rather_than_inferred() -> None:
    rows = [{"image_name": "a.png", "text_class": "Board", "text": "  ", "component_locator_count": 1}]
    fpic.apply_association_usability(rows)
    assert rows[0]["text_readable"] is False
    assert rows[0]["usable_for_association"] is True
