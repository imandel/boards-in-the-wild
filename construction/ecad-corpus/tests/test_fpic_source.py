import csv
import io
import json
import zipfile
from pathlib import Path

from ecad_corpus.sources.fpic import board_id_for_image, parse_annotation_csv, register_fpic


def _png(width: int, height: int) -> bytes:
    # A valid enough PNG signature/IHDR for the adapter's header-only dimension read.
    return b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"


def _zip(path: Path) -> None:
    rows = io.StringIO()
    writer = csv.DictWriter(rows, fieldnames=["Image File", "Designator", "Vertices"])
    writer.writeheader()
    writer.writerow({"Image File": "pcb_16f_cc_11.png", "Designator": "R", "Vertices": "[[(1, 2), (9, 2), (9, 7), (1, 7)]]"})
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("pcb_image/pcb_16f_cc_11.png", _png(100, 80))
        archive.writestr("smd_annotation/pcb_16f_cc_11.csv", rows.getvalue())
        archive.writestr("metadata/info.json", "{}")
        archive.writestr("README.txt", "CC BY-NC-ND 4.0")


def test_csv_polygon_parsing_and_board_grouping():
    rows = parse_annotation_csv(
        b"Image File,Designator,Vertices\npcb_16f_cc_11.png,R,\"[[(1, 2), (9, 2), (9, 7), (1, 7)]]\"\n",
        "smd_annotation/example.csv",
    )
    assert rows[0]["bbox_xywh"] == [1.0, 2.0, 8.0, 5.0]
    assert board_id_for_image("pcb_16f_cc_11.png") == ("16_cc_11", "f")
    assert board_id_for_image("pcb_16b_cc_11.png") == ("16_cc_11", "b")


def test_registration_binds_zip_member_list_and_outputs(tmp_path: Path):
    archive = tmp_path / "FPIC_Full.zip"
    _zip(archive)
    output = tmp_path / "registration"
    registration = register_fpic(zip_path=archive, output=output, extracted_root=tmp_path / "extracted")
    receipt = registration.receipt
    assert receipt["inputs"]["zip_sha256"]
    assert receipt["inputs"]["member_list_sha256"]
    # A flat archive carries no ocr_annotation.zip, so the text counts are present and zero
    # rather than absent: a source without text annotations must stay distinguishable from
    # one whose text annotations were never read.
    assert receipt["counts"] == {
        "samples": 1,
        "components": 1,
        "boards": 1,
        "classes_seen": 1,
        "text_instances": 0,
        "text_classes_seen": 0,
        "text_with_component_association": 0,
        "text_naming_multiple_components": 0,
        "text_usable_for_association": 0,
    }
    component = json.loads((output / "components.jsonl").read_text())
    sample = json.loads((output / "samples.jsonl").read_text())
    assert component["board_id"] == sample["board_id"] == "16_cc_11"
    assert component["class_label"] == "R"
    assert (tmp_path / "extracted" / "smd_annotation" / "pcb_16f_cc_11.csv").is_file()
    assert not (tmp_path / "extracted" / "pcb_image" / "pcb_16f_cc_11.png").exists()
    assert register_fpic(zip_path=archive, output=output, extracted_root=tmp_path / "extracted").receipt == receipt

def test_registration_supports_published_nested_archive_layout(tmp_path: Path):
    image_zip = io.BytesIO()
    annotation_zip = io.BytesIO()
    metadata_zip = io.BytesIO()
    with zipfile.ZipFile(image_zip, "w") as archive:
        archive.writestr("pcb_image/pcb_16b_cc_11.png", _png(90, 70))
    with zipfile.ZipFile(annotation_zip, "w") as archive:
        archive.writestr("smd_annotation/pcb_16b_cc_11.csv", "Image File,Designator,Vertices\npcb_16b_cc_11.png,C,\"[[(1, 2), (9, 2), (9, 7), (1, 7)]]\"\n")
    with zipfile.ZipFile(metadata_zip, "w") as archive:
        archive.writestr("metadata/info.json", "{}")
    outer = tmp_path / "FPIC_Full.zip"
    with zipfile.ZipFile(outer, "w") as archive:
        archive.writestr("pcb_image.zip", image_zip.getvalue())
        archive.writestr("smd_annotation.zip", annotation_zip.getvalue())
        archive.writestr("metadata.zip", metadata_zip.getvalue())
    receipt = register_fpic(zip_path=outer, output=tmp_path / "registration", extracted_root=tmp_path / "extracted").receipt
    sample = json.loads((tmp_path / "registration" / "samples.jsonl").read_text())
    assert receipt["counts"]["samples"] == 1
    assert sample["member_path"] == "pcb_image.zip::pcb_image/pcb_16b_cc_11.png"
    assert (tmp_path / "extracted" / "metadata" / "info.json").is_file()
