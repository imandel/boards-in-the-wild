from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from ecad_corpus.normalize.census import _signature
from ecad_corpus.normalize.routing import route_cad_signature
from ecad_corpus.normalize.transforms import (
    EAGLE_UNDEFINED_LAYER_TRANSFORM,
    sanitize_eagle_undefined_layers,
)
from ecad_corpus.normalize.validation import finite_positive_svg_viewbox, inspect_kicad_board


class RoutingTests(unittest.TestCase):
    def test_cheap_signatures_disambiguate_overloaded_extensions(self) -> None:
        cases = [
            ("board.brd", b'<?xml version="1.0"?><eagle><drawing><board>', "eagle_xml", "eagle"),
            ("binary.brd", b"\x10\x80\x5a\x00payload", "eagle_binary_v3_v5", None),
            ("board.brd", b"Cadence Allegro\x00binary", "allegro_or_binary_brd", "auto"),
            ("board.asc", b"!PADS-POWERPCB-V9.5-MILS!\n", "pads_ascii", "pads"),
            ("board.pcb", b"ACCEL_ASCII PCB V15\n", "pcad_ascii", "pcad"),
            ("board.pcb", b'PCB["fixture" 100 100]\nFileVersion[20070407]', "geda_pcb", None),
            (
                "legacy.brd",
                b"PCBNEW-BOARD Version 1 date 2012-01-01\n",
                "kicad_legacy_brd",
                None,
            ),
            ("board.cpa", b"CADSTAR PCB ARCHIVE\n", "cadstar_cpa", "cadstar"),
            ("driver.cpa", b"not a board", "unrelated_or_unknown_cpa", None),
        ]
        for path, prefix, expected, importer in cases:
            with self.subTest(path=path, expected=expected):
                route = route_cad_signature(path, prefix)
                self.assertEqual(route.detected_format, expected)
                self.assertEqual(route.importer_format, importer)
                if expected == "eagle_binary_v3_v5":
                    self.assertEqual(route.materializer, "pcb_rnd")
                    self.assertTrue(route.importable)

    def test_prefix_census_requires_an_actual_pads_header(self) -> None:
        self.assertEqual(_signature(b"!PADS-POWERPCB-V9.5-MILS!\n")[0], "pads_ascii")
        self.assertNotEqual(_signature(b"PADS design notes only\n")[0], "pads_ascii")

    def test_easyeda_requires_structural_markers(self) -> None:
        self.assertEqual(
            route_cad_signature("easyeda.json", b'{"name":"easyeda"}').detected_format,
            "generic_json",
        )
        route = route_cad_signature(
            "board.json", b'{"head":{"docType":"3"},"canvas":"CA~easyeda","shape":[]}'
        )
        self.assertEqual(route.detected_format, "easyeda_json")
        self.assertFalse(route.importable)


class TransformTests(unittest.TestCase):
    def test_eagle_undefined_layer_transform_is_auditable_and_idempotent(self) -> None:
        fixture = Path("tests/fixtures/stage0/cad/eagle_xml/imported_undefined_layer.kicad_pcb")
        with tempfile.TemporaryDirectory() as directory:
            board = Path(directory) / "board.kicad_pcb"
            shutil.copyfile(fixture, board)
            first = sanitize_eagle_undefined_layers(board)
            self.assertEqual(first.transform, EAGLE_UNDEFINED_LAYER_TRANSFORM)
            self.assertEqual(first.patch_count, 2)
            self.assertTrue(first.changed)
            self.assertNotEqual(first.pre_sha256, first.post_sha256)
            text = board.read_text()
            self.assertNotIn('(layer "UNDEFINED")', text)
            self.assertEqual(text.count('(layer "Dwgs.User")'), 2)
            second = sanitize_eagle_undefined_layers(board)
            self.assertEqual(second.patch_count, 0)
            self.assertFalse(second.changed)
            self.assertEqual(second.pre_sha256, first.post_sha256)
            self.assertEqual(second.post_sha256, first.post_sha256)


class ValidationTests(unittest.TestCase):
    def test_populated_board_and_svg_validate(self) -> None:
        fixture = Path("tests/fixtures/stage0/cad/kicad_native/controller.kicad_pcb")
        with tempfile.TemporaryDirectory() as directory:
            svg = Path(directory) / "edge.svg"
            svg.write_text('<svg viewBox="0 0 80 50"><path d="M0 0 L80 0"/></svg>' + " " * 100)
            result = inspect_kicad_board(fixture, edge_svg=svg)
            self.assertTrue(result.valid)
            self.assertEqual(result.reason_code, "validated")
            self.assertGreaterEqual(result.footprint_count, 2)
            self.assertGreaterEqual(result.pad_count, 4)
            self.assertTrue(finite_positive_svg_viewbox(svg))

    def test_empty_import_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            board = Path(directory) / "board.kicad_pcb"
            board.write_text(
                '(kicad_pcb (version 20240108) (gr_rect (start 0 0) (end 1 1) (layer "Edge.Cuts")))'
            )
            result = inspect_kicad_board(board)
            self.assertFalse(result.valid)
            self.assertEqual(result.reason_code, "empty_or_placeholder_import")


if __name__ == "__main__":
    unittest.main()
