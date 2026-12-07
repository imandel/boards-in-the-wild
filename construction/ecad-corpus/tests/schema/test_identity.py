from __future__ import annotations

import unittest

from ecad_corpus.schema import (
    FileEntryType,
    FileLocation,
    FileStatFingerprint,
    StatStatus,
    escape_relative_path,
    file_location_id,
    path_bytes_b64,
    relative_path_bytes,
    unescape_relative_path,
)


class FileLocationIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = FileStatFingerprint(
            stat_status=StatStatus.OK,
            size_bytes=7,
            mtime_ns=42,
            inode=11,
            device=12,
            nlink=1,
        )

    def test_location_id_is_deterministic_and_protocol_pinned(self) -> None:
        raw_path = b"folder/board.kicad_pcb"
        location_id = file_location_id("snapshot_20260710", "logical_root", raw_path)

        self.assertEqual(
            location_id,
            "file_location_v1_3y4qa6exzlnlw5nsvqdoupnejriebrokpbrd5nk2lkpj7kcbz2ha",
        )
        self.assertEqual(
            location_id,
            file_location_id("snapshot_20260710", "logical_root", raw_path),
        )
        self.assertNotEqual(
            location_id,
            file_location_id("snapshot_20260711", "logical_root", raw_path),
        )
        self.assertNotEqual(
            location_id,
            file_location_id("snapshot_20260710", "other_root", raw_path),
        )
        self.assertNotEqual(
            location_id,
            file_location_id("snapshot_20260710", "logical_root", b"folder/other.kicad_pcb"),
        )

    def test_non_utf8_path_round_trips_through_display_and_base64_fields(self) -> None:
        raw_path = b"source/invalid-\xff-name%/board.kicad_pcb"
        location = FileLocation.from_relative_path_bytes(
            snapshot_id="snapshot_20260710",
            logical_root_id="logical_root",
            raw_relative_path=raw_path,
            entry_type=FileEntryType.REGULAR,
            stat=self.stat,
        )

        self.assertEqual(location.relative_path, "source/invalid-%FF-name%25/board.kicad_pcb")
        self.assertEqual(location.path_bytes_b64, path_bytes_b64(raw_path))
        self.assertEqual(location.relative_path_raw_bytes, raw_path)
        self.assertEqual(
            relative_path_bytes(location.relative_path, location.path_bytes_b64), raw_path
        )
        self.assertEqual(location.basename, "board.kicad_pcb")
        self.assertEqual(location.suffix, ".kicad_pcb")

    def test_clean_utf8_path_uses_null_base64_fallback(self) -> None:
        raw_path = "unicode/µ-board.kicad_pcb".encode()
        location = FileLocation.from_relative_path_bytes(
            snapshot_id="snapshot_20260710",
            logical_root_id="logical_root",
            raw_relative_path=raw_path,
            entry_type=FileEntryType.REGULAR,
            stat=self.stat,
        )

        self.assertEqual(location.relative_path, "unicode/µ-board.kicad_pcb")
        self.assertIsNone(location.path_bytes_b64)
        self.assertEqual(unescape_relative_path(location.relative_path), raw_path)

    def test_absolute_or_noncanonical_path_spellings_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "absolute"):
            file_location_id("snapshot_20260710", "logical_root", b"/machine/root/board.kicad_pcb")
        with self.assertRaisesRegex(ValueError, "absolute"):
            FileLocation.from_relative_path_bytes(
                snapshot_id="snapshot_20260710",
                logical_root_id="logical_root",
                raw_relative_path=b"C:/machine/root/board.kicad_pcb",
                entry_type=FileEntryType.REGULAR,
                stat=self.stat,
            )
        with self.assertRaisesRegex(ValueError, "canonical"):
            unescape_relative_path("folder/%62oard.kicad_pcb")
        self.assertEqual(escape_relative_path(b"folder/board.kicad_pcb"), "folder/board.kicad_pcb")


if __name__ == "__main__":
    unittest.main()
