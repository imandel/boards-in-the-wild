"""Cheap, bounded CAD signature routing for normalization.

Routing reads only a caller-supplied prefix.  Extensions narrow the candidates but never
select an importer by themselves for ambiguous ``.brd``, ``.pcb``, ``.asc``, or ``.cpa``
files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

SIGNATURE_BYTES = 65_536


@dataclass(frozen=True, slots=True)
class CadRoute:
    detected_format: str
    importer_format: str | None
    confidence: str
    reason: str
    backend: str | None = None

    @property
    def materializer(self) -> str | None:
        if self.backend is not None:
            return self.backend
        return "kicad_cli" if self.importer_format is not None else None

    @property
    def importable(self) -> bool:
        """Compatibility alias for callers asking whether any materializer exists."""

        return self.materializer is not None


def route_cad_signature(relative_path: str, prefix: bytes) -> CadRoute:
    """Classify one CAD candidate from at most :data:`SIGNATURE_BYTES` bytes."""

    suffix = PurePosixPath(relative_path).suffix.lower()
    low = prefix.lower()
    text = prefix.decode("latin-1", errors="ignore")
    stripped = text.lstrip("\ufeff\x00\t\r\n ")
    upper = stripped[:16_384].upper()

    if suffix == ".kicad_pcb":
        if b"(kicad_pcb" in low[:4096]:
            return CadRoute("kicad_native", None, "strong", "kicad_s_expression")
        return CadRoute("invalid_kicad_candidate", None, "strong", "missing_kicad_header")

    if suffix == ".pcbdoc":
        if prefix.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            return CadRoute("altium_pcbdoc", "altium", "strong", "ole_compound_document")
        if "ALTIUM" in upper or "PROTEL" in upper:
            return CadRoute("altium_pcbdoc", "altium", "medium", "altium_text_marker")
        return CadRoute("altium_pcbdoc", "altium", "extension_only", "pcbdoc_extension")

    if suffix == ".brd":
        if prefix.lstrip(b"\xef\xbb\xbf\r\n\t ").startswith(b"PCBNEW-BOARD Version"):
            return CadRoute("kicad_legacy_brd", None, "strong", "legacy_kicad_pcbnew_header")
        if b"<eagle" in low or (b"<drawing" in low and b"<board" in low):
            return CadRoute("eagle_xml", "eagle", "strong", "eagle_xml_marker")
        # Eagle v3-v5 binary boards begin with a section record whose first byte is
        # 0x10, flag byte is 0x00/0x80, and record-length high byte is zero. This
        # distinguished all 115 audited pre-v6 Eagle contents from the unrelated BRD.
        if (
            len(prefix) >= 4
            and prefix[0] == 0x10
            and prefix[1] in {0x00, 0x80}
            and prefix[3] == 0x00
        ):
            return CadRoute(
                "eagle_binary_v3_v5",
                None,
                "strong",
                "eagle_binary_section_header",
                backend="pcb_rnd",
            )
        if prefix.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            return CadRoute("allegro_binary", "auto", "medium", "ole_binary_brd")
        if b"\x00" in prefix or any(marker in low for marker in (b"allegro", b"cadence", b"orcad")):
            return CadRoute("allegro_or_binary_brd", "auto", "medium", "binary_or_cadence_marker")
        return CadRoute("ambiguous_brd", None, "low", "no_supported_brd_signature")

    if suffix == ".cpa":
        if "CADSTAR" in upper and ("PCB" in upper or "ARCHIVE" in upper):
            return CadRoute("cadstar_cpa", "cadstar", "strong", "cadstar_archive_marker")
        return CadRoute("unrelated_or_unknown_cpa", None, "strong", "missing_cadstar_marker")

    if suffix in {".pcb", ".asc"}:
        if upper.startswith("!PADS-") or "!PADS-POWERPCB" in upper[:4096]:
            return CadRoute("pads_ascii", "pads", "strong", "pads_ascii_header")
        if "ACCEL_ASCII" in upper[:4096] or "P-CAD" in upper[:4096]:
            return CadRoute("pcad_ascii", "pcad", "strong", "pcad_ascii_header")
        if stripped.startswith("PCB[") or "FILEVERSION[" in upper[:4096]:
            return CadRoute("geda_pcb", None, "strong", "geda_pcb_header")
        return CadRoute("ambiguous_ascii_pcb", None, "low", "no_supported_ascii_signature")

    if suffix == ".json":
        # EasyEDA standard JSON has all three structural markers.  A filename or source
        # claim alone is intentionally insufficient.
        if all(marker in low for marker in (b'"head"', b'"canvas"', b'"shape"')) and (
            b"easyeda" in low or b'"doctype"' in low
        ):
            return CadRoute("easyeda_json", None, "strong", "easyeda_json_structure")
        return CadRoute("generic_json", None, "strong", "not_safely_identified_as_easyeda")

    return CadRoute("unsupported", None, "strong", "unsupported_suffix")
