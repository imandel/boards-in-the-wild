from __future__ import annotations

import json
import stat
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.normalize.planning import MATRIX_SCHEMA
from ecad_corpus.normalize.runner import run_smoke_matrix


class PcbRndBridgeTests(unittest.TestCase):
    def _tool(self, path: Path, body: str) -> Path:
        path.write_text("#!/usr/bin/env python3\n" + body)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def test_eagle_binary_bridge_is_validated_provenanced_and_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            board = source / "binary.brd"
            board.write_bytes(b"\x10\x80\x5a\x00synthetic-eagle-binary-fixture")

            pcb_rnd = self._tool(
                root / "fake-pcb-rnd",
                """import pathlib, sys
if sys.argv[1:] == ['--version']:
    print('This is pcb-rnd 3.1.4 (test)')
    raise SystemExit(0)
sys.stdin.read()
pathlib.Path('board.kicad_pcb').write_text('''(kicad_pcb (version 3)
  (module U1 (layer F.Cu) (at 10 10)
    (pad 1 thru_hole circle (at 0 0) (size 2 2) (drill 1) (layers *.Cu *.Mask)))
  (gr_line (start 0 0) (end 20 0) (layer Edge.Cuts))
  (gr_line (start 20 0) (end 20 20) (layer Edge.Cuts))
  (gr_line (start 20 20) (end 0 20) (layer Edge.Cuts))
  (gr_line (start 0 20) (end 0 0) (layer Edge.Cuts)))''')
pathlib.Path('board.lht').write_text('ha:pcb-rnd-board-v9 { synthetic=1 }')
""",
            )
            kicad = self._tool(
                root / "fake-kicad",
                """import pathlib, sys
args=sys.argv[1:]
if args == ['version']:
    print('10.0-test')
    raise SystemExit(0)
if args[:3] == ['pcb','export','svg']:
    out=pathlib.Path(args[args.index('-o')+1])
    out.write_text('<svg viewBox="0 0 20 20"><path d="M0 0 L20 0"/></svg>' + ' '*100)
    raise SystemExit(0)
raise SystemExit(9)
""",
            )
            provenance = root / "pcb-rnd.json"
            provenance.write_text(
                json.dumps(
                    {
                        "schema_version": "ecad-tool/v1",
                        "tool": "pcb-rnd",
                        "version": "3.1.4",
                        "packages": [{"file": "fixture", "sha256": "0" * 64}],
                    }
                )
            )
            row = {
                "matrix_index": 0,
                "normalization_input_id": "binary-input",
                "file_location_id": "binary-location",
                "logical_root_id": "fixture",
                "relative_path": board.name,
                "path_bytes_b64": None,
                "size_bytes": board.stat().st_size,
                "mtime_ns": board.stat().st_mtime_ns,
                "matrix_group": "eagle_binary",
                "selection_bucket": "legacy_failure",
                "legacy_cad_format": "eagle",
                "legacy_status": "failed",
                "legacy_success": False,
                "legacy_error_class": "ParseError",
                "legacy_error_message": "binary source was not XML",
                "project_context_paths": [],
                "input_fingerprint": stable_fingerprint("binary", domain="test-input"),
            }
            matrix = root / "matrix.parquet"
            pq.write_table(pa.Table.from_pylist([row], schema=MATRIX_SCHEMA), matrix)
            run = root / "run"
            first = run_smoke_matrix(
                matrix_path=matrix,
                run_root=run,
                source_roots={"fixture": source},
                kicad_cli=str(kicad),
                pcb_rnd=str(pcb_rnd),
                pcb_rnd_package_manifest=provenance,
                timeout=10,
                scratch_root=root / "scratch-one",
            )
            self.assertEqual((first.succeeded, first.failed), (1, 0))
            item = next((run / "items").iterdir())
            manifest = json.loads((item / "attempt.json").read_text())
            self.assertEqual(manifest["route"]["detected_format"], "eagle_binary_v3_v5")
            self.assertEqual(manifest["route"]["materializer"], "pcb_rnd")
            self.assertEqual(manifest["implementation"], "pcb-rnd-eagle-binary-kicad-bridge")
            self.assertEqual(manifest["reason_code"], "validated")
            self.assertIn("pcb-rnd", manifest["tool_versions"])
            self.assertEqual(manifest["bridge"]["status"], "succeeded")
            self.assertIsNotNone(manifest["bridge"]["kicad_sha256"])
            self.assertIsNotNone(manifest["bridge"]["native_sha256"])
            attempt_row = pq.read_table(run / "attempts.parquet").to_pylist()[0]
            self.assertEqual(attempt_row["materialization_status"], "succeeded")
            self.assertEqual(attempt_row["materializer"], "pcb_rnd")
            self.assertTrue((item / "board.kicad_pcb").is_file())
            self.assertTrue((item / "board.lht").is_file())

            second = run_smoke_matrix(
                matrix_path=matrix,
                run_root=run,
                source_roots={"fixture": source},
                kicad_cli=str(kicad),
                pcb_rnd=str(pcb_rnd),
                pcb_rnd_package_manifest=provenance,
                timeout=10,
                scratch_root=root / "scratch-two",
            )
            self.assertEqual(second.skipped_existing, 1)

            changed = json.loads(provenance.read_text())
            changed["note"] = "changed provenance invalidates configuration"
            provenance.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "different completed fingerprint"):
                run_smoke_matrix(
                    matrix_path=matrix,
                    run_root=run,
                    source_roots={"fixture": source},
                    kicad_cli=str(kicad),
                    pcb_rnd=str(pcb_rnd),
                    pcb_rnd_package_manifest=provenance,
                    timeout=10,
                    scratch_root=root / "scratch-three",
                )

    def test_pcb_rnd_must_have_a_matching_package_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tool = self._tool(
                root / "fake-pcb-rnd",
                "import sys\nprint('This is pcb-rnd 3.1.4')\n",
            )
            manifest = root / "tool.json"
            manifest.write_text(
                json.dumps({"schema_version": "ecad-tool/v1", "tool": "pcb-rnd", "version": "9.9"})
            )
            from ecad_corpus.normalize.pcbrnd import load_pcbrnd_identity

            with self.assertRaisesRegex(ValueError, "version mismatch"):
                load_pcbrnd_identity(str(tool), manifest)


if __name__ == "__main__":
    unittest.main()
