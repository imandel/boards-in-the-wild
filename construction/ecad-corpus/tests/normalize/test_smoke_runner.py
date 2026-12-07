from __future__ import annotations

import json
import shutil
import stat
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.normalize.planning import MATRIX_SCHEMA
from ecad_corpus.normalize.runner import run_smoke_matrix


class SmokeRunnerTests(unittest.TestCase):
    def test_atomic_attempts_failure_preservation_and_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            shutil.copyfile(
                "tests/fixtures/stage0/cad/kicad_native/controller.kicad_pcb",
                source / "valid.kicad_pcb",
            )
            (source / "unsupported.pcb").write_text(
                'PCB["fixture" 100 100]\nFileVersion[20070407]\n'
            )
            tool = root / "fake-kicad"
            tool.write_text(
                """#!/usr/bin/env python3
import pathlib, sys
args=sys.argv[1:]
if args == ['version']:
    print('10.0-test')
    raise SystemExit(0)
if args[:3] == ['pcb','export','svg']:
    out=pathlib.Path(args[args.index('-o')+1])
    out.write_text('<svg viewBox="0 0 80 50"><path d="M0 0 L80 0"/></svg>' + ' '*100)
    raise SystemExit(0)
raise SystemExit(9)
"""
            )
            tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
            rows = []
            for index, (name, group) in enumerate(
                (("valid.kicad_pcb", "kicad_native"), ("unsupported.pcb", "pcb_ascii_probe"))
            ):
                rows.append(
                    {
                        "matrix_index": index,
                        "normalization_input_id": f"input-{index}",
                        "file_location_id": f"location-{index}",
                        "logical_root_id": "fixture",
                        "relative_path": name,
                        "path_bytes_b64": None,
                        "size_bytes": (source / name).stat().st_size,
                        "mtime_ns": (source / name).stat().st_mtime_ns,
                        "matrix_group": group,
                        "selection_bucket": "new_candidate",
                        "legacy_cad_format": None,
                        "legacy_status": None,
                        "legacy_success": None,
                        "legacy_error_class": None,
                        "legacy_error_message": None,
                        "project_context_paths": [],
                        "input_fingerprint": stable_fingerprint(name, domain="test-input"),
                    }
                )
            matrix = root / "matrix.parquet"
            pq.write_table(pa.Table.from_pylist(rows, schema=MATRIX_SCHEMA), matrix)
            run_root = root / "run"
            first = run_smoke_matrix(
                matrix_path=matrix,
                run_root=run_root,
                source_roots={"fixture": source},
                kicad_cli=str(tool),
                timeout=10,
                scratch_root=root / "scratch-first",
            )
            self.assertEqual((first.succeeded, first.failed), (1, 1))
            manifests = [
                json.loads(path.read_text()) for path in (run_root / "items").glob("*/attempt.json")
            ]
            unsupported = next(
                row for row in manifests if row["route"]["detected_format"] == "geda_pcb"
            )
            self.assertEqual(unsupported["reason_code"], "unsupported_detected_format")
            item_dir = next(
                path.parent
                for path in (run_root / "items").glob("*/attempt.json")
                if json.loads(path.read_text())["attempt_id"] == unsupported["attempt_id"]
            )
            self.assertEqual([path.name for path in item_dir.iterdir()], ["attempt.json"])
            self.assertFalse(
                any(path.name.startswith(".tmp") for path in (run_root / "items").iterdir())
            )

            second = run_smoke_matrix(
                matrix_path=matrix,
                run_root=run_root,
                source_roots={"fixture": source},
                kicad_cli=str(tool),
                timeout=10,
                scratch_root=root / "scratch-second",
            )
            self.assertEqual(second.skipped_existing, 2)
            self.assertTrue((run_root / "success.json").is_file())
            self.assertTrue((run_root / "attempts.parquet").is_file())


if __name__ == "__main__":
    unittest.main()
