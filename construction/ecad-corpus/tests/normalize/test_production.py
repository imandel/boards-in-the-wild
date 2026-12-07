from __future__ import annotations

import json
import shutil
import stat
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.normalize.production import (
    build_production_analysis,
    build_production_plan,
    hash_production_shard,
    merge_production_hashes,
    merge_production_results,
    normalize_production_shard,
    validate_production_run,
)


class ProductionNormalizationTest(unittest.TestCase):
    def test_plan_hash_dedup_normalize_merge_validate_and_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            fixture = Path("tests/fixtures/stage0/cad/kicad_native/controller.kicad_pcb")
            shutil.copyfile(fixture, source / "a.kicad_pcb")
            shutil.copyfile(fixture, source / "alias.kicad_pcb")
            (source / "unsupported.pcb").write_text(
                '# release: pcb\nFileVersion[20100606]\nPCB["x" 10 10]\n'
            )
            records = []
            for index, name in enumerate(("a.kicad_pcb", "alias.kicad_pcb", "unsupported.pcb")):
                path = source / name
                records.append(
                    {
                        "file_location_id": f"location-{index}",
                        "snapshot_id": "fixture-snapshot",
                        "logical_root_id": "legacy_hw",
                        "relative_path": name,
                        "path_bytes_b64": None,
                        "size_bytes": path.stat().st_size,
                        "mtime_ns": path.stat().st_mtime_ns,
                        "entry_type": "file",
                        "stat_status": "ok",
                    }
                )
            catalog = root / "records.parquet"
            pq.write_table(pa.Table.from_pylist(records), catalog)
            files = []
            cad = []
            outcomes = []
            for index, record in enumerate(records):
                files.append(
                    {
                        "file_id": f"file-{index}",
                        "source_root_id": "hw_data",
                        "relative_path": record["relative_path"],
                    }
                )
                cad.append(
                    {
                        "cad_asset_id": f"cad-{index}",
                        "file_id": f"file-{index}",
                    }
                )
                outcomes.append(
                    {
                        "normalized_board_row_id": f"legacy-row-{index}",
                        "normalized_board_id": f"legacy-board-{index}",
                        "cad_asset_id": f"cad-{index}",
                        "file_id": f"file-{index}",
                        "cad_format": "kicad" if index < 2 else "pcb_unknown",
                        "status": "ok" if index < 2 else "unsupported",
                        "success": index < 2,
                        "error_class": "" if index < 2 else "unsupported_format",
                        "error_message": "",
                        "duration_ms": 1,
                    }
                )
            cad_path, files_path, outcomes_path = (
                root / "cad.parquet",
                root / "files.parquet",
                root / "outcomes.parquet",
            )
            pq.write_table(pa.Table.from_pylist(cad), cad_path)
            pq.write_table(pa.Table.from_pylist(files), files_path)
            pq.write_table(pa.Table.from_pylist(outcomes), outcomes_path)
            plan = root / "plan"
            build_production_plan(
                catalog_records=(catalog,),
                legacy_cad_files=cad_path,
                legacy_files=files_path,
                legacy_outcomes=outcomes_path,
                output_root=plan,
                expected_legacy_rows=3,
                expected_unique_locations=3,
                hash_shard_size=2,
            )
            first_plan = json.loads((plan / "success.json").read_text())["plan_fingerprint"]
            build_production_plan(
                catalog_records=(catalog,),
                legacy_cad_files=cad_path,
                legacy_files=files_path,
                legacy_outcomes=outcomes_path,
                output_root=plan,
                expected_legacy_rows=3,
                expected_unique_locations=3,
                hash_shard_size=2,
            )
            self.assertEqual(
                first_plan, json.loads((plan / "success.json").read_text())["plan_fingerprint"]
            )
            run = root / "run"
            for shard in (0, 1):
                hash_production_shard(
                    plan_root=plan,
                    run_root=run,
                    source_roots={"legacy_hw": source},
                    shard_id=shard,
                    workers=2,
                )
            merged_hash = merge_production_hashes(
                plan_root=plan, run_root=run, normalize_shard_size=2
            )
            hash_summary = json.loads((merged_hash / "success.json").read_text())
            self.assertEqual(hash_summary["unique_contents"], 2)
            self.assertEqual(hash_summary["duplicate_locations_avoided"], 1)
            tool = root / "fake-kicad"
            tool.write_text(
                """#!/usr/bin/env python3
import pathlib,sys
args=sys.argv[1:]
if args == ['version']:
 print('10.0.4-test'); raise SystemExit(0)
if args[:3] == ['pcb','export','svg']:
 out=pathlib.Path(args[args.index('-o')+1]); out.write_text('<svg viewBox="0 0 20 10"><path d="M0 0 L20 0"/></svg>'+' '*100); raise SystemExit(0)
raise SystemExit(9)
"""
            )
            tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
            normalize_production_shard(
                hash_merge_root=merged_hash,
                run_root=run,
                source_roots={"legacy_hw": source},
                shard_id=0,
                kicad_cli=str(tool),
                scratch_root=root / "scratch",
                workers=2,
                timeout=10,
            )
            merge_production_results(plan_root=plan, hash_merge_root=merged_hash, run_root=run)
            validation = validate_production_run(plan_root=plan, run_root=run)
            self.assertEqual(validation["attempts"], 2)
            analysis = root / "analysis"
            build_production_analysis(
                plan_root=plan,
                hash_merge_root=merged_hash,
                run_root=run,
                output_root=analysis,
            )
            analysis_summary = json.loads((analysis / "success.json").read_text())
            self.assertEqual(analysis_summary["legacy_unique_locations"], 3)
            summary = json.loads((run / "normalization/merged/success.json").read_text())
            self.assertEqual((summary["success"], summary["failed"]), (1, 1))
            self.assertEqual(summary["legacy_rows"], 3)
            self.assertEqual(summary["duplicate_location_work_avoided"], 1)
            # Identical shard invocation is a no-op and preserves its success manifest.
            before = (run / "normalization/shards/00000/success.json").read_bytes()
            normalize_production_shard(
                hash_merge_root=merged_hash,
                run_root=run,
                source_roots={"legacy_hw": source},
                shard_id=0,
                kicad_cli=str(tool),
                scratch_root=root / "scratch-noop",
                workers=2,
                timeout=10,
            )
            self.assertEqual(before, (run / "normalization/shards/00000/success.json").read_bytes())
            # Input metadata changes invalidate rather than patching an immutable plan.
            with catalog.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "input metadata changed"):
                build_production_plan(
                    catalog_records=(catalog,),
                    legacy_cad_files=cad_path,
                    legacy_files=files_path,
                    legacy_outcomes=outcomes_path,
                    output_root=plan,
                    expected_legacy_rows=3,
                    expected_unique_locations=3,
                    hash_shard_size=2,
                )


if __name__ == "__main__":
    unittest.main()
