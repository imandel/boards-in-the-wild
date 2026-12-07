"""Exact-path preflight for catalog-bound registration inputs; never enumerates roots."""

from __future__ import annotations

import argparse
import json
import os
import stat
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def _lexically_contained(path: str, root: Path) -> bool:
    try:
        PurePosixPath(path).relative_to(PurePosixPath(str(root)))
    except ValueError:
        return False
    return True


def run(*, manifest_path: Path, roots: dict[str, Path], output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    started = time.monotonic()
    records: list[dict[str, Any]] = []
    for row in pq.read_table(manifest_path).to_pylist():
        result = {
            "file_location_id": row["file_location_id"],
            "logical_root_id": row["logical_root_id"],
            "relative_path": row["relative_path"],
            "status": "failed",
            "reason_code": "unknown",
            "observed_size_bytes": None,
            "observed_mtime_ns": None,
        }
        root = roots.get(row["logical_root_id"])
        path = row["absolute_path_runtime"]
        if root is None:
            result["reason_code"] = "unregistered_logical_root"
        elif not _lexically_contained(path, root):
            result["reason_code"] = "lexical_root_escape"
        elif row["path_bytes_b64"]:
            result["reason_code"] = "raw_path_bytes_require_specialized_opener"
        elif str(root / row["relative_path"]) != path:
            result["reason_code"] = "runtime_path_manifest_mismatch"
        else:
            try:
                observed = os.lstat(path)
            except OSError as exc:
                result["reason_code"] = f"lstat_{exc.__class__.__name__}"
            else:
                result["observed_size_bytes"] = observed.st_size
                result["observed_mtime_ns"] = observed.st_mtime_ns
                if not stat.S_ISREG(observed.st_mode):
                    result["reason_code"] = "not_regular_file"
                elif observed.st_size != row["catalog_size_bytes"]:
                    result["reason_code"] = "size_drift"
                elif observed.st_mtime_ns != row["catalog_mtime_ns"]:
                    result["reason_code"] = "mtime_drift"
                else:
                    result["status"] = "succeeded"
                    result["reason_code"] = "catalog_stat_match"
        records.append(result)
    records.sort(key=lambda row: row["file_location_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    records_path = stage / "records.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    counts = Counter(row["reason_code"] for row in records)
    summary = {
        "schema_version": "registration-input-preflight/v1",
        "planned": len(records),
        "succeeded": sum(row["status"] == "succeeded" for row in records),
        "failed": sum(row["status"] != "succeeded" for row in records),
        "reason_counts": dict(sorted(counts.items())),
        "runtime_seconds": time.monotonic() - started,
        "manifest_sha256": sha256_file(manifest_path),
        "directory_enumeration": False,
        "file_content_read": False,
        "source_writes": False,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "registration-input-preflight-success/v1",
        "records_sha256": sha256_file(records_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True, metavar="ROOT=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    roots = {key: Path(path) for key, path in (value.split("=", 1) for value in args.root)}
    print(
        json.dumps(
            run(manifest_path=args.manifest, roots=roots, output_dir=args.output_dir),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
