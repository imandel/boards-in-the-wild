#!/usr/bin/env python3
"""Stage the exact manifested Stage-8 photos (4,697 accepted mappings v2) to a shared run namespace.

Reads only the exact (logical_root, relative_path) rows of the stage8-paper explicit-input
`source_reads.parquet` (catalog-bound: size, mtime, SHA-256). For every row: lexical
containment under its legacy root, exact-file stat must equal the catalog size and mtime,
bytes must hash to the recorded SHA-256. Never lists or walks a legacy directory.
Output is content-addressed (`photos/<sha[:2]>/<sha><ext>`), resumable, with a manifest and
success receipt. Purpose: paper-downstream-detection training/evaluation inputs (internal).

Usage: stage_photos.py --source-reads PATH --source-reads-sha256 HEX --output DIR [--workers 8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "paper-downstream-photo-staging/v1"
ROOTS = {
    "legacy_hw": "/data/legacy-scrape",
    "legacy_oshwa": "/data/bombolini/benchmarks/datasets/oshwa/data",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_one(row: dict, output: Path) -> dict:
    root = ROOTS[row["logical_root_id"]]
    rel = row["relative_path"]
    result = {k: row[k] for k in ("photo_sha256", "logical_root_id", "relative_path")}
    if rel.startswith("/") or ".." in Path(rel).parts:
        return {**result, "status": "failed", "reason": "unsafe_relative_path"}
    source = os.path.normpath(os.path.join(root, rel))
    if not source.startswith(root + "/"):
        return {**result, "status": "failed", "reason": "containment"}
    ext = Path(rel).suffix.lower() or ".bin"
    sha = row["photo_sha256"]
    dest = output / "photos" / sha[:2] / f"{sha}{ext}"
    result["staged_relative_path"] = str(dest.relative_to(output))
    if dest.is_file() and dest.stat().st_size == row["catalog_size_bytes"]:
        return {**result, "status": "staged", "reason": "already_present"}
    try:
        st = os.stat(source)
    except OSError as error:
        return {**result, "status": "failed", "reason": f"stat_error:{error.errno}"}
    if st.st_size != row["catalog_size_bytes"] or st.st_mtime_ns != row["catalog_mtime_ns"]:
        return {**result, "status": "failed", "reason": "catalog_stat_mismatch"}
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        return {**result, "status": "failed", "reason": "sha256_mismatch"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".tmp-{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return {**result, "status": "staged", "reason": "copied"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-reads", type=Path, required=True)
    parser.add_argument("--source-reads-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.umask(0o007)
    if sha256_file(args.source_reads) != args.source_reads_sha256:
        raise SystemExit("source_reads checksum mismatch")
    if (args.output / "success.json").exists():
        print("complete; no-op")
        return
    rows = pq.read_table(args.source_reads).to_pylist()
    unique: dict[str, dict] = {}
    for row in sorted(rows, key=lambda r: (r["photo_sha256"], r["relation_id"])):
        unique.setdefault(row["photo_sha256"], row)
    todo = [unique[k] for k in sorted(unique)]
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(lambda r: stage_one(r, args.output), todo), 1):
            results.append(result)
            if index % 100 == 0 or index == len(todo):
                rate = index / max(time.time() - started, 1e-6)
                failed = sum(r["status"] != "staged" for r in results)
                print(
                    f"{index}/{len(todo)} failed={failed} rate={rate:.1f}/s "
                    f"eta={(len(todo) - index) / max(rate, 1e-6):.0f}s",
                    flush=True,
                )
    pq.write_table(pa.Table.from_pylist(results), args.output / "manifest.parquet")
    relation_rows = [
        {"relation_id": r["relation_id"], "photo_sha256": r["photo_sha256"]} for r in rows
    ]
    pq.write_table(pa.Table.from_pylist(relation_rows), args.output / "relations.parquet")
    summary = {
        "schema_version": SCHEMA,
        "source_reads_sha256": args.source_reads_sha256,
        "relations": len(rows),
        "unique_photos": len(todo),
        "staged": sum(r["status"] == "staged" for r in results),
        "failed": sum(r["status"] != "staged" for r in results),
        "failure_reasons": {},
        "purpose": "paper-downstream-detection training and evaluation inputs (internal only)",
    }
    for r in results:
        if r["status"] != "staged":
            summary["failure_reasons"][r["reason"]] = summary["failure_reasons"].get(r["reason"], 0) + 1
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    success = {
        "schema_version": SCHEMA + "-success",
        "outputs": {
            name: sha256_file(args.output / name)
            for name in ("manifest.parquet", "relations.parquet", "summary.json")
        },
    }
    (args.output / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
