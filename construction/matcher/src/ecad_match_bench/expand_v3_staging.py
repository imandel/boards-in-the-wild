"""Stage every match-expand-v3 matcher input off degraded storage, then relocate pairs.

Bulk copy of exactly the files named by the frozen ``pair_manifest_v1`` rows (decision
0008: manifest-bound exact reads, no enumeration): candidate photos (by photo location),
registration renders and their render metadata (by content hash). Bounded concurrency,
append-only journal (resumable), progress log, per-file SHA-256.

* photos: lstat must be a regular file whose size and mtime_ns equal the catalog values;
  the copy keeps the catalog mtime_ns so the production preflight passes unchanged;
* renders / render metadata: content SHA-256 must equal ``render_sha256`` /
  ``render_meta_sha256`` from the frozen manifest.

``relocated_pairs.parquet`` is the frozen pairs table with only ``photo_path``,
``render_path`` and ``render_meta_path`` pointing at the staged copies (runtime locations,
never identity). Rows whose file failed to stage keep their original path and are listed.
Staged files are a disposable cache (group-only permissions); originals are untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_inputs import sha256_file

VERSION = "match-expand-v3-staging/v1"


def _key_dir(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:2]


def _items(pairs: pa.Table, root: Path) -> list[dict[str, Any]]:
    items: dict[tuple[str, str], dict[str, Any]] = {}
    columns = pairs.select(
        [
            "photo_file_location_id",
            "photo_path",
            "catalog_size_bytes",
            "catalog_mtime_ns",
            "render_path",
            "render_sha256",
            "render_meta_path",
            "render_meta_sha256",
        ]
    ).to_pylist()
    for row in columns:
        location = str(row["photo_file_location_id"])
        suffix = Path(str(row["photo_path"])).suffix.lower()[:8]
        items.setdefault(
            ("photo", location),
            {
                "kind": "photo",
                "key": location,
                "source_path": str(row["photo_path"]),
                "dest_path": str(root / "photos" / _key_dir(location) / f"{location}{suffix}"),
                "expected_size": int(row["catalog_size_bytes"]),
                "expected_mtime_ns": int(row["catalog_mtime_ns"]),
                "expected_sha256": "",
            },
        )
        for kind, path_key, sha_key, ext in (
            ("render", "render_path", "render_sha256", ".png"),
            ("render_meta", "render_meta_path", "render_meta_sha256", ".json"),
        ):
            digest = str(row[sha_key])
            items.setdefault(
                (kind, digest),
                {
                    "kind": kind,
                    "key": digest,
                    "source_path": str(row[path_key]),
                    "dest_path": str(root / kind / digest[:2] / f"{digest}{ext}"),
                    "expected_size": None,
                    "expected_mtime_ns": None,
                    "expected_sha256": digest,
                },
            )
    return sorted(items.values(), key=lambda item: (item["kind"], item["key"]))


def _stage_one(item: dict[str, Any]) -> dict[str, Any]:
    source = Path(item["source_path"])
    dest = Path(item["dest_path"])
    result = {**item, "status": "failed", "sha256": "", "size_bytes": None, "error": ""}
    try:
        observed = os.lstat(source)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError("source is not a regular file")
        if item["expected_size"] is not None and observed.st_size != item["expected_size"]:
            raise ValueError("size drift against catalog")
        if item["expected_mtime_ns"] is not None and observed.st_mtime_ns != item["expected_mtime_ns"]:
            raise ValueError("mtime drift against catalog")
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if item["expected_sha256"] and digest != item["expected_sha256"]:
            raise ValueError("content hash mismatch against frozen manifest")
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        temporary.write_bytes(data)
        os.utime(temporary, ns=(observed.st_atime_ns, observed.st_mtime_ns))
        os.replace(temporary, dest)
        result.update(status="staged", sha256=digest, size_bytes=len(data))
    except Exception as exc:  # preserved as a structured failure row
        result["error"] = f"{exc.__class__.__name__}: {exc}"[:500]
    return result


def build(*, pairs_path: Path, output_dir: Path, workers: int = 12, progress_every: int = 1000) -> dict[str, Any]:
    os.umask(0o007)
    success_path = output_dir / "success.json"
    if success_path.is_file():
        success = json.loads(success_path.read_text(encoding="utf-8"))
        for name, digest in success["outputs"].items():
            if sha256_file(output_dir / name) != digest:
                raise ValueError(f"staging checksum mismatch: {name}")
        return success
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = pq.read_table(pairs_path)
    items = _items(pairs, output_dir)
    journal_path = output_dir / "journal.jsonl"
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if journal_path.is_file():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["status"] == "staged" and Path(row["dest_path"]).is_file() and Path(row["dest_path"]).stat().st_size == row["size_bytes"]:
                done[(row["kind"], row["key"])] = row
    todo = [item for item in items if (item["kind"], item["key"]) not in done]
    progress_path = output_dir / "progress.log"
    lock = threading.Lock()
    started = time.monotonic()
    counts = {"staged": 0, "failed": 0, "bytes": 0}
    results: list[dict[str, Any]] = []
    with journal_path.open("a", encoding="utf-8") as journal, progress_path.open("a", encoding="utf-8") as progress:
        progress.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} start total={len(items)} resumed={len(done)} todo={len(todo)} workers={workers}\n")
        progress.flush()

        def record(result: dict[str, Any]) -> None:
            with lock:
                journal.write(json.dumps(result, sort_keys=True) + "\n")
                journal.flush()
                results.append(result)
                counts[result["status"]] += 1
                counts["bytes"] += int(result["size_bytes"] or 0)
                finished = counts["staged"] + counts["failed"]
                if finished % progress_every == 0 or finished == len(todo):
                    elapsed = time.monotonic() - started
                    rate = finished / elapsed if elapsed else 0.0
                    eta = (len(todo) - finished) / rate if rate else float("inf")
                    progress.write(
                        f"{time.strftime('%Y-%m-%dT%H:%M:%S')} done={finished}/{len(todo)} staged={counts['staged']} "
                        f"failed={counts['failed']} GB={counts['bytes'] / 1e9:.2f} rate={rate:.1f}/s eta_min={eta / 60:.1f}\n"
                    )
                    progress.flush()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(_stage_one, todo):
                record(result)
    final = dict(done)
    for row in results:
        final[(row["kind"], row["key"])] = row
    manifest_rows = [final[(item["kind"], item["key"])] for item in items]
    staged = {(row["kind"], row["key"]): row["dest_path"] for row in manifest_rows if row["status"] == "staged"}
    failed = [row for row in manifest_rows if row["status"] != "staged"]

    def relocate(column: str, kind: str, key_column: str) -> pa.Array:
        keys = pairs[key_column].to_pylist()
        originals = pairs[column].to_pylist()
        return pa.array([staged.get((kind, str(key)), original) for key, original in zip(keys, originals, strict=True)])

    relocated = pairs
    for column, kind, key_column in (
        ("photo_path", "photo", "photo_file_location_id"),
        ("render_path", "render", "render_sha256"),
        ("render_meta_path", "render_meta", "render_meta_sha256"),
    ):
        relocated = relocated.set_column(relocated.schema.get_field_index(column), column, relocate(column, kind, key_column))
    unchanged = [name for name in pairs.column_names if name not in {"photo_path", "render_path", "render_meta_path"}]
    if not relocated.select(unchanged).equals(pairs.select(unchanged)):
        raise ValueError("relocation changed a non-path column")
    pq.write_table(relocated, output_dir / "relocated_pairs.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(manifest_rows), output_dir / "staging_manifest.parquet", compression="zstd")
    by_kind: dict[str, dict[str, int]] = {}
    for row in manifest_rows:
        entry = by_kind.setdefault(row["kind"], {"staged": 0, "failed": 0, "bytes": 0})
        entry["staged" if row["status"] == "staged" else "failed"] += 1
        entry["bytes"] += int(row["size_bytes"] or 0)
    summary = {
        "schema_version": VERSION,
        "pairs_sha256": sha256_file(pairs_path),
        "items": len(items),
        "by_kind": by_kind,
        "failures": [{k: row[k] for k in ("kind", "key", "source_path", "error")} for row in failed],
        "rows_keeping_original_path": {
            "photo": int(pc.sum(pc.equal(relocated["photo_path"], pairs["photo_path"])).as_py() or 0),
            "render": int(pc.sum(pc.equal(relocated["render_path"], pairs["render_path"])).as_py() or 0),
        },
        "workers": workers,
        "legacy_access": "exact manifest rows only; lstat + read; no enumeration; no writes to legacy roots",
        "retention": "disposable staging cache; originals remain authoritative",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    names = ["relocated_pairs.parquet", "staging_manifest.parquet", "summary.json"]
    success = {
        "schema_version": f"{VERSION}-success",
        "failed_items": len(failed),
        "outputs": {name: sha256_file(output_dir / name) for name in names},
    }
    (output_dir / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    pack_parser = commands.add_parser("pack")
    pack_parser.add_argument("--staging-dir", type=Path, required=True)
    pack_parser.add_argument("--tar", type=Path, required=True)
    pack_parser.add_argument("--local-root", type=Path, required=True)
    pack_parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.command == "pack":
        result = pack(staging_dir=args.staging_dir, tar_path=args.tar, local_root=args.local_root, workers=args.workers)
    else:
        result = build(pairs_path=args.pairs, output_dir=args.output_dir, workers=args.workers)
    print(json.dumps(result, indent=2, sort_keys=True))


def pack(*, staging_dir: Path, tar_path: Path, local_root: Path, workers: int = 32) -> dict[str, Any]:
    """Pack the staged files into one POSIX tar and write node-local relocated pairs.

    NFS open latency (~0.2 s per file on both shared filesystems) dominates the matcher's
    per-pair I/O. Jobs unpack this tar once per node under ``local_root`` (flock) and read
    ``relocated_pairs_local.parquet``. PAX headers keep nanosecond mtimes, so the production
    size/mtime preflight passes unchanged on the unpacked copies.
    """
    import io
    import tarfile

    success_path = tar_path.with_suffix(".success.json")
    if success_path.is_file():
        return json.loads(success_path.read_text(encoding="utf-8"))
    manifest = pq.read_table(staging_dir / "staging_manifest.parquet").to_pylist()
    rows = sorted((row for row in manifest if row["status"] == "staged"), key=lambda row: row["dest_path"])

    def load(row: dict[str, Any]) -> tuple[dict[str, Any], bytes, os.stat_result]:
        path = Path(row["dest_path"])
        return row, path.read_bytes(), path.stat()

    temporary = tar_path.with_name(f".{tar_path.name}.tmp.{os.getpid()}")
    count = 0
    chunk = 1000  # bounded read-ahead: an unbounded map buffered the whole corpus in memory
    with tarfile.open(temporary, "w", format=tarfile.PAX_FORMAT) as archive, ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rows), chunk):
            for row, data, observed in pool.map(load, rows[start : start + chunk]):
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError(f"staged file changed: {row['dest_path']}")
                relative = str(Path(row["dest_path"]).relative_to(staging_dir))
                info = tarfile.TarInfo(relative)
                info.size = len(data)
                info.mode = 0o640
                info.mtime = observed.st_mtime_ns // 10**9
                info.pax_headers = {"mtime": f"{observed.st_mtime_ns // 10**9}.{observed.st_mtime_ns % 10**9:09d}"}
                archive.addfile(info, io.BytesIO(data))
                count += 1
            print(f"packed {count}/{len(rows)}", flush=True)
    os.replace(temporary, tar_path)
    pairs = pq.read_table(staging_dir / "relocated_pairs.parquet")
    local = pairs
    for column in ("photo_path", "render_path", "render_meta_path"):
        values = [str(local_root / Path(value).relative_to(staging_dir)) for value in pairs[column].to_pylist()]
        local = local.set_column(local.schema.get_field_index(column), column, pa.array(values))
    local_pairs = staging_dir.parent / (staging_dir.name + "-local-pairs") / "relocated_pairs_local.parquet"
    local_pairs.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(local, local_pairs, compression="zstd")
    result = {
        "schema_version": f"{VERSION}-pack",
        "files": count,
        "tar": str(tar_path),
        "tar_sha256": sha256_file(tar_path),
        "tar_bytes": tar_path.stat().st_size,
        "local_root": str(local_root),
        "relocated_pairs_local": str(local_pairs),
        "relocated_pairs_local_sha256": sha256_file(local_pairs),
    }
    success_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
