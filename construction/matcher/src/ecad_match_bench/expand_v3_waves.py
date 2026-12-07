"""Glue for match-expand-v3 waves that preserves the frozen Profile B semantics.

``shortlist``
    The frozen run built the LoMa shortlist once per wave, so every per-side group held at
    most one eight-candidate window and was kept whole (``complete_small_group``). Feeding
    many windows of one side to ``set_level_shortlist`` at once would instead trigger its
    top-k pruning (>22 candidates). This command therefore calls the production
    ``set_level_shortlist.run`` once per ``matcher_batch_index`` partition, concatenates the
    outputs, and fails unless every row is ``complete_small_group`` and every LoMa attempt
    is shortlisted exactly once.

``split-routes``
    Splits merged RoMa attempts into frozen-route (PRIMARY/FALLBACK) and DEFERRED files.
    Only the former may enter the frozen-policy cumulative selection; DEFERRED attempts
    are registration evidence only (ADR 0017/0018).

``subset-frozen``
    Restricts the frozen production RoMa attempts to the boards touched by an execution
    plan (joint F/B selection is board-local, so a board subset is exact). Used by the
    dry run so cumulative selection need not re-rank the whole corpus.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ecad_match_bench import set_level_shortlist
from ecad_match_bench.expand_v3_inputs import sha256_file

VERSION = "match-expand-v3-waves/v1"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _finish(stage: Path, output_dir: Path, names: list[str], extra: dict[str, Any]) -> dict[str, Any]:
    success = {
        "schema_version": f"{VERSION}-success",
        **extra,
        "outputs": {name: sha256_file(stage / name) for name in names},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def _existing(output_dir: Path) -> dict[str, Any] | None:
    if not output_dir.exists():
        return None
    success_path = output_dir / "success.json"
    if not success_path.is_file():
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        if sha256_file(output_dir / name) != digest:
            raise ValueError(f"checksum mismatch: {output_dir / name}")
    return success


def shortlist(*, pairs_path: Path, attempts_path: Path, output_dir: Path) -> dict[str, Any]:
    done = _existing(output_dir)
    if done is not None:
        return done
    pairs = pq.read_table(pairs_path)
    attempts = pq.read_table(attempts_path)
    batch_of = dict(
        zip(pairs["pair_id"].to_pylist(), pairs["matcher_batch_index"].to_pylist(), strict=True)
    )
    attempt_ids = attempts["pair_id"].to_pylist()
    missing = [pair_id for pair_id in attempt_ids if pair_id not in batch_of]
    if missing:
        raise ValueError(f"attempts outside the execution pairs: {len(missing)}")
    batches = sorted({int(batch_of[pair_id]) for pair_id in attempt_ids})
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    work = stage / "partitions"
    work.mkdir(parents=True)
    tables = []
    targets = []
    partitions = []
    for batch in batches:
        ids = [pair_id for pair_id in attempt_ids if int(batch_of[pair_id]) == batch]
        id_array = pa.array(ids)
        part_pairs = work / f"pairs_b{batch:04d}.parquet"
        part_attempts = work / f"attempts_b{batch:04d}.parquet"
        pq.write_table(pairs.filter(pc.is_in(pairs["pair_id"], value_set=id_array)), part_pairs)
        pq.write_table(attempts.filter(pc.is_in(attempts["pair_id"], value_set=id_array)), part_attempts)
        part_out = work / f"shortlist_b{batch:04d}"
        set_level_shortlist.run(pairs_path=part_pairs, attempts_path=part_attempts, output_dir=part_out)
        table = pq.read_table(part_out / "shortlist.parquet")
        reasons = Counter(table["shortlist_reason"].to_pylist())
        if set(reasons) - {"complete_small_group"} or table.num_rows != len(ids):
            raise ValueError(
                f"batch {batch}: shortlist is not the complete window ({dict(reasons)}, {table.num_rows}/{len(ids)})"
            )
        tables.append(table)
        target_table = pq.read_table(part_out / "target_recall.parquet")
        if target_table.num_rows:
            targets.append(target_table)
        partitions.append(
            {
                "matcher_batch_index": batch,
                "pairs": len(ids),
                "shortlist_success_sha256": sha256_file(part_out / "success.json"),
            }
        )
    merged = pa.concat_tables(tables, promote_options="default").sort_by([("pair_id", "ascending")])
    if merged.num_rows != len(set(attempt_ids)) or len(set(merged["pair_id"].to_pylist())) != merged.num_rows:
        raise ValueError("shortlist does not cover every LoMa attempt exactly once")
    pq.write_table(merged, stage / "shortlist.parquet", compression="zstd")
    target_schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("board_side_group_id", pa.string()),
            ("candidate_count", pa.int64()),
            ("identity_rank", pa.int64()),
            ("shortlisted", pa.bool_()),
            ("legacy_score", pa.float64()),
            ("legacy_score_tier", pa.string()),
            ("cascade_rank", pa.int64()),
        ]
    )
    target = (
        pa.concat_tables(targets, promote_options="default")
        if targets
        else pa.Table.from_pylist([], schema=target_schema)
    )
    pq.write_table(target, stage / "target_recall.parquet", compression="zstd")
    shutil.rmtree(work)
    summary = {
        "schema_version": VERSION,
        "command": "shortlist",
        "pairs_sha256": sha256_file(pairs_path),
        "attempts_sha256": sha256_file(attempts_path),
        "shortlisted_pairs": merged.num_rows,
        "partitions": partitions,
        "semantics": "production set_level_shortlist per matcher_batch_index window; every row complete_small_group",
    }
    _write_json(stage / "summary.json", summary)
    return _finish(stage, output_dir, ["shortlist.parquet", "target_recall.parquet", "summary.json"], {"shortlisted_pairs": merged.num_rows})


def split_routes(*, pairs_path: Path, attempts_paths: list[Path], output_dir: Path) -> dict[str, Any]:
    done = _existing(output_dir)
    if done is not None:
        return done
    pairs = pq.read_table(pairs_path, columns=["pair_id", "predicted_route"])
    route = dict(zip(pairs["pair_id"].to_pylist(), pairs["predicted_route"].to_pylist(), strict=True))
    tables = [pq.read_table(path) for path in attempts_paths]
    attempts = pa.concat_tables(tables, promote_options="default")
    routes = [route[pair_id] for pair_id in attempts["pair_id"].to_pylist()]
    frozen_mask = pa.array([value != "DEFERRED" for value in routes])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    frozen = attempts.filter(frozen_mask).sort_by([("pair_id", "ascending")])
    deferred = attempts.filter(pc.invert(frozen_mask)).sort_by([("pair_id", "ascending")])
    pq.write_table(frozen, stage / "attempts_frozen_routes.parquet", compression="zstd")
    pq.write_table(deferred, stage / "attempts_deferred_evidence.parquet", compression="zstd")
    summary = {
        "schema_version": VERSION,
        "command": "split-routes",
        "inputs_sha256": [sha256_file(path) for path in attempts_paths],
        "frozen_route_attempts": frozen.num_rows,
        "deferred_evidence_attempts": deferred.num_rows,
        "route_counts": dict(Counter(routes)),
    }
    _write_json(stage / "summary.json", summary)
    return _finish(
        stage,
        output_dir,
        ["attempts_frozen_routes.parquet", "attempts_deferred_evidence.parquet", "summary.json"],
        {"frozen_route_attempts": frozen.num_rows, "deferred_evidence_attempts": deferred.num_rows},
    )


def concat_roma(*, shard_dirs: list[Path], output_dir: Path) -> dict[str, Any]:
    """Verify a complete RoMa shard set and concatenate attempts and input hashes.

    Same checks as the production ``merge_roma_shortlist_shards`` (per-file checksums,
    one shortlist and one weight file, complete shard indices, unique pair IDs), but the
    large sampled-correspondence tables stay in their shards, indexed by checksum, instead
    of being rewritten into one multi-ten-GB file.
    """
    done = _existing(output_dir)
    if done is not None:
        return done
    summaries = []
    attempts = []
    hashes: dict[str, dict[str, Any]] = {}
    index = []
    for shard in sorted(shard_dirs):
        success = json.loads((shard / "success.json").read_text(encoding="utf-8"))
        for name, key in (
            ("attempts.parquet", "attempts_sha256"),
            ("correspondences.parquet", "correspondences_sha256"),
            ("input_hashes.parquet", "input_hashes_sha256"),
            ("summary.json", "summary_sha256"),
        ):
            if sha256_file(shard / name) != success[key]:
                raise ValueError(f"RoMa shard checksum mismatch: {shard / name}")
        summary = json.loads((shard / "summary.json").read_text(encoding="utf-8"))
        summaries.append(summary)
        attempts.append(pq.read_table(shard / "attempts.parquet"))
        for row in pq.read_table(shard / "input_hashes.parquet").to_pylist():
            previous = hashes.get(row["file_location_id"])
            if previous is not None and previous["content_sha256"] != row["content_sha256"]:
                raise ValueError(f"photo content differs between shards: {row['file_location_id']}")
            hashes[row["file_location_id"]] = row
        index.append(
            {
                "shard_index": int(summary["shard_index"]),
                "shard_dir": str(shard),
                "correspondences_sha256": success["correspondences_sha256"],
                "attempts_sha256": success["attempts_sha256"],
                "planned_pairs": int(summary["planned_pairs"]),
                "runtime_seconds": float(summary["runtime_seconds"]),
                "gpu": str(summary.get("gpu", "")),
            }
        )
    counts = {int(row["shard_count"]) for row in summaries}
    if len(counts) != 1 or {int(row["shard_index"]) for row in summaries} != set(range(next(iter(counts)))):
        raise ValueError("incomplete or inconsistent RoMa shard set")
    if len({row["shortlist_sha256"] for row in summaries}) != 1 or len({row["romav2_weights_sha256"] for row in summaries}) != 1:
        raise ValueError("RoMa shards do not share identical frozen inputs")
    table = pa.concat_tables(attempts, promote_options="default").sort_by([("pair_id", "ascending")])
    if len(set(table["pair_id"].to_pylist())) != table.num_rows:
        raise ValueError("duplicate pair IDs across RoMa shards")
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(table, stage / "attempts.parquet", compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(sorted(hashes.values(), key=lambda row: row["file_location_id"])),
        stage / "input_hashes.parquet",
        compression="zstd",
    )
    pq.write_table(pa.Table.from_pylist(sorted(index, key=lambda row: row["shard_index"])), stage / "shard_index.parquet")
    summary = {
        "schema_version": VERSION,
        "command": "concat-roma",
        "attempts": table.num_rows,
        "shards": len(index),
        "input_files": len(hashes),
        "runtime_seconds_sum": sum(row["runtime_seconds"] for row in index),
        "gpus": dict(Counter(row["gpu"] for row in index)),
        "q75_status_counts": dict(Counter(table["q75_status"].to_pylist())),
        "shortlist_sha256": summaries[0]["shortlist_sha256"],
        "romav2_weights_sha256": summaries[0]["romav2_weights_sha256"],
        "correspondences": "kept per shard; see shard_index.parquet",
    }
    _write_json(stage / "summary.json", summary)
    return _finish(
        stage,
        output_dir,
        ["attempts.parquet", "input_hashes.parquet", "shard_index.parquet", "summary.json"],
        {"attempts": table.num_rows},
    )


def subset_frozen(*, execution_pairs_path: Path, frozen_attempts_paths: list[Path], output_dir: Path) -> dict[str, Any]:
    return _subset_frozen(execution_pairs_path, frozen_attempts_paths, output_dir)


def relocate_attempts(
    *args: Any, **kwargs: Any
) -> dict[str, Any]:
    return _relocate_attempts(*args, **kwargs)


def localize(
    *,
    pairs_path: Path,
    staging_dir: Path,
    local_root: Path,
    mode: str,
    shard_index: int,
    shard_count: int,
    workers: int = 12,
) -> dict[str, Any]:
    """Copy exactly one shard's photos/renders from the NFS staging tree to node scratch.
    Shard-local instead of a whole-corpus unpack per node, so concurrent NFS reads stay
    bounded by the shard (2026-09-28). The shard is selected with
    the production modules' own rules: ``features`` = assets with
    ``sha256(asset_id)[:8] % shard_count == shard_index`` (``loma_feature_cache``);
    ``pairs`` = pairs with the same rule on ``pair_id`` (``loma_cached_match``,
    ``roma_shortlist_match``). Copies keep nanosecond mtimes; existing complete copies (same
    size) are reused, so tasks sharing a node share files.
    """
    import hashlib
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor

    def selected(key: str) -> bool:
        return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % shard_count == shard_index

    columns = ["pair_id", "photo_file_location_id", "photo_path", "render_sha256", "render_path", "render_meta_path"]
    rows = pq.read_table(pairs_path, columns=columns).to_pylist()
    needed: set[str] = set()
    for row in rows:
        if mode == "features":
            if selected(f"photo:{row['photo_file_location_id']}"):
                needed.add(row["photo_path"])
            if selected(f"render:{row['render_sha256']}"):
                needed.add(row["render_path"])
        elif mode == "pairs":
            if selected(row["pair_id"]):
                needed.update((row["photo_path"], row["render_path"], row["render_meta_path"]))
        else:
            raise ValueError(f"unknown localize mode {mode}")
    started = time.monotonic()

    def copy(local: str) -> tuple[int, int]:
        destination = Path(local)
        source = staging_dir / destination.relative_to(local_root)
        observed = source.stat()
        if destination.is_file() and destination.stat().st_size == observed.st_size:
            return 0, 0
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
        shutil.copyfile(source, temporary)
        os.utime(temporary, ns=(observed.st_atime_ns, observed.st_mtime_ns))
        os.replace(temporary, destination)
        return 1, observed.st_size

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(copy, sorted(needed)))
    return {
        "mode": mode,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "files_needed": len(needed),
        "files_copied": sum(value[0] for value in results),
        "bytes_copied": sum(value[1] for value in results),
        "seconds": round(time.monotonic() - started, 1),
        "workers": workers,
    }


def _relocate_attempts(
    *, frozen_pairs_path: Path, relocated_pairs_path: Path, attempts_paths: list[Path], output_dir: Path
) -> dict[str, Any]:
    """Point frozen attempts' runtime ``photo_path``/``render_path`` at the staged copies.

    The cascade re-reads ``render_path`` from each attempt row; relocating avoids ~560k
    reads on degraded storage. Every other column is unchanged, and each rewritten path
    must equal the frozen manifest path before relocation (so the staged copy's checksum
    proof in the staging manifest applies).
    """
    done = _existing(output_dir)
    if done is not None:
        return done
    frozen = pq.read_table(frozen_pairs_path, columns=["pair_id", "photo_path", "render_path"])
    relocated = pq.read_table(relocated_pairs_path, columns=["pair_id", "photo_path", "render_path"])
    if frozen["pair_id"].to_pylist() != relocated["pair_id"].to_pylist():
        raise ValueError("relocated pairs are not row-aligned with the frozen pairs")
    old = {
        pair_id: (photo, render)
        for pair_id, photo, render in zip(
            frozen["pair_id"].to_pylist(), frozen["photo_path"].to_pylist(), frozen["render_path"].to_pylist(), strict=True
        )
    }
    new = {
        pair_id: (photo, render)
        for pair_id, photo, render in zip(
            relocated["pair_id"].to_pylist(), relocated["photo_path"].to_pylist(), relocated["render_path"].to_pylist(), strict=True
        )
    }
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    names = []
    counts = {}
    for index, path in enumerate(attempts_paths):
        table = pq.read_table(path)
        ids = table["pair_id"].to_pylist()
        for pair_id, photo, render in zip(ids, table["photo_path"].to_pylist(), table["render_path"].to_pylist(), strict=True):
            if (photo, render) != old[pair_id]:
                raise ValueError(f"attempt path differs from the frozen manifest: {pair_id}")
        for column, position in (("photo_path", 0), ("render_path", 1)):
            table = table.set_column(
                table.schema.get_field_index(column), column, pa.array([new[pair_id][position] for pair_id in ids])
            )
        name = f"attempts_{index:02d}.parquet"
        pq.write_table(table, stage / name, compression="zstd")
        names.append(name)
        counts[name] = {"source": str(path), "source_sha256": sha256_file(path), "rows": table.num_rows}
    _write_json(stage / "summary.json", {"schema_version": VERSION, "command": "relocate-attempts", "files": counts})
    return _finish(stage, output_dir, names + ["summary.json"], {"files": len(names)})


def _subset_frozen(execution_pairs_path: Path, frozen_attempts_paths: list[Path], output_dir: Path) -> dict[str, Any]:
    done = _existing(output_dir)
    if done is not None:
        return done
    boards = pa.array(sorted(set(pq.read_table(execution_pairs_path, columns=["board_group_id"])["board_group_id"].to_pylist())))
    tables = []
    for path in frozen_attempts_paths:
        table = pq.read_table(path)
        tables.append(table.filter(pc.is_in(table["board_group_id"], value_set=boards)))
    subset = pa.concat_tables(tables, promote_options="default").sort_by([("pair_id", "ascending")])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(subset, stage / "frozen_attempts_subset.parquet", compression="zstd")
    summary = {
        "schema_version": VERSION,
        "command": "subset-frozen",
        "boards": len(boards),
        "frozen_attempts_in_subset": subset.num_rows,
        "inputs_sha256": [sha256_file(path) for path in frozen_attempts_paths],
        "execution_pairs_sha256": sha256_file(execution_pairs_path),
    }
    _write_json(stage / "summary.json", summary)
    return _finish(stage, output_dir, ["frozen_attempts_subset.parquet", "summary.json"], {"frozen_attempts_in_subset": subset.num_rows})


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    four = commands.add_parser("concat-roma")
    four.add_argument("--shard", type=Path, action="append", required=True)
    four.add_argument("--output-dir", type=Path, required=True)
    five = commands.add_parser("relocate-attempts")
    six = commands.add_parser("localize")
    six.add_argument("--pairs", type=Path, required=True)
    six.add_argument("--staging-dir", type=Path, required=True)
    six.add_argument("--local-root", type=Path, required=True)
    six.add_argument("--mode", choices=["features", "pairs"], required=True)
    six.add_argument("--shard-index", type=int, required=True)
    six.add_argument("--shard-count", type=int, required=True)
    six.add_argument("--workers", type=int, default=12)
    five.add_argument("--frozen-pairs", type=Path, required=True)
    five.add_argument("--relocated-pairs", type=Path, required=True)
    five.add_argument("--attempts", type=Path, action="append", required=True)
    five.add_argument("--output-dir", type=Path, required=True)
    one = commands.add_parser("shortlist")
    one.add_argument("--pairs", type=Path, required=True)
    one.add_argument("--attempts", type=Path, required=True)
    one.add_argument("--output-dir", type=Path, required=True)
    two = commands.add_parser("split-routes")
    two.add_argument("--pairs", type=Path, required=True)
    two.add_argument("--attempts", type=Path, action="append", required=True)
    two.add_argument("--output-dir", type=Path, required=True)
    three = commands.add_parser("subset-frozen")
    three.add_argument("--execution-pairs", type=Path, required=True)
    three.add_argument("--frozen-attempts", type=Path, action="append", required=True)
    three.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "localize":
        result = localize(
            pairs_path=args.pairs,
            staging_dir=args.staging_dir,
            local_root=args.local_root,
            mode=args.mode,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            workers=args.workers,
        )
    elif args.command == "relocate-attempts":
        result = relocate_attempts(
            frozen_pairs_path=args.frozen_pairs,
            relocated_pairs_path=args.relocated_pairs,
            attempts_paths=args.attempts,
            output_dir=args.output_dir,
        )
    elif args.command == "concat-roma":
        result = concat_roma(shard_dirs=args.shard, output_dir=args.output_dir)
    elif args.command == "shortlist":
        result = shortlist(pairs_path=args.pairs, attempts_path=args.attempts, output_dir=args.output_dir)
    elif args.command == "split-routes":
        result = split_routes(pairs_path=args.pairs, attempts_paths=args.attempts, output_dir=args.output_dir)
    else:
        result = subset_frozen(
            execution_pairs_path=args.execution_pairs,
            frozen_attempts_paths=args.frozen_attempts,
            output_dir=args.output_dir,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
