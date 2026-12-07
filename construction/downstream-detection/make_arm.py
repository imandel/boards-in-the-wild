#!/usr/bin/env python3
"""Deterministic arm views (A, B, C) over receipt-bound tile sets.

`plan`  : write the arm manifest (entries -> tile ids, replication) from tiles.parquet files.
`build` : materialize a LightlyTrain YOLO directory of symlinks from the manifest and locally
          extracted tile directories, verifying every JPEG SHA-256.

Balance rule (v4 precedent): the smaller source's train tiles are replicated in SHA-256 rank
order, each floor(n_big/n_small) times plus one more for the first (n_big mod n_small), so both
sources contribute exactly n_big entries. Arm A has FPIC train tiles only.
Internal val (monitor only): the 256 FPIC val tiles with the lowest JPEG SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "paper-downstream-arm/v1"
VAL_TILES = 256


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tiles(tile_dir: Path, expected_success: str) -> list[dict]:
    if sha256_file(tile_dir / "success.json") != expected_success:
        raise SystemExit(f"tile receipt mismatch: {tile_dir}")
    success = json.loads((tile_dir / "success.json").read_text())
    if sha256_file(tile_dir / "tiles.parquet") != success["outputs"]["tiles.parquet"]:
        raise SystemExit(f"tiles.parquet drift: {tile_dir}")
    return pq.read_table(tile_dir / "tiles.parquet").to_pylist()


def replicate(tiles: list[dict], target: int) -> list[tuple[dict, int]]:
    ranked = sorted(tiles, key=lambda t: t["jpg_sha256"])
    base, extra = divmod(target, len(ranked))
    out = []
    for index, tile in enumerate(ranked):
        for copy in range(base + (1 if index < extra else 0)):
            out.append((tile, copy))
    return out


def plan(args) -> None:
    fpic = load_tiles(args.fpic_tiles, args.fpic_success)
    corpus = load_tiles(args.corpus_tiles, args.corpus_success) if args.corpus_tiles else []
    fpic_train = [t for t in fpic if t["split"] == "train"]
    fpic_val = sorted((t for t in fpic if t["split"] == "val"), key=lambda t: t["jpg_sha256"])[:VAL_TILES]
    corpus_train = [t for t in corpus if t["split"] == "train"]
    if args.arm == "A":
        if corpus_train:
            raise SystemExit("arm A takes no corpus tiles")
        entries = [(t, 0) for t in sorted(fpic_train, key=lambda t: t["jpg_sha256"])]
    else:
        if args.arm == "C":
            keep = set(json.loads(args.c_families.read_text()))
            corpus_train = [t for t in corpus_train if t["family_id"] in keep]
        if not corpus_train:
            raise SystemExit("mixed arm has no corpus tiles")
        target = max(len(fpic_train), len(corpus_train))
        entries = replicate(fpic_train, target) + replicate(corpus_train, target)
    rows = []
    for tile, copy in entries:
        rows.append(
            {
                "entry": f"{tile['tile_id']}__r{copy:03d}",
                "split": "train",
                "tile_id": tile["tile_id"],
                "source": tile["source"],
                "family_id": tile["family_id"],
                "jpg_sha256": tile["jpg_sha256"],
                "labels": tile["labels"],
            }
        )
    for tile in fpic_val:
        rows.append(
            {
                "entry": f"{tile['tile_id']}__r000",
                "split": "val",
                "tile_id": tile["tile_id"],
                "source": tile["source"],
                "family_id": tile["family_id"],
                "jpg_sha256": tile["jpg_sha256"],
                "labels": tile["labels"],
            }
        )
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "arm_manifest.parquet")
    train = [r for r in rows if r["split"] == "train"]
    summary = {
        "schema_version": SCHEMA,
        "arm": args.arm,
        "fpic_tiles_success_sha256": args.fpic_success,
        "corpus_tiles_success_sha256": args.corpus_success,
        "c_families_sha256": sha256_file(args.c_families) if args.c_families else None,
        "train_entries": len(train),
        "train_entries_by_source": {
            s: sum(r["source"] == s for r in train) for s in sorted({r["source"] for r in train})
        },
        "unique_train_tiles_by_source": {
            s: len({r["tile_id"] for r in train if r["source"] == s})
            for s in sorted({r["source"] for r in train})
        },
        "train_label_occurrences": sum(r["labels"] for r in train),
        "val_entries": sum(r["split"] == "val" for r in rows),
        "corpus_families": len({r["family_id"] for r in train if r["source"] != "fpic"}),
        "make_arm_sha256": sha256_file(Path(__file__)),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    success = {
        "schema_version": SCHEMA + "-success",
        "outputs": {
            n: sha256_file(args.output / n) for n in ("arm_manifest.parquet", "summary.json")
        },
    }
    (args.output / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


def build(args) -> None:
    arm = args.arm_dir
    if sha256_file(arm / "success.json") != args.arm_success:
        raise SystemExit("arm receipt mismatch")
    rows = pq.read_table(arm / "arm_manifest.parquet").to_pylist()
    roots = [Path(p) for p in args.tile_roots]
    where: dict[str, Path] = {}
    for root in roots:
        for row in pq.read_table(root / "tiles.parquet", columns=["tile_id"]).to_pylist():
            where[row["tile_id"]] = root
    out = args.output
    verified: set[str] = set()
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=False)
        (out / "labels" / split).mkdir(parents=True, exist_ok=False)
    for row in rows:
        root = where[row["tile_id"]]
        image = root / "images" / f"{row['tile_id']}.jpg"
        label = root / "labels" / f"{row['tile_id']}.txt"
        if row["tile_id"] not in verified:
            if sha256_file(image) != row["jpg_sha256"]:
                raise SystemExit(f"tile jpg drift {row['tile_id']}")
            verified.add(row["tile_id"])
        os.symlink(image, out / "images" / row["split"] / f"{row['entry']}.jpg")
        os.symlink(label, out / "labels" / row["split"] / f"{row['entry']}.txt")
    (out / "dataset.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: component\n"
    )
    print(json.dumps({"entries": len(rows), "unique_tiles_verified": len(verified)}))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--arm", choices=["A", "B", "C"], required=True)
    p.add_argument("--fpic-tiles", type=Path, required=True)
    p.add_argument("--fpic-success", required=True)
    p.add_argument("--corpus-tiles", type=Path)
    p.add_argument("--corpus-success")
    p.add_argument("--c-families", type=Path)
    p.add_argument("--output", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--arm-dir", type=Path, required=True)
    b.add_argument("--arm-success", required=True)
    b.add_argument("--tile-roots", nargs="+", required=True)
    b.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o007)
    plan(args) if args.command == "plan" else build(args)


if __name__ == "__main__":
    main()
