#!/usr/bin/env python3
"""Deterministic 512/256 one-class detector tiles for the paper downstream experiment.

The tile/label rule is the detector-v3/v4 FPIC-domain rule from
`experiments/component_detection` (tiler v2): windows start every `stride` pixels with the
last window flush to the image edge (windows past a short edge are black-padded), a box is a
positive in a tile only if its centre lies in the tile *and* at least 50% of its area is
retained, and at most one truly empty tile (no box intersection) per image is kept,
SHA-256 ranked. The geometry helpers are imported from that tiler, not re-implemented.

Input: a source JSONL (one row per image: image_id, source, path, sha256, width, height,
family_id, split, boxes=[[x,y,w,h],...]) written by `build_sources.py`.
Output: a directory with `images/<tile_id>.jpg`, `labels/<tile_id>.txt` (YOLO, class 0),
`tiles.parquet`, `summary.json`, `success.json`; then optionally a single tar.

Images are decoded with OpenCV `IMREAD_COLOR` (EXIF orientation applied), the corpus
photo-frame convention `matcher_cv2_imread_color_exif_applied/v1`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "component_detection" / "src"))

from component_detection.tiler import _intersection, _positions  # noqa: E402

SCHEMA = "paper-downstream-tiles/v1"
TILE = 512
STRIDE = 256
MIN_RETAINED = 0.5
MAX_EMPTY = 1
MIN_SIDE_PX = 1.0
TILED_SPLITS = {"train", "val"}  # boxes thinner than 1 px after clipping are not emitted (all sources)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tile_id(image_id: str, left: int, top: int) -> str:
    payload = f"{SCHEMA}\0{image_id}\0{TILE}\0{STRIDE}\0{left}\0{top}"
    return "tile_" + hashlib.sha256(payload.encode()).hexdigest()[:24]


def tile_image(row: dict, out: str) -> list[dict]:
    import cv2
    import numpy as np
    from PIL import Image

    out_dir = Path(out)
    data = Path(row["path"]).read_bytes()
    if sha256_bytes(data) != row["sha256"]:
        raise RuntimeError(f"image checksum drift: {row['image_id']}")
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError(f"decode failed: {row['image_id']}")
    height, width = decoded.shape[:2]
    if (width, height) != (int(row["width"]), int(row["height"])):
        raise RuntimeError(
            f"frame mismatch {row['image_id']}: {(width, height)} vs {(row['width'], row['height'])}"
        )
    image = Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))
    boxes = [
        {"x": float(b[0]), "y": float(b[1]), "w": float(b[2]), "h": float(b[3])}
        for b in row["boxes"]
    ]
    positive, empty = [], []
    for top in _positions(height, TILE, STRIDE):
        for left in _positions(width, TILE, STRIDE):
            selected, any_hit = [], False
            for box in boxes:
                x1, y1, cw, ch, retained = _intersection(box, left, top, TILE)
                if cw > 0 and ch > 0:
                    any_hit = True
                cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
                if (
                    left <= cx < left + TILE
                    and top <= cy < top + TILE
                    and retained >= MIN_RETAINED
                    and cw >= MIN_SIDE_PX
                    and ch >= MIN_SIDE_PX
                ):
                    selected.append((x1 - left, y1 - top, cw, ch))
            plan = {"left": left, "top": top, "selected": selected}
            if selected:
                positive.append(plan)
            elif not any_hit:
                empty.append(plan)
    empty.sort(
        key=lambda p: hashlib.sha256(
            f"empty/v2\0{row['image_id']}\0{p['left']}\0{p['top']}".encode()
        ).hexdigest()
    )
    plans = sorted(positive + empty[:MAX_EMPTY], key=lambda p: (p["top"], p["left"]))
    rows = []
    for plan in plans:
        tid = tile_id(row["image_id"], plan["left"], plan["top"])
        canvas = Image.new("RGB", (TILE, TILE), (0, 0, 0))
        canvas.paste(
            image.crop(
                (
                    plan["left"],
                    plan["top"],
                    min(plan["left"] + TILE, width),
                    min(plan["top"] + TILE, height),
                )
            ),
            (0, 0),
        )
        jpg = out_dir / "images" / f"{tid}.jpg"
        canvas.save(jpg, format="JPEG", quality=95, subsampling=0, optimize=False)
        lines = [
            "0 "
            + " ".join(
                f"{v:.10f}" for v in ((x + w / 2) / TILE, (y + h / 2) / TILE, w / TILE, h / TILE)
            )
            for x, y, w, h in plan["selected"]
        ]
        (out_dir / "labels" / f"{tid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append(
            {
                "tile_id": tid,
                "image_id": row["image_id"],
                "source": row["source"],
                "family_id": row["family_id"],
                "split": row["split"],
                "left": plan["left"],
                "top": plan["top"],
                "labels": len(plan["selected"]),
                "jpg_sha256": sha256_bytes(jpg.read_bytes()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--sources-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.umask(0o007)
    if hashlib.sha256(args.sources.read_bytes()).hexdigest() != args.sources_sha256:
        raise SystemExit("sources checksum mismatch")
    if args.output.exists():
        raise SystemExit(f"output exists: {args.output}")
    rows = [json.loads(line) for line in args.sources.read_text().splitlines() if line.strip()]
    held_out = sum(r["split"] not in TILED_SPLITS for r in rows)
    rows = [r for r in rows if r["split"] in TILED_SPLITS]  # held-out test images are never tiled
    rows.sort(key=lambda r: r["image_id"])
    tmp = args.output.with_name(args.output.name + ".tmp")
    (tmp / "images").mkdir(parents=True)
    (tmp / "labels").mkdir(parents=True)
    tiles: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(tile_image, rows, [str(tmp)] * len(rows)), 1):
            tiles.extend(result)
            if index % 50 == 0 or index == len(rows):
                print(f"{index}/{len(rows)} images, {len(tiles)} tiles", flush=True)
    tiles.sort(key=lambda r: r["tile_id"])
    if len({t["tile_id"] for t in tiles}) != len(tiles):
        raise RuntimeError("duplicate tile ids")
    pq.write_table(pa.Table.from_pylist(tiles), tmp / "tiles.parquet")
    summary = {
        "schema_version": SCHEMA,
        "sources_sha256": args.sources_sha256,
        "tile": TILE,
        "stride": STRIDE,
        "min_retained_area": MIN_RETAINED,
        "max_empty_per_image": MAX_EMPTY,
        "min_side_px": MIN_SIDE_PX,
        "images": len(rows),
        "held_out_images_not_tiled": held_out,
        "tiles": len(tiles),
        "labels": sum(t["labels"] for t in tiles),
        "empty_tiles": sum(t["labels"] == 0 for t in tiles),
        "by_split": {
            s: sum(t["split"] == s for t in tiles) for s in sorted({t["split"] for t in tiles})
        },
        "tiler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    success = {
        "schema_version": SCHEMA + "-success",
        "outputs": {
            n: hashlib.sha256((tmp / n).read_bytes()).hexdigest()
            for n in ("tiles.parquet", "summary.json")
        },
    }
    (tmp / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
