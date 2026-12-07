"""Render compact contact sheets for representative adaptive-ranking outcomes."""
from __future__ import annotations

import argparse
import html
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageOps

from photo_ranking.runtime_paths import parse_root_bindings, validate_catalog_source


def read(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def validate(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    return validate_catalog_source(row, roots)


def top(rows: list[dict[str, Any]], scores: dict[str, float], count: int) -> list[str]:
    return [row["example_id"] for row in sorted(rows, key=lambda row: (-scores.get(row["example_id"], -1e9), row["example_id"]))[:count]]


def image_card(
    row: dict[str, Any], detector: dict[str, Any], out: Path, roots: dict[str, Path]
) -> tuple[str, str]:
    source_path = validate(row, roots)
    with Image.open(source_path) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
    detector_image = original.copy()
    detector_image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    image = original.copy()
    image.thumbnail((800, 600), Image.Resampling.LANCZOS)
    box = detector.get("board_bbox_xyxy")
    crop = image
    if box:
        x1, y1, x2, y2 = box
        display_box = [
            int(x1 * image.width / detector_image.width),
            int(y1 * image.height / detector_image.height),
            int(x2 * image.width / detector_image.width),
            int(y2 * image.height / detector_image.height),
        ]
        draw = ImageDraw.Draw(image)
        draw.rectangle(display_box, outline="#e00000", width=4)
        pad = int(0.05 * max(display_box[2] - display_box[0], display_box[3] - display_box[1]))
        crop = image.crop((max(0, display_box[0] - pad), max(0, display_box[1] - pad), min(image.width, display_box[2] + pad), min(image.height, display_box[3] + pad)))
    board_name = f"{row['example_id']}__board.jpg"
    crop_name = f"{row['example_id']}__crop.jpg"
    image.save(out / board_name, quality=84)
    crop.thumbnail((500, 300), Image.Resampling.LANCZOS)
    crop.save(out / crop_name, quality=88)
    return board_name, crop_name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--full-scores", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-outcome", type=int, default=8)
    args = parser.parse_args()
    roots = parse_root_bindings(args.root)
    manifest = {row["example_id"]: row for row in read(args.manifest)}
    full = {row["example_id"]: float(row["legacy_siglip_keep_score"]) for row in read(args.full_scores) if row["status"] == "ok"}
    detector = {row["example_id"]: row for row in read(args.detector)}
    component = {identifier: float(row["component_evidence"]) for identifier, row in detector.items()}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read(args.groups):
        groups[row["group_id"]].append(row)

    classified: dict[str, list[tuple[str, list[dict[str, Any]], str]]] = defaultdict(list)
    for group_id, rows in groups.items():
        sig = set(top(rows, full, 5))
        comp = set(top(rows, component, 5))
        accepted = {row["example_id"] for row in rows if row["is_accepted_reference"]}
        sig_hit, comp_hit = bool(sig & accepted), bool(comp & accepted)
        outcome = "both_retain" if sig_hit and comp_hit else "component_recovers" if comp_hit else "siglip_recovers" if sig_hit else "both_miss"
        classified[rows[0]["benchmark_bucket"]].append((group_id, rows, outcome))

    args.out.mkdir(parents=True, exist_ok=True)
    css = """<style>body{font-family:system-ui;background:#eee;margin:16px}.group{background:#fff;margin:18px 0;padding:12px}.cards{display:flex;flex-wrap:wrap;gap:10px}.card{width:270px;background:#fafafa;border:2px solid #bbb;padding:5px}.accepted{border-color:#15803d}.card img{width:270px;height:180px;object-fit:contain;background:white}.crop{height:120px!important}.meta{font:11px ui-monospace,monospace;white-space:pre-wrap}</style>"""
    index = [f"<!doctype html><meta charset='utf-8'><title>Representative ranking review</title>{css}<h1>Representative ranking review</h1><ul>"]
    for bucket, items in sorted(classified.items()):
        pages = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(bucket)}</title>{css}<h1>{html.escape(bucket)}</h1><p>Green = accepted legacy reference. Initial-batch cap is 5. First image is board proposal; second is its crop.</p>"]
        for outcome in ("component_recovers", "siglip_recovers", "both_miss", "both_retain"):
            selected = [item for item in sorted(items, key=lambda item: item[1][0]["design_id"]) if item[2] == outcome][:args.per_outcome]
            if not selected:
                continue
            pages.append(f"<h2>{outcome} ({len(selected)} shown)</h2>")
            for group_id, rows, _ in selected:
                displayed = set(top(rows, full, 5)) | set(top(rows, component, 5)) | {row["example_id"] for row in rows if row["is_accepted_reference"]}
                ranked = sorted((row for row in rows if row["example_id"] in displayed), key=lambda row: (-component.get(row["example_id"], 0), row["example_id"]))
                pages.append(f"<section class='group'><h3>{html.escape(rows[0]['design_id'])}</h3><div class='cards'>")
                for row in ranked:
                    identifier = row["example_id"]
                    board, crop = image_card(
                        manifest[identifier], detector[identifier], args.out, roots
                    )
                    meta = f"{'ACCEPTED' if row['is_accepted_reference'] else 'candidate'}\ncomponent={component.get(identifier, 0):.3f}\nSigLIP={full.get(identifier, 0):.3f}\nstatus={detector[identifier]['status']} count={detector[identifier]['component_count']}"
                    classes = "card accepted" if row["is_accepted_reference"] else "card"
                    pages.append(f"<article class='{classes}'><img src='{board}' loading='lazy'><img class='crop' src='{crop}' loading='lazy'><div class='meta'>{html.escape(meta)}</div></article>")
                pages.append("</div></section>")
        filename = f"{bucket}.html"
        (args.out / filename).write_text("\n".join(pages) + "\n")
        index.append(f"<li><a href='{filename}'>{html.escape(bucket)}</a></li>")
    index.append("</ul>")
    (args.out / "index.html").write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
