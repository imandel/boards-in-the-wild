"""Render representative SAM 3.1 versus Grounding-DINO ranking outcomes."""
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


def ranked(rows: list[dict[str, Any]], scores: dict[str, float]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (-scores.get(row["example_id"], -1e30), row["example_id"]))


def accepted_rank(rows: list[dict[str, Any]], scores: dict[str, float]) -> int:
    return min(index for index, row in enumerate(ranked(rows, scores), start=1) if row["is_accepted_reference"])


def render(
    row: dict[str, Any], observation: dict[str, Any], out: Path, roots: dict[str, Path]
) -> str:
    name = f"{row['example_id']}__sam3.jpg"
    destination = out / name
    if destination.exists():
        return name
    source_path = validate(row, roots)
    with Image.open(source_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((700, 500), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    boxes = observation.get("sam3_electronics_board_top_boxes_xyxy_normalized", [])
    colors = ("#7c3aed", "#db2777", "#0891b2")
    for box, color in zip(boxes[:3], colors, strict=False):
        x1, y1, x2, y2 = box
        draw.rectangle((int(x1 * image.width), int(y1 * image.height), int(x2 * image.width), int(y2 * image.height)), outline=color, width=4)
    image.save(destination, quality=84)
    return name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sam3", type=Path, required=True)
    parser.add_argument("--grounding-dino", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--groups-per-outcome", type=int, default=8)
    args = parser.parse_args()
    roots = parse_root_bindings(args.root)
    if args.out.exists():
        raise RuntimeError("output exists; use a new directory")
    args.out.mkdir(parents=True)
    manifest = {row["example_id"]: row for row in read(args.manifest)}
    sam3 = {row["example_id"]: row for row in read(args.sam3)}
    sam_scores = {key: float(row["sam3_electronics_board_max_score"]) for key, row in sam3.items()}
    gdino_rows = {row["example_id"]: row for row in read(args.grounding_dino)}
    gdino_scores = {key: float(row["component_evidence"]) for key, row in gdino_rows.items()}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read(args.groups):
        groups[row["group_id"]].append(row)
    outcomes: dict[str, list[tuple[int, int, str, list[dict[str, Any]]]]] = defaultdict(list)
    for group_id, rows in groups.items():
        sam_rank = accepted_rank(rows, sam_scores)
        gdino_rank = accepted_rank(rows, gdino_scores)
        sam_hit, gdino_hit = sam_rank <= args.k, gdino_rank <= args.k
        outcome = "both_retain" if sam_hit and gdino_hit else "sam3_recovers" if sam_hit else "grounding_dino_recovers" if gdino_hit else "both_miss"
        outcomes[outcome].append((sam_rank, gdino_rank, group_id, rows))
    css = """<style>body{font-family:system-ui;background:#eee;margin:16px}.group{background:white;padding:10px;margin:16px 0}.cards{display:flex;flex-wrap:wrap;gap:8px}.card{width:230px;border:2px solid #aaa;background:#fafafa;padding:4px}.accepted{border-color:#15803d;border-width:4px}.card img{width:230px;height:170px;object-fit:contain;background:white}.meta{font:11px ui-monospace,monospace;white-space:pre-wrap}</style>"""
    index = [f"<!doctype html><meta charset='utf-8'><title>SAM 3.1 ranking review</title>{css}<h1>SAM 3.1 ranking review at K={args.k}</h1><p>Purple/pink/cyan boxes are the top three SAM 3.1 ‘electronics board’ proposals. Green card border is the accepted legacy reference.</p><ul>"]
    order = ("sam3_recovers", "grounding_dino_recovers", "both_miss", "both_retain")
    for outcome in order:
        items = outcomes.get(outcome, [])
        items.sort(key=lambda item: (abs(item[0] - item[1]), item[2]), reverse=True)
        selected = items[: args.groups_per_outcome]
        page = [f"<!doctype html><meta charset='utf-8'><title>{outcome}</title>{css}<h1>{outcome}</h1><p>{len(items)} total groups; {len(selected)} shown. Candidate cards are in SAM order. The accepted reference is included even if outside K.</p>"]
        for sam_rank, gdino_rank, group_id, rows in selected:
            sam_order = ranked(rows, sam_scores)
            display_ids = {row["example_id"] for row in sam_order[: args.k]}
            display_ids.update(row["example_id"] for row in rows if row["is_accepted_reference"])
            displayed = [row for row in sam_order if row["example_id"] in display_ids]
            page.append(
                f"<section class='group'><h2>{html.escape(rows[0]['design_id'])}</h2><p>SAM accepted rank={sam_rank}; Grounding-DINO accepted rank={gdino_rank}; pool={len(rows)}</p><div class='cards'>"
            )
            gdino_order = {row["example_id"]: index for index, row in enumerate(ranked(rows, gdino_scores), start=1)}
            for sam_index, candidate in enumerate(sam_order, start=1):
                if candidate not in displayed:
                    continue
                identifier = candidate["example_id"]
                image = render(manifest[identifier], sam3[identifier], args.out, roots)
                meta = (
                    f"{'ACCEPTED' if candidate['is_accepted_reference'] else 'candidate'}\n"
                    f"SAM rank={sam_index} score={sam_scores[identifier]:.3f}\n"
                    f"populated={sam3[identifier]['sam3_populated_circuit_board_max_score']:.3f} "
                    f"margin={sam3[identifier]['sam3_population_margin']:.3f}\n"
                    f"G-DINO rank={gdino_order[identifier]} component={gdino_scores[identifier]:.3f}"
                )
                classes = "card accepted" if candidate["is_accepted_reference"] else "card"
                page.append(f"<article class='{classes}'><img src='{image}' loading='lazy'><div class='meta'>{html.escape(meta)}</div></article>")
            page.append("</div></section>")
        filename = f"{outcome}.html"
        (args.out / filename).write_text("\n".join(page) + "\n")
        index.append(f"<li><a href='{filename}'>{outcome}</a>: {len(items)} groups</li>")
    index.append("</ul>")
    (args.out / "index.html").write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
