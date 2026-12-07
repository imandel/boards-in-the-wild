"""Generate per-bucket local contact-sheet galleries for ranking comparison."""
from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def read(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--full-scores", type=Path, required=True)
    parser.add_argument("--crop-scores", type=Path, required=True)
    parser.add_argument("--component-predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = {row["example_id"]: row for row in read(args.manifest)}
    full = {row["example_id"]: float(row["legacy_siglip_keep_score"]) for row in read(args.full_scores) if row["status"] == "ok"}
    crop = {row["example_id"]: row for row in read(args.crop_scores)}
    component = {row["id"]: sum(prediction["score"] for prediction in row["predictions"]) for row in json.loads(args.component_predictions.read_text())}
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read(args.groups):
        by_group[row["group_id"]].append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    style = """<style>body{font-family:system-ui;background:#e9e9e9;margin:18px}.group{background:white;margin:20px 0;padding:12px}.cards{display:flex;flex-wrap:wrap;gap:10px}.card{width:260px;border:2px solid #bbb;background:#fafafa;padding:5px}.accepted{border-color:#228b22}.card img{width:260px;height:180px;object-fit:contain;background:white}.meta{font:11px ui-monospace,monospace;white-space:pre-wrap}.note{color:#444}</style>"""
    index = [f"<!doctype html><meta charset='utf-8'><title>Photo-ranking contact sheets</title>{style}<h1>Photo-ranking contact sheets</h1><ul>"]
    groups_by_bucket: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for group_id, rows in by_group.items():
        groups_by_bucket[rows[0]["benchmark_bucket"]].append((group_id, rows))
    for bucket, group_items in sorted(groups_by_bucket.items()):
        page = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(bucket)}</title>{style}", f"<h1>{html.escape(bucket)}</h1>", "<p>Cards are sorted by component-evidence score. Green border is the accepted legacy reference. Top image: board proposal; bottom: component-proposal overlay on the board crop.</p>"]
        for group_id, rows in sorted(group_items, key=lambda item: item[1][0]["design_id"]):
            ranked = sorted(rows, key=lambda row: (-component.get(row["example_id"], 0), row["example_id"]))
            full_ranked = sorted(rows, key=lambda row: (-full.get(row["example_id"], 0), row["example_id"]))
            full_rank = {row["example_id"]: index + 1 for index, row in enumerate(full_ranked)}
            comp_rank = {row["example_id"]: index + 1 for index, row in enumerate(ranked)}
            page.append(f"<section class='group'><h2>{html.escape(rows[0]['design_id'])}</h2><div class='cards'>")
            for row in ranked:
                identifier = row["example_id"]
                meta = manifest[identifier]
                classes = "card accepted" if row["is_accepted_reference"] else "card"
                crop_score = crop[identifier]
                details = (
                    f"{'ACCEPTED REFERENCE' if row['is_accepted_reference'] else 'candidate'}\n"
                    f"component rank={comp_rank[identifier]} full-SigLIP rank={full_rank[identifier]}\n"
                    f"component evidence={component.get(identifier, 0):.3f}\n"
                    f"full SigLIP={full.get(identifier, 0):.3f}\n"
                    f"crop populated={crop_score['fully_populated_score']:.3f} partial={crop_score['partial_score']:.3f}\n"
                    f"crop bare={crop_score['bare_score']:.3f} render={crop_score['render_score']:.3f}\n"
                    f"human={meta.get('human_decision') or '-'} {meta.get('human_reject_type') or ''}"
                )
                page.append(
                    f"<article class='{classes}'><img src='../grounding_dino_board/{identifier}.jpg' loading='lazy'>"
                    f"<img src='../grounding_dino_components/{identifier}.jpg' loading='lazy'>"
                    f"<div class='meta'>{html.escape(details)}</div></article>"
                )
            page.append("</div></section>")
        filename = f"{bucket}.html"
        (args.out / filename).write_text("\n".join(page) + "\n")
        index.append(f"<li><a href='{filename}'>{html.escape(bucket)} ({len(group_items)} groups)</a></li>")
    index.append("</ul>")
    (args.out / "index.html").write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
