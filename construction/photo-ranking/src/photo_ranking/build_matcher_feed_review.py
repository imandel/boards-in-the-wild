"""Build a CAD-side matcher-feed review from Gemini routes and SAM ranking."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFile, ImageOps

from photo_ranking.gemini_batch_smoke import parse_roots, sha256, validate_source

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
VERSION = "ecad-matcher-feed-review-build/v2"
QUOTAS = {"accepted_rank_1_8": 60, "accepted_rank_9_16": 30, "accepted_rank_17_24": 15, "accepted_later_or_missing": 15}
ROUTE_ORDER = {"PRIMARY": 0, "FALLBACK": 1, "DEFERRED": 2}
ROUTE_COLOR = {"PRIMARY": "#16a34a", "FALLBACK": "#d97706", "DEFERRED": "#64748b"}


def stable(value: str) -> str:
    return hashlib.sha256(f"matcher-feed-review/v1\0{value}".encode()).hexdigest()


def rank_bucket(rank: int | None) -> str:
    if rank is not None and rank <= 8:
        return "accepted_rank_1_8"
    if rank is not None and rank <= 16:
        return "accepted_rank_9_16"
    if rank is not None and rank <= 24:
        return "accepted_rank_17_24"
    return "accepted_later_or_missing"


def provider(design_ids: list[str]) -> str:
    value = sorted(design_ids)[0]
    return value.split(":", 1)[-1].split("/", 1)[0]


def choose(rows: list[dict[str, Any]], quota: int) -> list[dict[str, Any]]:
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pools[row["provider"]].append(row)
    for values in pools.values():
        values.sort(key=lambda row: stable(row["group_id"]))
    chosen = []
    while len(chosen) < quota and any(pools.values()):
        for name in sorted(pools, key=stable):
            if pools[name]:
                chosen.append(pools[name].pop(0))
                if len(chosen) == quota:
                    break
    if len(chosen) != quota:
        raise RuntimeError(f"insufficient rows for quota {quota}: {len(chosen)}")
    return chosen


def fit_image(path: Path, size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "#111827")
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def sheet(render: Path, candidates: list[dict[str, Any]], ranks: range, output: Path, roots: dict[str, Path], title: str) -> None:
    tile_w, tile_h, image_h = 280, 220, 178
    entries: list[tuple[str, Path | None, str]] = [("CAD", render, "#2563eb")]
    by_rank = {row["candidate_rank"]: row for row in candidates}
    for rank in ranks:
        row = by_rank.get(rank)
        if row is None:
            entries.append((f"#{rank} unavailable", None, "#374151"))
        else:
            route = row["predicted_route"]
            entries.append((f"#{rank} {route[0]}  SAM {row['max_score']:.3f}", Path(row["source_photo_path"]), ROUTE_COLOR[route]))
    columns = 3 if len(entries) <= 9 else 5
    rows = (len(entries) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_w, 38 + rows * tile_h), "#030712")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), title, fill="white")
    for index, (label, path, color) in enumerate(entries):
        x = (index % columns) * tile_w
        y = 38 + (index // columns) * tile_h
        if path is not None:
            image = fit_image(path, (tile_w - 8, image_h - 6))
            canvas.paste(image, (x + 4, y + 4))
        draw.rectangle((x + 2, y + 2, x + tile_w - 3, y + tile_h - 3), outline=color, width=4)
        draw.rectangle((x + 3, y + image_h, x + tile_w - 4, y + tile_h - 4), fill="#111827")
        draw.text((x + 10, y + image_h + 10), label, fill="white")
    canvas.save(output, quality=88, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-groups", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--sam", type=Path, required=True)
    parser.add_argument("--gemini", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    group_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pq.read_table(args.candidate_groups).to_pylist():
        group_rows[row["group_id"]].append(row)
    renders = {}
    for row in pq.read_table(args.renders).to_pylist():
        if row["success"] and row["render_variant"] == "base":
            renders.setdefault((row["normalized_board_id"], row["side"]), row)
    gemini = {row["file_location_id"]: row for row in pq.read_table(args.gemini).to_pylist()}
    by_design: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sam_rows = pq.read_table(args.sam).to_pylist()
    for row in sam_rows:
        for design_id in row["legacy_design_ids"]:
            by_design[design_id].append(row)
    groups = []
    for group_id, legacy_rows in sorted(group_rows.items()):
        design_ids = sorted({row["design_id"] for row in legacy_rows})
        pool = {row["file_location_id"]: row for design_id in design_ids for row in by_design[design_id]}
        ranked = sorted(pool.values(), key=lambda row: (ROUTE_ORDER[gemini[row["file_location_id"]]["predicted_route"]], -row["max_score"], row["file_location_id"]))
        positions = {row["legacy_file_id"]: index + 1 for index, row in enumerate(ranked)}
        accepted_ranks = [positions[row["photo_file_id"]] for row in legacy_rows if row["is_accepted_reference"] and row["photo_file_id"] in positions]
        first_accepted = min(accepted_ranks) if accepted_ranks else None
        render_row = renders.get((legacy_rows[0]["normalized_board_id"], legacy_rows[0]["side"]))
        if render_row is None:
            raise RuntimeError(f"missing accepted render row for {group_id}")
        candidates = []
        for index, row in enumerate(ranked[:24], 1):
            value = dict(row)
            value.update({"candidate_rank": index, "predicted_route": gemini[row["file_location_id"]]["predicted_route"], "predicted_label": gemini[row["file_location_id"]]["predicted_label"], "gemini_response_json": gemini[row["file_location_id"]]["response_json"]})
            candidates.append(value)
        groups.append({"group_id": group_id, "normalized_board_id": legacy_rows[0]["normalized_board_id"], "side": legacy_rows[0]["side"], "design_ids": design_ids, "provider": provider(design_ids), "render_path": render_row["render_path"], "render_size_bytes": render_row["render_size_bytes"], "render_sha256": render_row["render_sha256"], "first_legacy_accepted_rank": first_accepted, "selection_bucket": rank_bucket(first_accepted), "candidate_count": len(ranked), "candidates": candidates})
    selected = []
    for bucket, quota in QUOTAS.items():
        selected.extend(choose([row for row in groups if row["selection_bucket"] == bucket], quota))
    selected.sort(key=lambda row: stable(row["group_id"]))
    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    media = temporary / "media"
    media.mkdir(parents=True)
    roots = parse_roots(args.root)
    manifested = []
    for group in selected:
        for candidate in group["candidates"]:
            candidate["purpose"] = "matcher_feed_human_review"
            candidate["output_namespace"] = str(args.out)
            manifested.append({**candidate, "group_id": group["group_id"]})
    manifest_path = temporary / "input_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(manifested), manifest_path, compression="zstd")
    render_manifest_path = temporary / "render_manifest.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    key: group[key]
                    for key in (
                        "group_id",
                        "normalized_board_id",
                        "side",
                        "render_path",
                        "render_size_bytes",
                        "render_sha256",
                    )
                }
                for group in selected
            ]
        ),
        render_manifest_path,
        compression="zstd",
    )
    for row in manifested:
        validate_source(row, roots)
    for group in selected:
        render = Path(group["render_path"])
        metadata = render.stat()
        if metadata.st_size != group["render_size_bytes"] or sha256(render) != group["render_sha256"]:
            raise RuntimeError(f"render fingerprint drift: {render}")
    items, review_rows = [], []
    for group in selected:
        subject = "matcher_feed_" + stable(group["group_id"])[:24]
        first = media / f"{subject}__batch1.jpg"
        later = media / f"{subject}__batch2plus.jpg"
        name = f"{group['normalized_board_id']} side {group['side']}"
        sheet(Path(group["render_path"]), group["candidates"], range(1, 9), first, roots, name + " — ranks 1–8")
        sheet(Path(group["render_path"]), group["candidates"], range(9, 25), later, roots, name + " — ranks 9–24")
        final_first, final_later = args.out / "media" / first.name, args.out / "media" / later.name
        items.append({"id": subject, "media": {"batch_1_ranks_1_8": str(final_first), "later_ranks_9_24": str(final_later)}, "metadata": {"QUESTION": "Where is the first real populated, usable photo of this CAD board?", "guidance": "Choose earliest batch. Same physical design, populated, and enough visible detail to attempt registration. P/F/D borders are Gemini routes; SAM score is ranking evidence.", "normalized_board": group["normalized_board_id"], "side": group["side"], "designs": ", ".join(group["design_ids"]), "candidate_count": group["candidate_count"]}})
        review_rows.append({"subject_id": subject, **{key: group[key] for key in ["group_id", "normalized_board_id", "side", "design_ids", "provider", "first_legacy_accepted_rank", "selection_bucket", "candidate_count"]}, "batch1_media_path": str(final_first), "later_media_path": str(final_later)})
    quick = {"schema_version": "review-quick/v1", "task_id": "matcher_feed_review_v2", "title": "Matcher feed: first valid populated registration candidate", "layout_mode": "side_by_side", "labels": [{"value": "valid_in_ranks_1_8", "title": "First valid candidate is in ranks 1–8", "hotkey": "e"}, {"value": "valid_in_ranks_9_16", "title": "First valid candidate is in ranks 9–16", "hotkey": "m"}, {"value": "valid_in_ranks_17_24", "title": "First valid candidate is in ranks 17–24", "hotkey": "l"}, {"value": "no_valid_populated_candidate", "title": "No valid populated candidate through rank 24", "hotkey": "n"}, {"value": "wrong_cad_or_design_crosswalk", "title": "CAD/design crosswalk appears wrong", "hotkey": "w"}, {"value": "unclear", "title": "Unclear", "hotkey": "x"}], "items": items}
    quick_path = temporary / "review_manifest.json"
    quick_path.write_text(json.dumps(quick, indent=2, sort_keys=True) + "\n")
    rows_path = temporary / "review_rows.parquet"
    pq.write_table(pa.Table.from_pylist(review_rows), rows_path, compression="zstd")
    summary = {"implementation_version": VERSION, "status": "experimental_review_ready", "subjects": len(selected), "selection_counts": dict(sorted(Counter(row["selection_bucket"] for row in selected).items())), "provider_counts": dict(sorted(Counter(row["provider"] for row in selected).items())), "displayed_candidate_rows": len(manifested), "source_roots_enumerated": False, "source_images_modified": False}
    summary_path = temporary / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {"schema_version": "ecad-matcher-feed-review-artifacts/v1", "inputs": {"candidate_groups_sha256": sha256(args.candidate_groups), "renders_sha256": sha256(args.renders), "sam_sha256": sha256(args.sam), "gemini_sha256": sha256(args.gemini)}, "outputs": {"input_manifest.parquet": {"sha256": sha256(manifest_path), "rows": len(manifested)}, "render_manifest.parquet": {"sha256": sha256(render_manifest_path), "rows": len(selected)}, "review_rows.parquet": {"sha256": sha256(rows_path), "rows": len(review_rows)}, "review_manifest.json": {"sha256": sha256(quick_path)}, "summary.json": {"sha256": sha256(summary_path)}}}
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (temporary / "success.json").write_text(json.dumps({"status": "experimental_review_ready", "artifact_manifest_sha256": sha256(artifact_path)}, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
