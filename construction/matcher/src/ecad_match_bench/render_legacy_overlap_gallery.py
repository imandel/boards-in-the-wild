"""Render focused visual evidence for the frozen legacy-overlap comparison."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.real_registration_experiment import _preflight_photo
from ecad_match_bench.render_set_level_cascade_gallery import _thumb
from ecad_match_bench.render_xfeat_dense_gallery import _overlay


def _order(label: str, row: dict[str, Any]) -> str:
    return hashlib.sha256(
        f"legacy-overlap-gallery/v1:{label}:{row['pair_id']}".encode()
    ).hexdigest()


def build(
    *,
    pairs_path: Path,
    selections_path: Path,
    rankings_path: Path,
    side_comparison_path: Path,
    output_dir: Path,
    maximum_cases: int = 120,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    selections = {
        row["board_side_group_id"]: row for row in pq.read_table(selections_path).to_pylist()
    }
    rankings = pq.read_table(rankings_path).to_pylist()
    ranking_by_pair = {row["pair_id"]: row for row in rankings}
    legacy_by_group: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs.values():
        if pair["legacy_accepted_target"]:
            legacy_by_group[pair["board_side_group_id"]].append(pair)
    sides = pq.read_table(side_comparison_path).to_pylist()
    categories = {
        "accepted_no_legacy_target": [
            row
            for row in sides
            if row["selection_status"] == "accepted" and not row["has_legacy_target"]
        ],
        "accepted_alternate": [
            row
            for row in sides
            if row["selection_status"] == "accepted"
            and row["has_legacy_target"]
            and not row["selected_exact_legacy_target"]
        ],
        "legacy_target_abstained": [
            row
            for row in sides
            if row["selected_exact_legacy_target"] and row["selection_status"] != "accepted"
        ],
        "accepted_exact_control": [
            row
            for row in sides
            if row["selection_status"] == "accepted" and row["selected_exact_legacy_target"]
        ],
    }
    requested = []
    seen = set()
    for label, count in (
        ("accepted_no_legacy_target", 34),
        ("accepted_alternate", 50),
        ("legacy_target_abstained", 25),
        ("accepted_exact_control", 15),
    ):
        for row in sorted(categories[label], key=lambda item: _order(label, item))[:count]:
            if row["board_side_group_id"] in seen:
                continue
            seen.add(row["board_side_group_id"])
            requested.append((label, row))
    requested = requested[:maximum_cases]
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "media"
    media.mkdir(parents=True)
    records = []
    cards = []
    for index, (case_type, side_row) in enumerate(requested):
        selected = selections[side_row["board_side_group_id"]]
        selected_pair = pairs[selected["pair_id"]]
        legacy_candidates = legacy_by_group.get(side_row["board_side_group_id"], [])
        legacy_pair = (
            sorted(
                legacy_candidates, key=lambda row: (-float(row["legacy_score"]), row["pair_id"])
            )[0]
            if legacy_candidates
            else None
        )
        _preflight_photo(selected_pair)
        if legacy_pair is not None:
            _preflight_photo(legacy_pair)
        render = cv2.imread(selected_pair["render_path"], cv2.IMREAD_COLOR)
        selected_photo = cv2.imread(selected_pair["photo_path"], cv2.IMREAD_COLOR)
        if render is None or selected_photo is None:
            raise ValueError("legacy-overlap gallery decode failure")
        images = {
            "render": render,
            "selected": selected_photo,
            "selected_overlay": _overlay(selected_photo, render, selected["q75_homography_json"]),
        }
        if legacy_pair is not None:
            legacy_photo = cv2.imread(legacy_pair["photo_path"], cv2.IMREAD_COLOR)
            legacy_rank = ranking_by_pair.get(legacy_pair["pair_id"])
            if legacy_photo is None:
                raise ValueError("legacy target decode failure")
            images["legacy"] = legacy_photo
            images["legacy_overlay"] = _overlay(
                legacy_photo,
                render,
                legacy_rank["q75_homography_json"] if legacy_rank is not None else "",
            )
        names = {}
        for role, image in images.items():
            name = f"{index:03d}_{role}.jpg"
            _thumb(image, media / name)
            names[role] = name
        figures = [
            ("render", f"CAD — {selected_pair['render_variant']}"),
            ("selected", f"selected — {Path(selected_pair['photo_path']).name}"),
            ("selected_overlay", "selected + RoMa q75"),
        ]
        if legacy_pair is not None:
            figures.extend(
                [
                    ("legacy", f"highest-score legacy — {Path(legacy_pair['photo_path']).name}"),
                    ("legacy_overlay", "legacy target + current RoMa q75"),
                ]
            )
        figure_html = "".join(
            f'<figure><img loading="lazy" src="media/{names[role]}"><figcaption>{html.escape(caption)}</figcaption></figure>'
            for role, caption in figures
        )
        cards.append(
            f"<article><h2>{html.escape(side_row['board_side_group_id'])} · {html.escape(case_type)} · {html.escape(selected['selection_status'])}</h2>"
            f'<div class="images">{figure_html}</div>'
            f"<p>format={html.escape(selected_pair['canonical_format'])} · exact legacy={selected['legacy_accepted_target']} · "
            f"consensus={selected['consensus_within_2pct']} · geometry={selected['geometry_gate']} · "
            f"legacy best rank={side_row['best_legacy_target_rank']} · shortlist={selected['shortlist_size']}</p></article>"
        )
        records.append(
            {
                **side_row,
                "case_type": case_type,
                "selected_image": names["selected"],
                "selected_overlay": names["selected_overlay"],
                "legacy_image": names.get("legacy", ""),
                "legacy_overlay": names.get("legacy_overlay", ""),
            }
        )
    css = "body{font:14px system-ui;background:#111;color:#eee;margin:18px}h1{position:sticky;top:0;background:#111;padding:12px;z-index:2}article{border:1px solid #555;padding:12px;margin:18px 0}.images{display:flex;gap:8px;align-items:flex-start;overflow-x:auto}figure{margin:0;min-width:250px;flex:1}img{width:100%;height:380px;object-fit:contain;background:#222}figcaption{text-align:center;padding:5px}p{color:#ccc}"
    index_path = stage / "index.html"
    index_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Frozen legacy overlap</title>"
        f"<style>{css}</style><h1>Frozen 760-board legacy-overlap comparison</h1>"
        "<p>Read-only diagnostic sample. Legacy targets are weak evidence. Accepted alternatives may be improvements or errors; abstentions are intentional. No labels are requested or recorded.</p>"
        + "".join(cards),
        encoding="utf-8",
    )
    records_path = stage / "records.parquet"
    checksums_path = stage / "media_checksums.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "relative_path": str(path.relative_to(stage)),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
                for path in sorted(media.iterdir())
            ]
        ),
        checksums_path,
        compression="zstd",
    )
    summary = {
        "schema_version": "legacy-overlap-gallery/v1",
        "cases": len(records),
        "case_type_counts": dict(
            sorted(
                {
                    label: sum(row["case_type"] == label for row in records) for label in categories
                }.items()
            )
        ),
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "legacy-overlap-gallery-success/v1",
        "records_sha256": sha256_file(records_path),
        "media_checksums_sha256": sha256_file(checksums_path),
        "index_sha256": sha256_file(index_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--side-comparison", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--maximum-cases", type=int, default=120)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                pairs_path=args.pairs,
                selections_path=args.selections,
                rankings_path=args.rankings,
                side_comparison_path=args.side_comparison,
                output_dir=args.output_dir,
                maximum_cases=args.maximum_cases,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
