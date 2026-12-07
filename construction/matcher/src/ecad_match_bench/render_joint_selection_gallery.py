"""Render focused old-versus-joint-selection evidence."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.real_registration_experiment import _preflight_photo
from ecad_match_bench.render_set_level_cascade_gallery import _thumb
from ecad_match_bench.render_xfeat_dense_gallery import _overlay

USER_GROUPS = {
    "nboard_bc59290666c62fc11a71:B",
    "nboard_761d69a1ff88f12d88ee:B",
    "nboard_a7b7d11944de4775f4e4:B",
    "nboard_c44f20005c3872e3a685:B",
    "nboard_4faba6a0f44c016fe22c:B",
    "nboard_e5259f72337c3371e0ea:F",
    "nboard_fc584d0d199a3da0b412:B",
    "nboard_bf476e6a482d2bbef4b9:B",
    "nboard_568ab3fd9d1467701abe:F",
    "nboard_761d69a1ff88f12d88ee:F",
    "nboard_8434fd72999b95ab39bc:F",
    "nboard_bbc2cd519988ed41909c:B",
    "nboard_c46835d826829ad83c27:B",
    "nboard_f70a6184f43fd6c1dbaf:B",
    "nboard_7f4688b2666265e50003:F",
    "nboard_5ac94375079534f66bf2:F",
    "nboard_362ef3cf09b0682c614a:B",
    "nboard_51669f2c68f7bc6be9d8:B",
    "nboard_7b9f0fa6190f832ee0f4:B",
    "nboard_ef4f343542e2b7c66a5e:B",
    "nboard_e8936db0bf3f67ced2f8:F",
    "nboard_83af522aad920307aabb:B",
    "nboard_3c90f9b805bad0ebef8a:B",
    "nboard_ed33914513b9bfe11cab:B",
    "nboard_c0f0719d8f122c1aa8e1:B",
    "nboard_727e732a351623daa656:F",
    "nboard_db2722149ab780386d49:F",
    "nboard_9de9f6276746c7c9c4cd:F",
    "nboard_1983b835698752e59a94:B",
}


def _order(value: str) -> str:
    return hashlib.sha256(f"joint-selection-gallery/v1:{value}".encode()).hexdigest()


def _selection_reason(row: dict[str, Any]) -> str:
    return row.get("decision_reason") or row.get("joint_selection_reason") or "unspecified"


def _selection_status(row: dict[str, Any]) -> str:
    return row.get("decision_status") or row["selection_status"]


def build(
    *,
    pairs_path: Path,
    original_selections_path: Path,
    joint_selections_path: Path,
    output_dir: Path,
    maximum_cases: int = 80,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    original = {
        row["board_side_group_id"]: row
        for row in pq.read_table(original_selections_path).to_pylist()
    }
    joint = {
        row["board_side_group_id"]: row for row in pq.read_table(joint_selections_path).to_pylist()
    }
    requested = [group for group in sorted(USER_GROUPS) if group in joint]
    for reason, count in (
        ("cross_side_conflict_abstention", 20),
        ("directness_reranked_within_identity_margin", 25),
        ("identity_leader_retained", 15),
    ):
        rows = [row for row in joint.values() if _selection_reason(row) == reason]
        for row in sorted(rows, key=lambda item: _order(item["board_side_group_id"]))[:count]:
            if row["board_side_group_id"] not in requested:
                requested.append(row["board_side_group_id"])
    requested = requested[:maximum_cases]
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "media"
    media.mkdir(parents=True)
    records = []
    cards = []
    for index, group in enumerate(requested):
        old = original[group]
        new = joint[group]
        old_pair = pairs[old["pair_id"]]
        registration_pair = pairs[new.get("registration_pair_id", new["pair_id"])]
        _preflight_photo(old_pair)
        _preflight_photo(registration_pair)
        old_render = cv2.imread(old_pair["render_path"], cv2.IMREAD_COLOR)
        display_render_path = new.get("display_render_path") or registration_pair["render_path"]
        display_render_variant = (
            new.get("display_render_variant") or registration_pair["render_variant"]
        )
        new_render = cv2.imread(display_render_path, cv2.IMREAD_COLOR)
        old_photo = cv2.imread(old_pair["photo_path"], cv2.IMREAD_COLOR)
        new_photo = cv2.imread(registration_pair["photo_path"], cv2.IMREAD_COLOR)
        if any(image is None for image in (old_render, new_render, old_photo, new_photo)):
            raise ValueError(f"joint gallery decode failure: {group}")
        images = {
            "old_render": old_render,
            "old_photo": old_photo,
            "old_overlay": _overlay(old_photo, old_render, old["q75_homography_json"]),
            "new_render": new_render,
            "new_photo": new_photo,
            "new_overlay": _overlay(new_photo, new_render, new["q75_homography_json"]),
        }
        names = {}
        for role, image in images.items():
            name = f"{index:03d}_{role}.jpg"
            _thumb(image, media / name)
            names[role] = name
        figures = [
            ("old_render", f"old render — {old_pair['render_variant']}"),
            ("old_photo", f"old selected — {Path(old_pair['photo_path']).name}"),
            ("old_overlay", "old selected overlay"),
            (
                "new_render",
                f"decision display — {display_render_variant}; registration={registration_pair['render_variant']}",
            ),
            (
                "new_photo",
                f"decision selected — {Path(registration_pair['photo_path']).name}",
            ),
            ("new_overlay", "joint selected overlay"),
        ]
        figure_html = "".join(
            f'<figure><img loading="lazy" src="media/{names[role]}"><figcaption>{html.escape(caption)}</figcaption></figure>'
            for role, caption in figures
        )
        cards.append(
            f"<article><h2>{html.escape(group)} · {html.escape(_selection_reason(new))} · {html.escape(old['selection_status'])} → {html.escape(_selection_status(new))}</h2>"
            f'<div class="images">{figure_html}</div>'
            f"<p>old distortion={old['projective_distortion']} · new distortion={new['projective_distortion']} · "
            f"new consensus={new['consensus_within_2pct']} · new geometry={new['geometry_gate']}</p></article>"
        )
        records.append(
            {
                "board_side_group_id": group,
                "user_feedback_case": group in USER_GROUPS,
                "old_pair_id": old["pair_id"],
                "new_pair_id": registration_pair["pair_id"],
                "old_status": old["selection_status"],
                "new_status": _selection_status(new),
                "joint_selection_reason": _selection_reason(new),
                "selection_changed": old["pair_id"] != registration_pair["pair_id"],
                "old_render_variant": old_pair["render_variant"],
                "registration_render_variant": registration_pair["render_variant"],
                "new_render_variant": display_render_variant,
            }
        )
    css = "body{font:14px system-ui;background:#111;color:#eee;margin:18px}h1{position:sticky;top:0;background:#111;padding:12px;z-index:2}article{border:1px solid #555;padding:12px;margin:18px 0}.images{display:flex;gap:8px;align-items:flex-start;overflow-x:auto}figure{margin:0;min-width:245px;flex:1}img{width:100%;height:365px;object-fit:contain;background:#222}figcaption{text-align:center;padding:5px}p{color:#ccc}"
    index_path = stage / "index.html"
    index_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Joint F/B selection</title>"
        f"<style>{css}</style><h1>Joint F/B masks, directness, and clean Eagle B render</h1>"
        "<p>Read-only experimental comparison. Overlapping opposite-side projected masks suppress the lower identity hypothesis; directness is used only within an identity-equivalent set. Clean Eagle B is an alternate render bank. No labels are requested.</p>"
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
        "schema_version": "joint-selection-gallery/v1",
        "cases": len(records),
        "user_feedback_cases": sum(row["user_feedback_case"] for row in records),
        "reason_counts": dict(
            sorted(Counter(row["joint_selection_reason"] for row in records).items())
        ),
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "joint-selection-gallery-success/v1",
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
    parser.add_argument("--original-selections", type=Path, required=True)
    parser.add_argument("--joint-selections", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--maximum-cases", type=int, default=80)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                pairs_path=args.pairs,
                original_selections_path=args.original_selections,
                joint_selections_path=args.joint_selections,
                output_dir=args.output_dir,
                maximum_cases=args.maximum_cases,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
