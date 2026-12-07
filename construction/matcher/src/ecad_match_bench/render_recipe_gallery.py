"""Render visual comparisons for the Edge.Cuts recipe benchmark."""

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
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.real_registration_experiment import _preflight_photo
from ecad_match_bench.render_xfeat_dense_gallery import _fit, _overlay

FEEDBACK_GROUPS = [
    "nboard_d809f2528afb0479a8dd:B",
    "nboard_01c450cc8062bd98ca54:F",
    "nboard_27f27a7a409442223e45:F",
    "nboard_0425215f976305e442dd:F",
    "nboard_455495a8d0be4c89571f:F",
]


def _thumb(image: np.ndarray, path: Path) -> None:
    image = _fit(image, maximum_width=700, maximum_height=600)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _roma_rows(paths: list[Path]) -> dict[str, dict[str, Any]]:
    output = {}
    for path in paths:
        for row in pq.read_table(path).to_pylist():
            output[row["pair_id"]] = row
    return output


def build(
    *,
    pairs_path: Path,
    calibration_records_path: Path,
    roma_paths: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    pairs = pq.read_table(pairs_path).to_pylist()
    pair_by_subject_variant = {
        (row["reference_subject_id"], row["recipe_variant"]): row for row in pairs
    }
    subjects_by_group: defaultdict[str, list[str]] = defaultdict(list)
    for row in pairs:
        subjects_by_group[row["board_side_group_id"]].append(row["reference_subject_id"])
    roma = _roma_rows(roma_paths)
    records = pq.read_table(calibration_records_path).to_pylist()
    status = {(row["reference_subject_id"], row["recipe_variant"]): row for row in records}
    all_subjects = sorted(
        {row["reference_subject_id"] for row in records},
        key=lambda value: hashlib.sha256(f"recipe-gallery/v1:{value}".encode()).hexdigest(),
    )
    feedback_subjects = []
    for group in FEEDBACK_GROUPS:
        values = sorted(set(subjects_by_group.get(group, [])))
        if values:
            feedback_subjects.append(values[0])
    rescued = [
        subject
        for subject in all_subjects
        if status.get((subject, "v3_base_edge_native"), {}).get("consensus_2pct")
        and not status.get((subject, "v3_base"), {}).get("consensus_2pct")
    ][:12]
    lost = [
        subject
        for subject in all_subjects
        if status.get((subject, "v3_base"), {}).get("consensus_2pct")
        and not status.get((subject, "v3_base_edge_native"), {}).get("consensus_2pct")
    ][:8]
    stable = [
        subject
        for subject in all_subjects
        if status.get((subject, "v3_base"), {}).get("consensus_2pct")
        and status.get((subject, "v3_base_edge_native"), {}).get("consensus_2pct")
    ][:10]
    subjects = []
    for subject in feedback_subjects + rescued + lost + stable:
        if subject not in subjects:
            subjects.append(subject)
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "media"
    media.mkdir(parents=True)
    output_records = []
    cards = []
    for index, subject in enumerate(subjects):
        baseline = pair_by_subject_variant[(subject, "v3_base")]
        _preflight_photo(baseline)
        photo = cv2.imread(baseline["photo_path"], cv2.IMREAD_COLOR)
        if photo is None:
            raise ValueError(f"photo decode failed: {subject}")
        figures = []
        for variant in (
            "v3_base",
            "v3_base_edge_native",
            "v3_mask_silk_edge_native",
            "v3_silk_edge_native",
            "v3_clip_bold",
        ):
            pair = pair_by_subject_variant.get((subject, variant))
            if pair is None or pair["pair_id"] not in roma:
                continue
            render = cv2.imread(pair["render_path"], cv2.IMREAD_COLOR)
            if render is None:
                raise ValueError(f"render decode failed: {pair['render_path']}")
            render_name = f"{index:03d}_{variant}_render.jpg"
            overlay_name = f"{index:03d}_{variant}_overlay.jpg"
            _thumb(render, media / render_name)
            _thumb(
                _overlay(photo, render, roma[pair["pair_id"]]["q75_homography_json"]),
                media / overlay_name,
            )
            recipe_status = status.get((subject, variant), {})
            caption = (
                f"{variant}; consensus={recipe_status.get('consensus_2pct', False)}; "
                f"LoMa gate={recipe_status.get('loma_gate', False)}; "
                f"RoMa gate={recipe_status.get('roma_gate', False)}"
            )
            figures.extend(
                [
                    (render_name, variant + " render"),
                    (overlay_name, caption),
                ]
            )
        figure_html = "".join(
            f'<figure><img loading="lazy" src="media/{name}"><figcaption>{html.escape(caption)}</figcaption></figure>'
            for name, caption in figures
        )
        group = baseline["board_side_group_id"]
        case_type = (
            "feedback"
            if subject in feedback_subjects
            else "edge_rescue"
            if subject in rescued
            else "edge_loss"
            if subject in lost
            else "stable"
        )
        cards.append(
            f"<article><h2>{html.escape(group)} · {case_type}</h2><div>{figure_html}</div></article>"
        )
        output_records.append(
            {
                "reference_subject_id": subject,
                "board_side_group_id": group,
                "case_type": case_type,
                "photo_path": baseline["photo_path"],
            }
        )
    css = "body{font:14px system-ui;background:#111;color:#eee;margin:18px}article{border:1px solid #555;padding:12px;margin:18px 0}article div{display:flex;gap:8px;overflow-x:auto}figure{margin:0;min-width:240px;flex:1}img{width:100%;height:340px;object-fit:contain;background:#222}figcaption{text-align:center;padding:5px}"
    index_path = stage / "index.html"
    index_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Edge.Cuts render recipe benchmark</title>"
        f"<style>{css}</style><h1>Edge.Cuts render recipes</h1>"
        "<p>Magenta contains only warped CAD raster content; the former projected-raster debug rectangle has been removed. No labels are requested or recorded.</p>"
        + "".join(cards),
        encoding="utf-8",
    )
    records_path = stage / "records.parquet"
    media_checksums_path = stage / "media_checksums.parquet"
    pq.write_table(pa.Table.from_pylist(output_records), records_path, compression="zstd")
    media_checksums = [
        {
            "relative_path": str(path.relative_to(stage)),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(media.iterdir())
        if path.is_file()
    ]
    pq.write_table(pa.Table.from_pylist(media_checksums), media_checksums_path, compression="zstd")
    summary = {
        "schema_version": "render-recipe-gallery/v1",
        "cases": len(output_records),
        "cases_by_type": {
            case_type: sum(row["case_type"] == case_type for row in output_records)
            for case_type in ("feedback", "edge_rescue", "edge_loss", "stable")
        },
        "projected_raster_frame_drawn": False,
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "render-recipe-gallery-success/v1",
        "records_sha256": sha256_file(records_path),
        "media_checksums_sha256": sha256_file(media_checksums_path),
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
    parser.add_argument("--calibration-records", type=Path, required=True)
    parser.add_argument("--roma", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                pairs_path=args.pairs,
                calibration_records_path=args.calibration_records,
                roma_paths=args.roma,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
