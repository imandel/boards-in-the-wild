"""Render a bounded Eagle mask-versus-photo audit gallery."""

from __future__ import annotations

import argparse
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
from ecad_match_bench.render_set_level_cascade_gallery import _thumb
from ecad_match_bench.render_xfeat_dense_gallery import _overlay

FILLED_VARIANT = "v3_eagle_mask_silk_edge_native"
OUTLINED_VARIANT = "v3_eagle_silk_edge_hole_outline_native"


def _edge_support(photo: np.ndarray, render: np.ndarray, homography_json: str) -> float:
    homography = np.asarray(json.loads(homography_json), dtype=np.float64)
    photo_edges = cv2.Canny(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), 60, 160)
    photo_edges = cv2.dilate(photo_edges, np.ones((5, 5), dtype=np.uint8))
    render_edges = cv2.Canny(render, 60, 160)
    warped = cv2.warpPerspective(
        render_edges,
        homography,
        (photo.shape[1], photo.shape[0]),
        flags=cv2.INTER_NEAREST,
    )
    denominator = int(np.count_nonzero(warped))
    return float(np.count_nonzero((warped > 0) & (photo_edges > 0)) / max(1, denominator))


def build(
    *,
    manifest_pairs_path: Path,
    derived_renders_path: Path,
    combined_pairs_path: Path,
    selections_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    manifest = {
        row["board_side_group_id"]: row for row in pq.read_table(manifest_pairs_path).to_pylist()
    }
    derived = {
        (row["normalized_board_id"], row["side"], row["recipe_variant"]): row
        for row in pq.read_table(derived_renders_path).to_pylist()
    }
    pairs = {row["pair_id"]: row for row in pq.read_table(combined_pairs_path).to_pylist()}
    selections = {
        row["board_side_group_id"]: row for row in pq.read_table(selections_path).to_pylist()
    }
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "media"
    media.mkdir(parents=True)
    records = []
    cards = []
    for index, (group, subject) in enumerate(sorted(manifest.items())):
        selected = selections[group]
        selected_pair = pairs[selected["pair_id"]]
        _preflight_photo(selected_pair)
        photo = cv2.imread(selected_pair["photo_path"], cv2.IMREAD_COLOR)
        baseline = cv2.imread(subject["render_path"], cv2.IMREAD_GRAYSCALE)
        filled_path = derived[(subject["normalized_board_id"], subject["side"], FILLED_VARIANT)][
            "render_path"
        ]
        outlined_path = derived[
            (subject["normalized_board_id"], subject["side"], OUTLINED_VARIANT)
        ]["render_path"]
        filled = cv2.imread(filled_path, cv2.IMREAD_GRAYSCALE)
        outlined = cv2.imread(outlined_path, cv2.IMREAD_GRAYSCALE)
        if any(image is None for image in (photo, baseline, filled, outlined)):
            raise ValueError(f"Eagle audit decode failure: {group}")
        variants = {"legacy": baseline, "filled": filled, "outlined": outlined}
        images: dict[str, np.ndarray] = {"photo": photo}
        supports = {}
        for role, render in variants.items():
            images[f"{role}_render"] = render
            images[f"{role}_overlay"] = _overlay(
                photo,
                cv2.cvtColor(render, cv2.COLOR_GRAY2BGR),
                selected["q75_homography_json"],
            )
            supports[role] = _edge_support(photo, render, selected["q75_homography_json"])
        names = {}
        for role, image in images.items():
            name = f"{index:03d}_{role}.jpg"
            _thumb(image, media / name)
            names[role] = name
        figures = [("photo", f"selected photo — {Path(selected_pair['photo_path']).name}")]
        for role, caption in (
            ("legacy", "legacy custom render"),
            ("filled", "clean match render; filled drill flashes"),
            ("outlined", "proposed display render; outlined holes"),
        ):
            figures.extend(
                [
                    (f"{role}_render", caption),
                    (f"{role}_overlay", f"{caption} overlay"),
                ]
            )
        figure_html = "".join(
            f'<figure><img loading="lazy" src="media/{names[role]}"><figcaption>{html.escape(caption)}</figcaption></figure>'
            for role, caption in figures
        )
        cards.append(
            f"<article><h2>{html.escape(group)} · {html.escape(subject['cohort'])} · {html.escape(selected['selection_status'])}</h2>"
            f'<div class="images">{figure_html}</div>'
            f"<p>edge support: legacy={supports['legacy']:.3f}, clean-filled={supports['filled']:.3f}, outlined-display={supports['outlined']:.3f}</p></article>"
        )
        records.append(
            {
                "board_side_group_id": group,
                "cohort": subject["cohort"],
                "side": subject["side"],
                "selection_status": selected["selection_status"],
                "selected_pair_id": selected["pair_id"],
                "selected_photo_path": selected_pair["photo_path"],
                "legacy_edge_support": supports["legacy"],
                "filled_edge_support": supports["filled"],
                "outlined_edge_support": supports["outlined"],
                "legacy_nonzero_fraction": float(np.count_nonzero(baseline) / baseline.size),
                "filled_nonzero_fraction": float(np.count_nonzero(filled) / filled.size),
                "outlined_nonzero_fraction": float(np.count_nonzero(outlined) / outlined.size),
            }
        )
    css = "body{font:14px system-ui;background:#111;color:#eee;margin:18px}h1{position:sticky;top:0;background:#111;padding:12px;z-index:2}article{border:1px solid #555;padding:12px;margin:18px 0}.images{display:flex;gap:8px;align-items:flex-start;overflow-x:auto}figure{margin:0;min-width:245px;flex:1}img{width:100%;height:355px;object-fit:contain;background:#222}figcaption{text-align:center;padding:5px}p{color:#ccc}"
    index_path = stage / "index.html"
    index_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Eagle photo audit</title>"
        f"<style>{css}</style><h1>Eagle render versus photo audit</h1>"
        "<p>Bounded read-only audit: nine user cases plus 40 deterministic accepted controls. The clean filled render remains registration evidence. The outlined-hole recipe is evaluated only as a display/projection representation. No labels are requested.</p>"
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
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[row["cohort"]].append(row)
    summary = {
        "schema_version": "eagle-renderer-photo-audit/v1",
        "cases": len(records),
        "cohort_counts": {key: len(value) for key, value in sorted(grouped.items())},
        "median_edge_support": {
            role: float(np.median([row[f"{role}_edge_support"] for row in records]))
            for role in ("legacy", "filled", "outlined")
        },
        "interpretation": "registration evidence and display masks are separate; outlined-hole display is not a promoted matcher recipe",
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "eagle-renderer-photo-audit-success/v1",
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
    parser.add_argument("--manifest-pairs", type=Path, required=True)
    parser.add_argument("--derived-renders", type=Path, required=True)
    parser.add_argument("--combined-pairs", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                manifest_pairs_path=args.manifest_pairs,
                derived_renders_path=args.derived_renders,
                combined_pairs_path=args.combined_pairs,
                selections_path=args.selections,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
