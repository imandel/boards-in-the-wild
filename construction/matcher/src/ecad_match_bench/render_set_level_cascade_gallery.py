"""Render a read-only quality and consensus gallery for set-level cascade selections."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.real_registration_experiment import _preflight_photo
from ecad_match_bench.render_xfeat_dense_gallery import _fit, _overlay

FEEDBACK_GROUPS = {
    "nboard_d58049727f0f184b1a87:F",
    "nboard_c9526625ca1b68c840be:B",
    "nboard_42502241cacaeb47ac9f:B",
    "nboard_51669f2c68f7bc6be9d8:B",
    "nboard_f15e11ac1f624e93347e:F",
    "nboard_226829d00f87261e7da2:B",
    "nboard_dc0606beca72fcc80475:B",
    "nboard_34554240b04fc1db5b09:B",
    "nboard_702affcc6418e0e35cd3:F",
    "nboard_702affcc6418e0e35cd3:B",
}


def _old_loma_score(row: dict[str, Any]) -> float:
    if row["status"] != "succeeded":
        return -1e20
    coverage = min(float(row["source_grid_coverage"]), float(row["target_grid_coverage"]))
    error = max(float(row["symmetric_error_median"] or 1000), 0.25)
    gate = (
        1
        if float(row["projected_in_frame_fraction"] or 0) >= 0.5
        and 0.01 <= float(row["projected_area_ratio"] or 0) <= 2
        else 0
    )
    return gate * 1e6 + 1000 * coverage + math.log1p(int(row["inlier_count"])) * 10 - error


def _thumb(image, path: Path) -> None:
    fitted = _fit(image, maximum_width=850, maximum_height=650)
    cv2.imwrite(str(path), fitted, [cv2.IMWRITE_JPEG_QUALITY, 90])


def build(
    *,
    pairs_path: Path,
    loma_attempts_path: Path,
    cascade_rankings_path: Path,
    cascade_selections_path: Path,
    output_dir: Path,
    maximum_cases: int = 80,
    include_all_selections: bool = False,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    loma_rows = pq.read_table(loma_attempts_path).to_pylist()
    loma_by_group: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in loma_rows:
        loma_by_group[row["board_side_group_id"]].append(row)
    old_top = {
        group: sorted(rows, key=lambda row: (-_old_loma_score(row), row["pair_id"]))[0]
        for group, rows in loma_by_group.items()
    }
    rankings_sha256 = sha256_file(cascade_rankings_path)
    selections = pq.read_table(cascade_selections_path).to_pylist()
    selected_by_group = {row["board_side_group_id"]: row for row in selections}
    legacy_by_group: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs.values():
        if pair["legacy_accepted_target"]:
            legacy_by_group[pair["board_side_group_id"]].append(pair)
    legacy_best = {
        group: sorted(rows, key=lambda row: (-float(row["legacy_score"]), row["pair_id"]))[0]
        for group, rows in legacy_by_group.items()
    }
    changed = [
        row
        for row in selections
        if old_top[row["board_side_group_id"]]["pair_id"] != row["pair_id"]
        and row["consensus_within_2pct"]
    ]
    uncertain = [
        row for row in selections if not row["consensus_within_2pct"] or not row["geometry_gate"]
    ]
    stable = [
        row
        for row in selections
        if row["consensus_within_2pct"]
        and old_top[row["board_side_group_id"]]["pair_id"] == row["pair_id"]
    ]

    def order(row: dict[str, Any]) -> str:
        return hashlib.sha256(f"cascade-gallery/v1:{row['pair_id']}".encode()).hexdigest()

    if include_all_selections:
        requested_groups = [row["board_side_group_id"] for row in sorted(selections, key=order)]
    else:
        requested_groups = sorted(FEEDBACK_GROUPS & set(selected_by_group))
        for cohort, count in ((changed, 30), (uncertain, 25), (stable, 20)):
            for row in sorted(cohort, key=order)[:count]:
                if row["board_side_group_id"] not in requested_groups:
                    requested_groups.append(row["board_side_group_id"])
    requested_groups = requested_groups[:maximum_cases]

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "media"
    media.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    cards: list[str] = []
    for index, group in enumerate(requested_groups):
        selected = selected_by_group[group]
        selected_pair = pairs[selected["pair_id"]]
        old_pair = pairs[old_top[group]["pair_id"]]
        legacy_pair = legacy_best.get(group)
        for pair in (selected_pair, old_pair, legacy_pair):
            if pair is not None:
                _preflight_photo(pair)
        render = cv2.imread(selected_pair["render_path"], cv2.IMREAD_COLOR)
        selected_photo = cv2.imread(selected_pair["photo_path"], cv2.IMREAD_COLOR)
        old_photo = cv2.imread(old_pair["photo_path"], cv2.IMREAD_COLOR)
        legacy_photo = (
            cv2.imread(legacy_pair["photo_path"], cv2.IMREAD_COLOR)
            if legacy_pair is not None
            else None
        )
        if render is None or selected_photo is None or old_photo is None:
            raise ValueError(f"decode failure: {group}")
        images = {
            "render": render,
            "old_loma": old_photo,
            "selected": selected_photo,
            "overlay": _overlay(selected_photo, render, selected["q75_homography_json"]),
        }
        if legacy_photo is not None:
            images["legacy"] = legacy_photo
        names: dict[str, str] = {}
        for role, image in images.items():
            name = f"{index:03d}_{role}.jpg"
            _thumb(image, media / name)
            names[role] = name
        legacy_name = Path(legacy_pair["photo_path"]).name if legacy_pair else "none"
        selection_status = selected.get("selection_status", "legacy_forced_rank1")
        state = (
            "feedback case"
            if group in FEEDBACK_GROUPS
            else "changed selection"
            if old_pair["pair_id"] != selected_pair["pair_id"]
            else "stable selection"
        )
        figures = [
            ("render", "CAD render"),
            ("old_loma", f"old LoMa rank 1 — {Path(old_pair['photo_path']).name}"),
            ("selected", f"cascade selected — {Path(selected_pair['photo_path']).name}"),
            ("overlay", "selected + RoMa q75 overlay"),
        ]
        if "legacy" in names:
            figures.append(("legacy", f"highest-score legacy target — {legacy_name}"))
        figure_html = "".join(
            f'<figure><img loading="lazy" src="media/{names[role]}"><figcaption>{html.escape(caption)}</figcaption></figure>'
            for role, caption in figures
        )
        delta = selected["loma_roma_corner_delta"]
        cards.append(
            f'<article><h2>{html.escape(group)} · {state} · {html.escape(selection_status)}</h2><div class="images">{figure_html}</div>'
            f"<p>LoMa/RoMa corner delta: {delta:.4f}"
            if delta is not None
            else f'<article><h2>{html.escape(group)} · {state} · {html.escape(selection_status)}</h2><div class="images">{figure_html}</div><p>LoMa/RoMa corner delta: unavailable'
        )
        cards[-1] += (
            f" · consensus ≤2%: {selected['consensus_within_2pct']} · geometry gate: {selected['geometry_gate']}"
            f" · shortlist size: {selected['shortlist_size']}</p></article>"
        )
        records.append(
            {
                "board_side_group_id": group,
                "case_type": state,
                "selection_status": selection_status,
                "selected_pair_id": selected["pair_id"],
                "old_loma_pair_id": old_pair["pair_id"],
                "legacy_pair_id": legacy_pair["pair_id"] if legacy_pair else "",
                "selection_changed": selected["pair_id"] != old_pair["pair_id"],
                "consensus_within_2pct": selected["consensus_within_2pct"],
                "geometry_gate": selected["geometry_gate"],
                "loma_roma_corner_delta": delta,
                "selected_image": names["selected"],
                "overlay_image": names["overlay"],
            }
        )
    css = """body{font:14px system-ui;background:#111;color:#eee;margin:18px}h1{position:sticky;top:0;background:#111;padding:12px;z-index:2}article{border:1px solid #555;padding:12px;margin:18px 0}.images{display:flex;gap:8px;align-items:flex-start;overflow-x:auto}figure{margin:0;min-width:240px;flex:1}img{width:100%;height:360px;object-fit:contain;background:#222}figcaption{text-align:center;padding:5px}p{color:#ccc}code{font-size:12px}"""
    (stage / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>LoMa + RoMa set-level cascade</title>"
        f"<style>{css}</style><h1>Quality-aware LoMa shortlist + RoMa verification</h1>"
        "<p>No labels are requested or recorded. <b>Accepted</b> requires LoMa/RoMa agreement within 2% plus geometry; <b>uncertain</b> and <b>no_plausible_match</b> show only a leading hypothesis, not an accepted match. Target-grid coverage is excluded from identity ranking. Magenta shows the RoMa q75 registration. Legacy targets are weak evidence.</p>"
        + "".join(cards),
        encoding="utf-8",
    )
    records_path = stage / "records.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    summary = {
        "schema_version": "set-level-cascade-gallery/v1",
        "cases": len(records),
        "include_all_selections": include_all_selections,
        "cascade_rankings_sha256": rankings_sha256,
        "feedback_cases": sum(row["case_type"] == "feedback case" for row in records),
        "changed_selections": sum(row["selection_changed"] for row in records),
        "selection_status_counts": {
            status: sum(row["selection_status"] == status for row in records)
            for status in ("accepted", "uncertain", "no_plausible_match", "legacy_forced_rank1")
        },
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "set-level-cascade-gallery-success/v1",
        "records_sha256": sha256_file(records_path),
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
    parser.add_argument("--loma-attempts", type=Path, required=True)
    parser.add_argument("--cascade-rankings", type=Path, required=True)
    parser.add_argument("--cascade-selections", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--maximum-cases", type=int, default=80)
    parser.add_argument("--include-all-selections", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                pairs_path=args.pairs,
                loma_attempts_path=args.loma_attempts,
                cascade_rankings_path=args.cascade_rankings,
                cascade_selections_path=args.cascade_selections,
                output_dir=args.output_dir,
                maximum_cases=args.maximum_cases,
                include_all_selections=args.include_all_selections,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
