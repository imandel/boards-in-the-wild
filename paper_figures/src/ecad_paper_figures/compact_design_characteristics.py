"""Render the compact four-panel design-characteristics figure (paper Figure 4).

v1 was the untracked "paper-figure-options/v1" option 4A that produced the published
Figure 4. v2 reproduces it exactly from the same design_metrics table (the same 121 vector
drawings and 62 text spans, and a pixel-identical 300 dpi raster, when no exclusions are given).
It can also leave invalid-outline objects out of the board-area panel only
(configs/outline_validity_v1.json); the other three panels always count every object.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

VERSION = "compact-design-characteristics/v6"
# v5: panel titles "(a) Copper layers" ... (paper-wide "(a) Title" style).
# v6: the "(d)" title is 4.3 pt wider than "d  " and overhangs the last panel, which grew the
#     tight-cropped page and would rescale the placed figure by 0.8% (and reflow the paper).
#     The canvas is 6.92 in instead of 7.0 in, so the page stays 522.4 x 139.44 pt: every
#     placed font size is unchanged and the bars are about 1% narrower.
# v4: labels only: y-axis "objects" -> "boards"; b "Components / board" -> "Components per board";
# d "Passive package prevalence" -> "Passive package sizes", y-axis "% parsed" -> "% of boards". Values unchanged.
# v3: with --board-area, the area panel bins the corpus-wide board-area table (board-area/v1), the same
# area as Fig. 5, and leaves out invalid objects by the same rule (listed, < 10 mm^2, clamped).
MIN_VALID_AREA_MM2 = 10.0
LAYER_ORDER = ["2", "4", "6", "8", ">8", "Other", "Unknown"]
COMPONENT_ORDER = ["0", "1–10", "11–25", "26–50", "51–100", "101–200", "201–400", ">400", "Unknown"]
AREA_ORDER = ["<250", "250–500", "500–1k", "1–2.5k", "2.5–5k", "5–10k", "10–25k", ">25k", "Unknown"]
PACKAGE_SIZES = ("01005", "0201", "0402", "0603", "0805", "1206", "1210", "1812", "2010", "2512")
PANELS = (
    ("copper_layer_category", LAYER_ORDER, "#218C74", "(a) Copper layers", "boards"),
    ("component_category", COMPONENT_ORDER, "#C66A2B", "(b) Components per board", "boards"),
    ("area_category", AREA_ORDER, "#AA4465", "(c) Board area (mm²)", "boards"),
)
PACKAGE_PANEL = ("#B35B7B", "(d) Passive package sizes", "% of boards")
TEXT = "#1F2933"
GRID = "#D9DEE5"
FIGURE_WIDTH_INCHES = 6.92  # v6 (7.0 before): keeps the tight-cropped page at 522.4 x 139.44 pt
FIGURE_HEIGHT_INCHES = 1.82
BAR_WIDTH = 0.74
TICK_ROTATION = 42
TITLE_PAD = 2
PNG_DPI = 300


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _setup() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 7.6,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.2,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#89939E",
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.transparent": False,
        }
    )


def ordered_counts(rows: list[dict[str, Any]], field: str, order: list[str]) -> tuple[list[str], list[int]]:
    counts = Counter(row[field] for row in rows)
    categories = [value for value in order if value in counts]
    categories.extend(sorted(set(counts) - set(categories)))
    return categories, [counts[value] for value in categories]


def category_area(value: float | None) -> str:
    if value is None:
        return "Unknown"
    for limit, name in ((250, "<250"), (500, "250–500"), (1_000, "500–1k"), (2_500, "1–2.5k"), (5_000, "2.5–5k"), (10_000, "5–10k"), (25_000, "10–25k")):
        if value < limit:
            return name
    return ">25k"


def panel_values(
    designs: list[dict[str, Any]],
    area_excluded_ids: set[str] | frozenset[str] = frozenset(),
    area_by_id: dict[str, float | None] | None = None,
) -> list[tuple[list[str], list[float]]]:
    """Values for the four panels. Only the area panel drops the excluded objects; with
    area_by_id the area panel bins that area instead of the design-metric category."""
    values: list[tuple[list[str], list[float]]] = []
    for field, order, *_ in PANELS:
        rows = designs
        if field == "area_category":
            rows = [row for row in designs if row["normalized_object_id"] not in area_excluded_ids]
            if area_by_id is not None:
                rows = [{**row, "area_category": category_area(area_by_id.get(row["normalized_object_id"]))} for row in rows]
        categories, counts = ordered_counts(rows, field, order)
        values.append((categories, [float(count) for count in counts]))
    parsed = [row for row in designs if row["normalized_parse_status"] == "ok"]
    values.append(
        (
            list(PACKAGE_SIZES),
            [
                sum(size in (row["passive_sizes"] or []) for row in parsed) * 100.0 / len(parsed) if parsed else 0.0
                for size in PACKAGE_SIZES
            ],
        )
    )
    return values


def render(values: list[tuple[list[str], list[float]]], output_dir: Path) -> None:
    _setup()
    figure, axes = plt.subplots(1, 4, figsize=(FIGURE_WIDTH_INCHES, FIGURE_HEIGHT_INCHES), constrained_layout=True)
    styles = [(color, title, ylabel) for _, _, color, title, ylabel in PANELS] + [PACKAGE_PANEL]
    for axis, (categories, counts), (color, title, ylabel) in zip(axes, values, styles, strict=True):
        positions = list(range(len(categories)))
        axis.bar(positions, counts, width=BAR_WIDTH, color=color)
        axis.set_xticks(positions, labels=categories, rotation=TICK_ROTATION, ha="right", rotation_mode="anchor")
        axis.set_ylabel(ylabel, labelpad=1)
        axis.set_title(title, loc="left", fontweight="bold", pad=TITLE_PAD)
        axis.grid(axis="y", color=GRID, linewidth=0.5)
        axis.set_axisbelow(True)
        axis.tick_params(axis="both", which="both", length=2, pad=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_dir / "design_characteristics.pdf",
        bbox_inches="tight",
        facecolor="white",
        metadata={"Creator": VERSION, "CreationDate": None, "ModDate": None},
    )
    figure.savefig(
        output_dir / "design_characteristics.png",
        bbox_inches="tight",
        dpi=PNG_DPI,
        facecolor="white",
        metadata={"Software": VERSION},
    )
    plt.close(figure)


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request = json.loads((output_dir / "request.json").read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed design-characteristics output has another fingerprint")
    success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    for relative, expected in success["outputs"].items():
        path = output_dir / relative
        if not path.is_file() or _sha256_file(path) != expected:
            raise ValueError(f"design-characteristics checksum mismatch: {path}")
    return success


def build(
    *,
    design_metrics_path: Path,
    outline_exclusions_path: Path | None,
    output_dir: Path,
    board_area_path: Path | None = None,
    expected_designs: int,
    source_fingerprint: str,
    code_revision: str,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    inputs = {"design_metrics": _sha256_file(design_metrics_path)}
    if outline_exclusions_path is not None:
        inputs["outline_exclusions"] = _sha256_file(outline_exclusions_path)
    if board_area_path is not None:
        inputs["board_area"] = _sha256_file(board_area_path)
    config = {
        "figure_width_inches": FIGURE_WIDTH_INCHES,
        "figure_height_inches": FIGURE_HEIGHT_INCHES,
        "bar_width": BAR_WIDTH,
        "tick_rotation": TICK_ROTATION,
        "title_pad": TITLE_PAD,
        "png_dpi": PNG_DPI,
        "source_fingerprint": source_fingerprint,
        "code_revision": code_revision,
    }
    payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    designs = pq.read_table(design_metrics_path).to_pylist()
    if len(designs) != expected_designs:
        raise ValueError(f"design-characteristics input count mismatch: {len(designs)} designs")
    excluded: list[dict[str, Any]] = []
    excluded_ids: set[str] = set()
    if outline_exclusions_path is not None:
        listed = json.loads(outline_exclusions_path.read_text(encoding="utf-8"))["excluded"]
        by_id = {row["normalized_object_id"]: row for row in designs}
        for item in listed:
            row = by_id.get(item["normalized_object_id"])
            if row is None or row["normalized_sha256"] != item["normalized_sha256"]:
                raise ValueError(f"exclusion does not match design_metrics: {item['normalized_object_id']}")
            excluded_ids.add(item["normalized_object_id"])
            excluded.append(
                {
                    "normalized_object_id": item["normalized_object_id"],
                    "area_category": row["area_category"],
                    "area_mm2": row["area_mm2"],
                    "reason": item["reason"],
                }
            )
    area_by_id = None
    if board_area_path is not None:
        board_area = {row["normalized_object_id"]: row for row in pq.read_table(board_area_path).to_pylist()}
        area_by_id = {oid: row["area_mm2"] for oid, row in board_area.items()}
        for oid, row in board_area.items():
            reason = ("area_below_10mm2" if row["area_mm2"] is not None and row["area_mm2"] < MIN_VALID_AREA_MM2 else None) or ("coordinate_clamp" if row["clamp"] else None)
            if reason and oid not in excluded_ids:
                excluded_ids.add(oid)
                excluded.append({"normalized_object_id": oid, "area_category": category_area(row["area_mm2"]), "area_mm2": row["area_mm2"], "reason": reason})
    before = panel_values(designs)
    after = panel_values(designs, excluded_ids, area_by_id)

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    render(after, stage)
    names = ["copper_layers", "components", "board_area", "passive_package_percent"]
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "normalized_objects": len(designs),
        "panels": {
            name: {
                "categories": categories,
                "values": values_after,
                "values_before_exclusion": values_before,
                "objects_counted": sum(values_after) if name != "passive_package_percent" else None,
            }
            for name, (categories, values_after), (_, values_before) in zip(names, after, before, strict=True)
        },
        "area_panel_excluded_invalid_outlines": excluded,
        "config": config,
        "inputs": inputs,
    }
    _write_json(stage / "summary.json", summary)
    _write_json(stage / "request.json", {"schema_version": f"{VERSION}-request", **payload, "request_fingerprint": fingerprint})
    outputs = ["design_characteristics.pdf", "design_characteristics.png", "summary.json", "request.json"]
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "outputs": {name: _sha256_file(stage / name) for name in outputs},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design-metrics", type=Path, required=True)
    parser.add_argument("--outline-exclusions", type=Path)
    parser.add_argument("--board-area", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-designs", type=int, required=True)
    parser.add_argument("--source-fingerprint", required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                design_metrics_path=args.design_metrics,
                outline_exclusions_path=args.outline_exclusions,
                board_area_path=args.board_area,
                output_dir=args.output_dir,
                expected_designs=args.expected_designs,
                source_fingerprint=args.source_fingerprint,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
