"""Render the compact, receipt-bound corpus coverage figure."""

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
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "compact-corpus-coverage/v5"
# v5 (text styling only; data and figure size unchanged):
# - every text element is 7.0 pt at placed size (the paper includes the PDF at .92\textwidth,
#   so 7.6 pt here prints at 7.0 pt);
# - one value label per row, "boards / mappings" in the series colours, after the longer bar
#   (two stacked 7 pt labels do not fit in an 11 pt row);
# - panel titles "(a) Source", "(b) Original ECAD format" (paper-wide "(a) Title" style).
# v4: source labels only: "MPS" -> "Monolithic Power Systems", "Other OSHWA" -> "Other OSHWA-linked".
BLUE = "#356AA0"
GREEN = "#218C74"
GRID = "#D9DEE5"
TEXT = "#1F2933"
FORMAT_ORDER = ["Altium", "Eagle", "KiCad", "Allegro", "Unknown / other"]
SOURCE_SHORT = {
    "OSHWA registry — other": "Other OSHWA-linked",
    "MPS": "Monolithic Power Systems",
    "Non-OSHWA GitHub / community": "Other GitHub/community",
    "Other vendor corpora": "Other vendors",
    "Multiple source groups": "Multiple sources",
}
SERIES_LABELS = ("Normalized objects", "Accepted mappings")
FIGURE_WIDTH_INCHES = 7.0
FIGURE_HEIGHT_INCHES = 2.28
PNG_DPI = 220
PLACED_SCALE = 0.92 * 506.295 / 504.0  # \includegraphics[width=.92\textwidth] of a 504 pt PDF
TEXT_SIZE = 7.6  # prints at 7.0 pt
SEPARATOR = "#7B8794"
PANEL_TITLES = {"source": "(a) Source", "format": "(b) Original ECAD format"}
LABEL_GAP_POINTS = 2.0


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _setup() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": TEXT_SIZE,
            "axes.titlesize": TEXT_SIZE,
            "axes.labelsize": TEXT_SIZE,
            "xtick.labelsize": TEXT_SIZE,
            "ytick.labelsize": TEXT_SIZE,
            "legend.fontsize": TEXT_SIZE,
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


def coverage_rows(
    designs: list[dict[str, Any]], relations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    design_sources = Counter(str(row["source_group"]) for row in designs)
    relation_sources = Counter(str(row["source_group"]) for row in relations)
    design_formats = Counter(str(row["source_format"]) for row in designs)
    relation_formats = Counter(str(row["source_format"]) for row in relations)
    source_order = [category for category, _ in design_sources.most_common()]
    format_order = [category for category in FORMAT_ORDER if category in design_formats]
    format_order.extend(sorted(set(design_formats) - set(format_order)))
    result = []
    for dimension, categories, left, right in (
        ("source", source_order, design_sources, relation_sources),
        ("format", format_order, design_formats, relation_formats),
    ):
        result.extend(
            {
                "dimension": dimension,
                "category": category,
                "normalized_objects": int(left[category]),
                "accepted_mappings": int(right[category]),
                "display_order": index,
            }
            for index, category in enumerate(categories)
        )
    return result


def _grouped_bars(
    axis: plt.Axes,
    categories: list[str],
    normalized: list[int],
    accepted: list[int],
    title: str,
    series_labels: tuple[str, str] = SERIES_LABELS,
) -> list[AnnotationBbox]:
    y = np.arange(len(categories))
    height = 0.30
    offset = 0.22
    axis.barh(y - offset, normalized, height=height, color=BLUE, label=series_labels[0])
    axis.barh(y + offset, accepted, height=height, color=GREEN, label=series_labels[1])
    axis.set_yticks(y, [SOURCE_SHORT.get(category, category) for category in categories])
    axis.invert_yaxis()
    axis.set_title(title, loc="left", fontweight="bold", pad=2)
    axis.grid(axis="x", color=GRID, linewidth=0.5)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", length=0, pad=2)
    axis.tick_params(axis="x", length=2, pad=1)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], integer=True))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    labels = []
    for row, normalized_count, accepted_count in zip(y, normalized, accepted, strict=True):
        packed = HPacker(
            children=[
                TextArea(f"{normalized_count:,}", textprops={"color": BLUE, "size": TEXT_SIZE}),
                TextArea(" / ", textprops={"color": SEPARATOR, "size": TEXT_SIZE}),
                TextArea(f"{accepted_count:,}", textprops={"color": GREEN, "size": TEXT_SIZE}),
            ],
            align="baseline",
            pad=0,
            sep=0,
        )
        label = AnnotationBbox(
            packed,
            (max(normalized_count, accepted_count), row),
            xybox=(LABEL_GAP_POINTS, 0),
            boxcoords="offset points",
            box_alignment=(0, 0.5),
            frameon=False,
            pad=0,
            annotation_clip=False,
        )
        axis.add_artist(label)
        labels.append(label)
    axis.set_xlim(0, max([*normalized, *accepted]) * 1.05)
    return labels


def _fit_labels(figure: plt.Figure, axes: list[plt.Axes], labels: list[list[AnnotationBbox]]) -> None:
    """Size the margins from the measured text, widen each x-range just enough for its value
    labels, then drop any x tick whose label would cross the figure edge."""
    for _ in range(12):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        width = figure.bbox.width
        changed = False
        for axis, axis_labels in zip(axes, labels, strict=True):
            right = max(label.get_window_extent(renderer).x1 for label in axis_labels)
            box = axis.get_window_extent(renderer)
            if right > box.x1 - 1.0:
                low, high = axis.get_xlim()
                axis.set_xlim(low, low + (high - low) * (right - box.x0 + 3.0) / (box.x1 - box.x0))
                changed = True
        widest = max(tick.get_window_extent(renderer).width for tick in axes[0].get_yticklabels())
        left = (widest + 6.0) / width
        # Panel (b)'s category labels sit in the gap between the panels, clear of panel (a).
        widest_b = max(tick.get_window_extent(renderer).width for tick in axes[1].get_yticklabels())
        gap = axes[1].get_window_extent(renderer).x0 - axes[0].get_window_extent(renderer).x1
        wspace = figure.subplotpars.wspace * (widest_b + 14.0) / gap
        if abs(left - figure.subplotpars.left) > 0.002 or abs(wspace - figure.subplotpars.wspace) > 0.01:
            figure.subplots_adjust(left=left, wspace=wspace)
            changed = True
        if not changed:
            break
    else:
        raise RuntimeError("coverage layout did not converge")
    for axis in axes:
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        low, high = axis.get_xlim()
        ticks = [tick for tick in axis.get_xticks() if low <= tick <= high]
        kept = [
            tick
            for tick, text in zip(axis.get_xticks(), axis.get_xticklabels(), strict=True)
            if low <= tick <= high and text.get_window_extent(renderer).x1 <= figure.bbox.width - 2.0
        ]
        if kept != ticks:
            axis.set_xticks(kept)
        axis.set_xlim(low, high)


def render_coverage(rows: list[dict[str, Any]], output_dir: Path, series_labels: tuple[str, str] = SERIES_LABELS) -> None:
    _setup()
    by_dimension: dict[str, list[dict[str, Any]]] = {}
    for dimension in ("source", "format"):
        by_dimension[dimension] = sorted(
            (row for row in rows if row["dimension"] == dimension),
            key=lambda row: int(row["display_order"]),
        )
    if not by_dimension["source"] or not by_dimension["format"]:
        raise ValueError("coverage figure requires source and format rows")
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH_INCHES, FIGURE_HEIGHT_INCHES),
        gridspec_kw={"width_ratios": [1.40, 1]},
        constrained_layout=False,
    )
    figure.subplots_adjust(left=0.17, right=0.985, bottom=0.115, top=0.80, wspace=0.35)
    all_labels = []
    for axis, dimension in ((axes[0], "source"), (axes[1], "format")):
        title = PANEL_TITLES[dimension]
        dimension_rows = by_dimension[dimension]
        all_labels.append(_grouped_bars(
            axis,
            [str(row["category"]) for row in dimension_rows],
            [int(row["normalized_objects"]) for row in dimension_rows],
            [int(row["accepted_mappings"]) for row in dimension_rows],
            title,
            series_labels,
        ))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncols=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.92),
        borderaxespad=0,
        columnspacing=1.4,
        handlelength=2.2,
        handletextpad=0.45,
    )
    _fit_labels(figure, list(axes), all_labels)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_dir / "corpus_coverage.png",
        dpi=PNG_DPI,
        facecolor="white",
        metadata={"Software": VERSION},
    )
    figure.savefig(
        output_dir / "corpus_coverage.pdf",
        facecolor="white",
        metadata={"Creator": VERSION, "CreationDate": None, "ModDate": None},
    )
    plt.close(figure)


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request = json.loads((output_dir / "request.json").read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed compact coverage output has another fingerprint")
    success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    for relative, expected in success["outputs"].items():
        path = output_dir / relative
        if not path.is_file() or _sha256_file(path) != expected:
            raise ValueError(f"compact coverage checksum mismatch: {path}")
    return success


def build(
    *,
    design_metrics_path: Path,
    accepted_relations_path: Path,
    output_dir: Path,
    expected_designs: int,
    expected_relations: int,
    source_fingerprint: str,
    code_revision: str,
    series_labels: tuple[str, str] = SERIES_LABELS,
) -> dict[str, Any]:
    if len(series_labels) != 2:
        raise ValueError("series_labels needs exactly two labels")
    if expected_designs < 1 or expected_relations < 1:
        raise ValueError("expected row counts must be positive")
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    inputs = {
        "design_metrics": _sha256_file(design_metrics_path),
        "accepted_relations": _sha256_file(accepted_relations_path),
    }
    config = {
        "figure_width_inches": FIGURE_WIDTH_INCHES,
        "figure_height_inches": FIGURE_HEIGHT_INCHES,
        "png_dpi": PNG_DPI,
        "legend": "dedicated_top_center_strip/v1",
        "layout": "paired_horizontal_bars/v2",
        "source_fingerprint": source_fingerprint,
        "code_revision": code_revision,
    }
    if tuple(series_labels) != SERIES_LABELS:
        config["series_labels"] = list(series_labels)
    payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    designs = pq.read_table(design_metrics_path).to_pylist()
    relations = pq.read_table(accepted_relations_path).to_pylist()
    if len(designs) != expected_designs or len(relations) != expected_relations:
        raise ValueError(
            "compact coverage input count mismatch: "
            f"{len(designs)} designs/{len(relations)} relations"
        )
    rows = coverage_rows(designs, relations)
    if sum(row["normalized_objects"] for row in rows if row["dimension"] == "source") != len(
        designs
    ):
        raise ValueError("source coverage does not close over normalized objects")
    if sum(row["accepted_mappings"] for row in rows if row["dimension"] == "source") != len(
        relations
    ):
        raise ValueError("source coverage does not close over accepted mappings")

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    render_coverage(rows, stage, tuple(series_labels))
    pq.write_table(pa.Table.from_pylist(rows), stage / "coverage_counts.parquet", compression="zstd")
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "normalized_objects": len(designs),
        "accepted_mappings": len(relations),
        "source_categories": sum(row["dimension"] == "source" for row in rows),
        "format_categories": sum(row["dimension"] == "format" for row in rows),
        "counting_units_or_values_changed": False,
        "config": config,
        "inputs": inputs,
    }
    _write_json(stage / "summary.json", summary)
    _write_json(
        stage / "request.json",
        {"schema_version": f"{VERSION}-request", **payload, "request_fingerprint": fingerprint},
    )
    output_names = [
        "corpus_coverage.png",
        "corpus_coverage.pdf",
        "coverage_counts.parquet",
        "summary.json",
        "request.json",
    ]
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "outputs": {name: _sha256_file(stage / name) for name in output_names},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design-metrics", type=Path, required=True)
    parser.add_argument("--accepted-relations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-designs", type=int, required=True)
    parser.add_argument("--expected-relations", type=int, required=True)
    parser.add_argument("--source-fingerprint", required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--series-labels", default=",".join(SERIES_LABELS),
                        help="legend labels for the two series, comma-separated")
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                design_metrics_path=args.design_metrics,
                accepted_relations_path=args.accepted_relations,
                output_dir=args.output_dir,
                expected_designs=args.expected_designs,
                expected_relations=args.expected_relations,
                source_fingerprint=args.source_fingerprint,
                code_revision=args.code_revision,
                series_labels=tuple(args.series_labels.split(",")),
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
