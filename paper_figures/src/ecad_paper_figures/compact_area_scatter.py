"""Render the compact, vector area-versus-complexity figure."""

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
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.lines import Line2D

VERSION = "compact-area-scatter/v5"
# v5: with --board-area, the area comes from the corpus-wide board-area table (board-area/v1) and the
# validity rule is applied by rule: listed objects, plotted area < 10 mm^2, or clamped coordinates.
# v4: objects listed as invalid outlines (configs/outline_validity_v1.json: plotted area < 10 mm^2 or
# coordinates at the +-2^31 nm clamp) are left out of the plot instead of drawn as open circles.
MIN_VALID_AREA_MM2 = 10.0
FORMAT_ORDER = ["Altium", "Eagle", "KiCad", "Allegro", "Unknown / other"]
FORMAT_COLORS = {
    "Altium": "#6B4C9A",
    "Eagle": "#168C7A",
    "KiCad": "#D2692D",
    "Allegro": "#5C677D",
    "Unknown / other": "#9AA3AD",
}
GRID = "#D9DEE5"
TEXT = "#1F2933"
FIGURE_WIDTH_INCHES = 7.0
FIGURE_HEIGHT_INCHES = 2.42
PNG_DPI = 440
POINT_SIZE = 3.0
POINT_ALPHA = 0.20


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


def scatter_rows(
    designs: list[dict[str, Any]], audit: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """One point per measured object; an area audit (camera_ready_tables area-audit)
    replaces the plotted area and marks broken outlines."""
    return [
        {
            "normalized_object_id": str(row["normalized_object_id"]),
            "source_format": str(row["source_format"]),
            "area_mm2": float(audit[row["normalized_object_id"]]["plotted_area_mm2"]) if audit else float(row["area_mm2"]),
            "area_rule": str(audit[row["normalized_object_id"]]["area_rule"]) if audit else "outline_extent",
            "footprint_count": int(row["footprint_count"]),
        }
        for row in designs
        if row.get("area_mm2") is not None
        and float(row["area_mm2"]) > 0
        and row.get("footprint_count") is not None
        and int(row["footprint_count"]) > 0
        and str(row["source_format"]) in FORMAT_ORDER
    ]


def exclude_invalid_outlines(
    rows: list[dict[str, Any]], exclusions: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop the listed invalid-outline objects. Every object whose plotted area is below
    MIN_VALID_AREA_MM2 must be listed, so the rule cannot silently miss one."""
    listed = {item["normalized_object_id"]: item for item in exclusions["excluded"]}
    below = {row["normalized_object_id"] for row in rows if row["area_mm2"] < MIN_VALID_AREA_MM2}
    missing = sorted(below - set(listed))
    if missing:
        raise ValueError(f"objects below {MIN_VALID_AREA_MM2} mm^2 are not listed as invalid: {missing}")
    kept = [row for row in rows if row["normalized_object_id"] not in listed]
    dropped = [
        {
            "normalized_object_id": row["normalized_object_id"],
            "source_format": row["source_format"],
            "plotted_area_mm2": row["area_mm2"],
            "reason": listed[row["normalized_object_id"]]["reason"],
        }
        for row in rows
        if row["normalized_object_id"] in listed
    ]
    return kept, dropped


def board_area_rows(designs: list[dict[str, Any]], board_area: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """One point per object with a board-area-table area and components (board-area/v1)."""
    rows = []
    for row in designs:
        area = board_area.get(row["normalized_object_id"], {})
        if (
            area.get("area_mm2") is not None
            and float(area["area_mm2"]) > 0
            and row.get("footprint_count") is not None
            and int(row["footprint_count"]) > 0
            and str(row["source_format"]) in FORMAT_ORDER
        ):
            rows.append(
                {
                    "normalized_object_id": str(row["normalized_object_id"]),
                    "source_format": str(row["source_format"]),
                    "area_mm2": float(area["area_mm2"]),
                    "area_rule": str(area["area_source"]),
                    "footprint_count": int(row["footprint_count"]),
                }
            )
    return rows


def apply_validity_rule(
    rows: list[dict[str, Any]], listed: dict[str, Any], board_area: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop listed objects, objects with area < MIN_VALID_AREA_MM2, and clamped objects."""
    listed_ids = {item["normalized_object_id"]: item["reason"] for item in listed["excluded"]}
    kept, dropped = [], []
    for row in rows:
        oid = row["normalized_object_id"]
        reasons = []
        if oid in listed_ids:
            reasons.append("listed:" + listed_ids[oid])
        if row["area_mm2"] < MIN_VALID_AREA_MM2:
            reasons.append("area_below_10mm2")
        if board_area.get(oid, {}).get("clamp"):
            reasons.append("coordinate_clamp")
        if reasons:
            dropped.append({"normalized_object_id": oid, "source_format": row["source_format"], "plotted_area_mm2": row["area_mm2"], "reason": "+".join(reasons)})
        else:
            kept.append(row)
    return kept, dropped


def legend_handles(formats: list[str]) -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=4.5,
            markerfacecolor=FORMAT_COLORS[format_name],
            markeredgecolor="none",
            alpha=1.0,
            label=format_name,
        )
        for format_name in formats
    ]


def render_area_scatter(rows: list[dict[str, Any]], output_dir: Path) -> None:
    _setup()
    if not rows:
        raise ValueError("area-versus-complexity figure requires measured objects")
    present_formats = [
        format_name
        for format_name in FORMAT_ORDER
        if any(row["source_format"] == format_name for row in rows)
    ]
    figure, axis = plt.subplots(
        figsize=(FIGURE_WIDTH_INCHES, FIGURE_HEIGHT_INCHES),
        constrained_layout=True,
    )
    for format_name in present_formats:
        points = [row for row in rows if row["source_format"] == format_name]
        axis.scatter(
            [row["area_mm2"] for row in points],
            [row["footprint_count"] for row in points],
            s=POINT_SIZE,
            alpha=POINT_ALPHA,
            color=FORMAT_COLORS[format_name],
            edgecolors="none",
            rasterized=False,
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.grid(color=GRID, linewidth=0.45)
    axis.set_axisbelow(True)
    axis.set_xlabel("Board area (mm²)", labelpad=1)
    axis.set_ylabel("Components", labelpad=1)
    axis.tick_params(axis="both", which="both", length=2, pad=1)
    axis.legend(
        handles=legend_handles(present_formats),
        ncols=5,
        frameon=False,
        loc="upper left",
        columnspacing=0.95,
        handletextpad=0.24,
    )
    axis.text(
        0.99,
        0.02,
        f"n={len(rows):,}",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_dir / "area_vs_complexity.png",
        dpi=PNG_DPI,
        facecolor="white",
        metadata={"Software": VERSION},
    )
    figure.savefig(
        output_dir / "area_vs_complexity.pdf",
        facecolor="white",
        metadata={"Creator": VERSION, "CreationDate": None, "ModDate": None},
    )
    plt.close(figure)


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request = json.loads((output_dir / "request.json").read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed compact scatter output has another fingerprint")
    success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    for relative, expected in success["outputs"].items():
        path = output_dir / relative
        if not path.is_file() or _sha256_file(path) != expected:
            raise ValueError(f"compact scatter checksum mismatch: {path}")
    return success


def build(
    *,
    design_metrics_path: Path,
    area_audit_path: Path | None = None,
    outline_exclusions_path: Path | None = None,
    board_area_path: Path | None = None,
    output_dir: Path,
    expected_designs: int,
    expected_points: int,
    source_fingerprint: str,
    code_revision: str,
) -> dict[str, Any]:
    if expected_designs < 1 or expected_points < 1:
        raise ValueError("expected row counts must be positive")
    if not code_revision or any(
        character not in "0123456789abcdef" for character in code_revision
    ):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    inputs = {"design_metrics": _sha256_file(design_metrics_path)}
    if area_audit_path is not None:
        inputs["area_audit"] = _sha256_file(area_audit_path)
    if outline_exclusions_path is not None:
        inputs["outline_exclusions"] = _sha256_file(outline_exclusions_path)
    if board_area_path is not None:
        inputs["board_area"] = _sha256_file(board_area_path)
    config = {
        "figure_width_inches": FIGURE_WIDTH_INCHES,
        "figure_height_inches": FIGURE_HEIGHT_INCHES,
        "png_dpi": PNG_DPI,
        "point_representation": "vector/v1",
        "point_size": POINT_SIZE,
        "point_alpha": POINT_ALPHA,
        "legend_alpha": 1.0,
        "source_fingerprint": source_fingerprint,
        "code_revision": code_revision,
    }
    payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    designs = pq.read_table(design_metrics_path).to_pylist()
    if len(designs) != expected_designs:
        raise ValueError(
            f"compact scatter input count mismatch: {len(designs)} designs"
        )
    audit = None
    if area_audit_path is not None:
        audit = {row["normalized_object_id"]: row for row in pq.read_table(area_audit_path).to_pylist()}
    excluded: list[dict[str, Any]] = []
    if board_area_path is not None:
        board_area = {row["normalized_object_id"]: row for row in pq.read_table(board_area_path).to_pylist()}
        rows = board_area_rows(designs, board_area)
        measured_before_exclusion = len(rows)
        listed = json.loads(outline_exclusions_path.read_text(encoding="utf-8")) if outline_exclusions_path else {"excluded": []}
        rows, excluded = apply_validity_rule(rows, listed, board_area)
    else:
        rows = scatter_rows(designs, audit)
        measured_before_exclusion = len(rows)
        if outline_exclusions_path is not None:
            rows, excluded = exclude_invalid_outlines(
                rows, json.loads(outline_exclusions_path.read_text(encoding="utf-8"))
            )
    if len(rows) != expected_points:
        raise ValueError(f"compact scatter point count mismatch: {len(rows)} points")
    rows.sort(key=lambda row: str(row["normalized_object_id"]))

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    render_area_scatter(rows, stage)
    pq.write_table(
        pa.Table.from_pylist(rows), stage / "scatter_points.parquet", compression="zstd"
    )
    format_counts = Counter(str(row["source_format"]) for row in rows)
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "normalized_objects": len(designs),
        "measured_objects_before_exclusion": measured_before_exclusion,
        "measured_objects": len(rows),
        "excluded_invalid_outlines": excluded,
        "format_counts": {
            format_name: int(format_counts[format_name])
            for format_name in FORMAT_ORDER
            if format_name in format_counts
        },
        "counting_units_or_values_changed": area_audit_path is not None,
        "area_rule_counts": dict(Counter(str(row["area_rule"]) for row in rows)),
        "config": config,
        "inputs": inputs,
    }
    _write_json(stage / "summary.json", summary)
    _write_json(
        stage / "request.json",
        {
            "schema_version": f"{VERSION}-request",
            **payload,
            "request_fingerprint": fingerprint,
        },
    )
    output_names = [
        "area_vs_complexity.png",
        "area_vs_complexity.pdf",
        "scatter_points.parquet",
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--area-audit", type=Path)
    parser.add_argument("--outline-exclusions", type=Path)
    parser.add_argument("--board-area", type=Path)
    parser.add_argument("--expected-designs", type=int, required=True)
    parser.add_argument("--expected-points", type=int, required=True)
    parser.add_argument("--source-fingerprint", required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                design_metrics_path=args.design_metrics,
                area_audit_path=args.area_audit,
                outline_exclusions_path=args.outline_exclusions,
                board_area_path=args.board_area,
                output_dir=args.output_dir,
                expected_designs=args.expected_designs,
                expected_points=args.expected_points,
                source_fingerprint=args.source_fingerprint,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
