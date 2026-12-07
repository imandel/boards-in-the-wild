"""Build a bounded coordinate-aware Edge.Cuts render-recipe benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cairosvg
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

FEEDBACK_GROUPS = {
    "nboard_d809f2528afb0479a8dd:B",
    "nboard_01c450cc8062bd98ca54:F",
    "nboard_27f27a7a409442223e45:F",
    "nboard_0425215f976305e442dd:F",
    "nboard_455495a8d0be4c89571f:F",
    "nboard_0f07fe713dc61d428337:F",
    "nboard_28e18f11d4478d2fc9a7:F",
    "nboard_1a358828cd5539cc48a4:B",
    "nboard_c18dde068473d735c9ed:F",
    "nboard_b954fb3291a5be9542b1:F",
    "nboard_59b57d27f80ba7ffabba:F",
    "nboard_12230937a96accc812c1:F",
}

DERIVED_VARIANTS = (
    "v3_base_edge_native",
    "v3_base_edge_bold",
    "v3_mask_silk_edge_native",
    "v3_silk_edge_native",
    "v3_edge_only",
)
EXISTING_VARIANTS = ("v3_base", "v3_clip_bold", "base", "clip_bold")


def _order(value: str) -> str:
    return hashlib.sha256(f"render-recipe-pilot/v1:{value}".encode()).hexdigest()


def _layer_svg(*, board_path: Path, layers: str, kicad_cli: Path, output_path: Path) -> None:
    command = [
        str(kicad_cli),
        "pcb",
        "export",
        "svg",
        "--layers",
        layers,
        "--black-and-white",
        "--exclude-drawing-sheet",
        "--mode-single",
        "--fit-page-to-board",
        "-o",
        str(output_path),
        str(board_path),
    ]
    subprocess.run(command, check=True, capture_output=True, timeout=300)


def _aligned_layer_mask(svg_path: Path, render_meta: dict[str, Any]) -> np.ndarray:
    raster = render_meta["raster"]
    raster_width, raster_height = map(int, raster["raster_size"])
    png = cairosvg.svg2png(
        bytestring=svg_path.read_bytes(),
        output_width=raster_width,
        output_height=raster_height,
        background_color="white",
    )
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (raster_height, raster_width):
        raise ValueError("layer SVG rasterization shape mismatch")
    inverted = 255 - image
    x, y, width, height = map(int, raster["crop_xywh"])
    crop = inverted[y : y + height, x : x + width]
    scale = float(raster["resize_scale"])
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    resized = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    size = int(raster["size"])
    offset_x, offset_y = map(int, raster["pad_xy"])
    output = np.zeros((size, size), dtype=np.uint8)
    end_x = min(size, offset_x + resized_width)
    end_y = min(size, offset_y + resized_height)
    output[offset_y:end_y, offset_x:end_x] = resized[: end_y - offset_y, : end_x - offset_x]
    if raster["flip_x"]:
        output = cv2.flip(output, 1)
    return output


def _existing_derived_evidence(
    *,
    board_path: Path,
    baseline_path: Path,
    baseline_meta_path: Path,
    destinations: dict[str, Path],
) -> dict[str, Any]:
    edge = cv2.imread(str(destinations["v3_edge_only"]), cv2.IMREAD_GRAYSCALE)
    if edge is None:
        raise ValueError("existing Edge.Cuts checkpoint decode failed")
    return {
        "edge_nonzero_pixels": int(np.count_nonzero(edge)),
        "edge_fraction": float(np.count_nonzero(edge) / edge.size),
        "board_sha256": sha256_file(board_path),
        "baseline_sha256": sha256_file(baseline_path),
        "baseline_meta_sha256": sha256_file(baseline_meta_path),
    }


def _derive_variants(
    *,
    board_path: Path,
    baseline_path: Path,
    baseline_meta_path: Path,
    kicad_cli: Path,
    destinations: dict[str, Path],
) -> dict[str, Any]:
    baseline = cv2.imread(str(baseline_path), cv2.IMREAD_GRAYSCALE)
    if baseline is None:
        raise ValueError(f"baseline render decode failed: {baseline_path}")
    render_meta = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary = Path(temporary_directory)
        edge_svg = temporary / "edge.svg"
        side = "B" if render_meta["projection"]["back"] else "F"
        mask_silk_svg = temporary / "mask_silk.svg"
        silk_svg = temporary / "silk.svg"
        _layer_svg(
            board_path=board_path,
            layers="Edge.Cuts",
            kicad_cli=kicad_cli,
            output_path=edge_svg,
        )
        _layer_svg(
            board_path=board_path,
            layers=f"{side}.Mask,{side}.SilkS",
            kicad_cli=kicad_cli,
            output_path=mask_silk_svg,
        )
        _layer_svg(
            board_path=board_path,
            layers=f"{side}.SilkS",
            kicad_cli=kicad_cli,
            output_path=silk_svg,
        )
        edge = _aligned_layer_mask(edge_svg, render_meta)
        mask_silk = _aligned_layer_mask(mask_silk_svg, render_meta)
        silk = _aligned_layer_mask(silk_svg, render_meta)
    if edge.shape != baseline.shape:
        raise ValueError("aligned Edge.Cuts mask does not match baseline render")
    bold = cv2.dilate(edge, np.ones((3, 3), dtype=np.uint8), iterations=1)
    images = {
        "v3_base_edge_native": np.maximum(baseline, edge),
        "v3_base_edge_bold": np.maximum(baseline, bold),
        "v3_mask_silk_edge_native": np.maximum(mask_silk, edge),
        "v3_silk_edge_native": np.maximum(silk, edge),
        "v3_edge_only": edge,
    }
    for variant, image in images.items():
        destinations[variant].parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destinations[variant]), image):
            raise ValueError(f"failed to write {variant}")
    return {
        "edge_nonzero_pixels": int(np.count_nonzero(edge)),
        "edge_fraction": float(np.count_nonzero(edge) / edge.size),
        "board_sha256": sha256_file(board_path),
        "baseline_sha256": sha256_file(baseline_path),
        "baseline_meta_sha256": sha256_file(baseline_meta_path),
    }


def _calibration_subjects(path: Path) -> list[dict[str, Any]]:
    rows = pq.read_table(path).to_pylist()
    baseline = {}
    for row in rows:
        if row["experiment_render_variant"] == "v3_base":
            baseline[row["benchmark_row_id"]] = {
                "subject_id": row["benchmark_row_id"],
                "cohort": "calibration_" + row["derived_task"],
                "evidence_tier": row["evidence_tier"],
                "normalized_board_id": row["normalized_board_id"],
                "normalized_board_path": row["normalized_board_path"],
                "side": row["side"],
                "photo_path": row["photo_path"],
                "photo_file_location_id": row["photo_file_location_id"],
                "source_snapshot_id": row["source_snapshot_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row["path_bytes_b64"],
                "catalog_size_bytes": row["catalog_size_bytes"],
                "catalog_mtime_ns": row["catalog_mtime_ns"],
                "catalog_content_sha256": row["catalog_content_sha256"],
                "legacy_h_raw_json": row["legacy_h_raw_json"],
                "legacy_score": row["legacy_score"],
                "review_label": row["review_label"],
                "reviewed_task": row["derived_task"],
            }
    return list(baseline.values())


def _negative_subjects(path: Path) -> list[dict[str, Any]]:
    output = []
    for row in pq.read_table(path).to_pylist():
        output.append(
            {
                "subject_id": row["benchmark_row_id"],
                "cohort": "negative_exact_side_revision",
                "evidence_tier": row["evidence_tier"],
                "normalized_board_id": row["normalized_board_id"],
                "normalized_board_path": row["normalized_board_path"],
                "side": row["side"],
                "photo_path": row["photo_path"],
                "photo_file_location_id": row["photo_file_location_id"],
                "source_snapshot_id": row["source_snapshot_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row["path_bytes_b64"],
                "catalog_size_bytes": row["catalog_size_bytes"],
                "catalog_mtime_ns": row["catalog_mtime_ns"],
                "catalog_content_sha256": row["catalog_content_sha256"],
                "legacy_h_raw_json": "",
                "legacy_score": row["legacy_score"],
                "review_label": row["review_label"],
                "reviewed_task": row["derived_task"],
            }
        )
    return output


def _unlabeled_subjects(
    *, pairs_path: Path, selections_path: Path, sample_count: int
) -> list[dict[str, Any]]:
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    selections = [
        row
        for row in pq.read_table(selections_path).to_pylist()
        if row["selection_status"] == "accepted"
    ]
    feedback = [row for row in selections if row["board_side_group_id"] in FEEDBACK_GROUPS]
    remainder = sorted(
        [row for row in selections if row["board_side_group_id"] not in FEEDBACK_GROUPS],
        key=lambda row: _order(row["pair_id"]),
    )[:sample_count]
    output = []
    for selection in feedback + remainder:
        row = pairs[selection["pair_id"]]
        output.append(
            {
                "subject_id": "unlabeled:" + row["pair_id"],
                "cohort": "unlabeled_accepted_feedback"
                if row["board_side_group_id"] in FEEDBACK_GROUPS
                else "unlabeled_accepted_sample",
                "evidence_tier": "unlabeled_proposal",
                "normalized_board_id": row["normalized_board_id"],
                "normalized_board_path": row["normalized_board_path"],
                "side": row["side"],
                "photo_path": row["photo_path"],
                "photo_file_location_id": row["photo_file_location_id"],
                "source_snapshot_id": row["source_snapshot_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row["path_bytes_b64"],
                "catalog_size_bytes": row["catalog_size_bytes"],
                "catalog_mtime_ns": row["catalog_mtime_ns"],
                "catalog_content_sha256": row["catalog_content_sha256"],
                "legacy_h_raw_json": "",
                "legacy_score": None,
                "review_label": "",
                "reviewed_task": "unlabeled_proposal",
            }
        )
    return output


def build(
    *,
    calibration_cohort_path: Path,
    negative_cohort_path: Path | None,
    unlabeled_pairs_path: Path,
    unlabeled_selections_path: Path,
    renders_path: Path,
    kicad_cli: Path,
    output_dir: Path,
    resume_staging: Path | None = None,
    unlabeled_sample_count: int = 48,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    subjects = _calibration_subjects(calibration_cohort_path) + _unlabeled_subjects(
        pairs_path=unlabeled_pairs_path,
        selections_path=unlabeled_selections_path,
        sample_count=unlabeled_sample_count,
    )
    if negative_cohort_path is not None:
        subjects.extend(_negative_subjects(negative_cohort_path))
    render_rows = {
        (row["normalized_board_id"], row["side"], row["render_variant"]): row
        for row in pq.read_table(renders_path).to_pylist()
        if row["success"]
    }
    stage = resume_staging or output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True, exist_ok=resume_staging is not None)
    final_render_root = output_dir / "renders"
    stage_render_root = stage / "renders"
    derived: dict[tuple[str, str], dict[str, Any] | None] = {}
    derived_records: list[dict[str, Any]] = []
    derivation_failures: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for subject in sorted(subjects, key=lambda row: row["subject_id"]):
        board_side = (subject["normalized_board_id"], subject["side"])
        baseline = render_rows.get((*board_side, "v3_base"))
        if baseline is None:
            continue
        if board_side not in derived:
            board_id, side = board_side
            destinations_stage = {
                variant: stage_render_root / board_id / f"{board_id}_{side}_{variant}.png"
                for variant in DERIVED_VARIANTS
            }
            try:
                if all(path.is_file() for path in destinations_stage.values()):
                    evidence = _existing_derived_evidence(
                        board_path=Path(subject["normalized_board_path"]),
                        baseline_path=Path(baseline["render_path"]),
                        baseline_meta_path=Path(baseline["render_meta_path"]),
                        destinations=destinations_stage,
                    )
                else:
                    evidence = _derive_variants(
                        board_path=Path(subject["normalized_board_path"]),
                        baseline_path=Path(baseline["render_path"]),
                        baseline_meta_path=Path(baseline["render_meta_path"]),
                        kicad_cli=kicad_cli,
                        destinations=destinations_stage,
                    )
                derived[board_side] = evidence
                for variant in DERIVED_VARIANTS:
                    final_path = final_render_root / board_id / f"{board_id}_{side}_{variant}.png"
                    derived_records.append(
                        {
                            "normalized_board_id": board_id,
                            "side": side,
                            "recipe_variant": variant,
                            "render_path": str(final_path),
                            "render_sha256": sha256_file(destinations_stage[variant]),
                            **evidence,
                        }
                    )
            except Exception as exc:
                derived[board_side] = None
                derivation_failures.append(
                    {
                        "normalized_board_id": board_id,
                        "side": side,
                        "normalized_board_path": subject["normalized_board_path"],
                        "error_type": exc.__class__.__name__,
                        "error_message": str(exc)[:2000],
                    }
                )
        variants: list[tuple[str, str, str]] = []
        if derived[board_side] is not None:
            for variant in DERIVED_VARIANTS:
                final_path = (
                    final_render_root
                    / subject["normalized_board_id"]
                    / (f"{subject['normalized_board_id']}_{subject['side']}_{variant}.png")
                )
                staged_path = stage / final_path.relative_to(output_dir)
                variants.append((variant, str(final_path), sha256_file(staged_path)))
        for variant in EXISTING_VARIANTS:
            existing = render_rows.get((*board_side, variant))
            if existing is not None:
                variants.append((variant, existing["render_path"], existing["render_sha256"]))
        for variant, render_path, render_sha256 in variants:
            pair_id = (
                "recipe_pair_"
                + hashlib.sha256(f"{subject['subject_id']}\0{variant}".encode()).hexdigest()[:24]
            )
            pair_rows.append(
                {
                    "pair_id": pair_id,
                    "reference_subject_id": subject["subject_id"],
                    "recipe_variant": variant,
                    "cohort": subject["cohort"],
                    "evidence_tier": subject["evidence_tier"],
                    "board_group_id": subject["normalized_board_id"],
                    "board_side_group_id": f"{subject['normalized_board_id']}:{subject['side']}",
                    "normalized_board_id": subject["normalized_board_id"],
                    "normalized_board_path": subject["normalized_board_path"],
                    "side": subject["side"],
                    "render_path": render_path,
                    "render_sha256": render_sha256,
                    "photo_path": subject["photo_path"],
                    "photo_file_location_id": subject["photo_file_location_id"],
                    "source_snapshot_id": subject["source_snapshot_id"],
                    "logical_root_id": subject["logical_root_id"],
                    "relative_path": subject["relative_path"],
                    "path_bytes_b64": subject["path_bytes_b64"],
                    "catalog_size_bytes": subject["catalog_size_bytes"],
                    "catalog_mtime_ns": subject["catalog_mtime_ns"],
                    "catalog_content_sha256": subject["catalog_content_sha256"],
                    "legacy_h_raw_json": subject["legacy_h_raw_json"],
                    "legacy_accepted_target": subject["cohort"].startswith("calibration_anchor"),
                    "legacy_score": subject["legacy_score"],
                    "legacy_score_tier": subject["evidence_tier"],
                    "reviewed_task": subject["reviewed_task"],
                    "review_label": subject["review_label"],
                }
            )
    pair_rows.sort(key=lambda row: row["pair_id"])
    derived_records.sort(
        key=lambda row: (row["normalized_board_id"], row["side"], row["recipe_variant"])
    )
    pairs_output = stage / "pairs.parquet"
    renders_output = stage / "derived_renders.parquet"
    failures_output = stage / "derivation_failures.parquet"
    pq.write_table(pa.Table.from_pylist(pair_rows), pairs_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(derived_records), renders_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(derivation_failures), failures_output, compression="zstd")
    summary = {
        "schema_version": "render-recipe-benchmark/v1",
        "subjects": len({row["reference_subject_id"] for row in pair_rows}),
        "pairs": len(pair_rows),
        "derived_board_sides": sum(value is not None for value in derived.values()),
        "derivation_failed_board_sides": len(derivation_failures),
        "pairs_by_variant": {
            variant: sum(row["recipe_variant"] == variant for row in pair_rows)
            for variant in DERIVED_VARIANTS + EXISTING_VARIANTS
        },
        "pairs_by_cohort": {
            cohort: sum(row["cohort"] == cohort for row in pair_rows)
            for cohort in sorted({row["cohort"] for row in pair_rows})
        },
        "kicad_cli": str(kicad_cli),
        "kicad_version": subprocess.check_output([str(kicad_cli), "--version"], text=True).strip(),
        "inputs": {
            "calibration_cohort_sha256": sha256_file(calibration_cohort_path),
            "negative_cohort_sha256": sha256_file(negative_cohort_path)
            if negative_cohort_path is not None
            else None,
            "unlabeled_pairs_sha256": sha256_file(unlabeled_pairs_path),
            "unlabeled_selections_sha256": sha256_file(unlabeled_selections_path),
            "renders_sha256": sha256_file(renders_path),
        },
        "source_writes": False,
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_output = stage / "summary.json"
    summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    success = {
        "schema_version": "render-recipe-benchmark-success/v1",
        "pairs_sha256": sha256_file(pairs_output),
        "derived_renders_sha256": sha256_file(renders_output),
        "derivation_failures_sha256": sha256_file(failures_output),
        "summary_sha256": sha256_file(summary_output),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-cohort", type=Path, required=True)
    parser.add_argument("--negative-cohort", type=Path)
    parser.add_argument("--unlabeled-pairs", type=Path, required=True)
    parser.add_argument("--unlabeled-selections", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--kicad-cli", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-staging", type=Path)
    parser.add_argument("--unlabeled-sample-count", type=int, default=48)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                calibration_cohort_path=args.calibration_cohort,
                negative_cohort_path=args.negative_cohort,
                unlabeled_pairs_path=args.unlabeled_pairs,
                unlabeled_selections_path=args.unlabeled_selections,
                renders_path=args.renders,
                kicad_cli=args.kicad_cli,
                output_dir=args.output_dir,
                resume_staging=args.resume_staging,
                unlabeled_sample_count=args.unlabeled_sample_count,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
