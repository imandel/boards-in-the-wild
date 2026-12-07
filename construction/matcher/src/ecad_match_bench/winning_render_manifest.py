"""Apply format-specific winning render recipes to a frozen set-level manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.render_recipe_benchmark import _aligned_layer_mask, _layer_svg

KICAD_WINNER = "v3_mask_silk_edge_native"
EAGLE_WINNER = "v3_base"


def _derive_kicad_winner(
    *, board_path: Path, baseline_meta_path: Path, kicad_cli: Path, destination: Path
) -> dict[str, Any]:
    render_meta = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary = Path(temporary_directory)
        edge_svg = temporary / "edge.svg"
        mask_silk_svg = temporary / "mask_silk.svg"
        side = "B" if render_meta["projection"]["back"] else "F"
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
        edge = _aligned_layer_mask(edge_svg, render_meta)
        mask_silk = _aligned_layer_mask(mask_silk_svg, render_meta)
    image = np.maximum(mask_silk, edge)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image):
        raise ValueError("failed to write KiCad winning render")
    return {
        "board_sha256": sha256_file(board_path),
        "baseline_meta_sha256": sha256_file(baseline_meta_path),
        "edge_nonzero_pixels": int(np.count_nonzero(edge)),
        "render_nonzero_pixels": int(np.count_nonzero(image)),
    }


def build(
    *,
    pairs_path: Path,
    input_files_path: Path,
    renders_path: Path,
    existing_derived_paths: list[Path],
    kicad_cli: Path,
    output_dir: Path,
    resume_staging: Path | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    source_pairs = pq.read_table(pairs_path).to_pylist()
    render_rows = {
        (row["normalized_board_id"], row["side"]): row
        for row in pq.read_table(renders_path).to_pylist()
        if row["success"] and row["render_variant"] == "v3_base"
    }
    reusable = {}
    for path in existing_derived_paths:
        for row in pq.read_table(path).to_pylist():
            if row["recipe_variant"] == KICAD_WINNER:
                reusable[(row["normalized_board_id"], row["side"])] = row
    stage = resume_staging or output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True, exist_ok=resume_staging is not None)
    final_render_root = output_dir / "renders"
    stage_render_root = stage / "renders"
    side_rows = {}
    for row in source_pairs:
        side_rows.setdefault((row["normalized_board_id"], row["side"]), row)
    selected_renders = {}
    derived_rows = []
    failures = []
    for (board_id, side), row in sorted(side_rows.items()):
        if row["canonical_format"] == "eagle_brd":
            selected_renders[(board_id, side)] = {
                "recipe_variant": EAGLE_WINNER,
                "render_path": row["render_path"],
                "render_sha256": row["render_sha256"],
                "render_origin": "frozen_manifest_baseline",
            }
            continue
        existing = reusable.get((board_id, side))
        if existing is not None:
            path = Path(existing["render_path"])
            if sha256_file(path) != existing["render_sha256"]:
                raise ValueError(f"reusable render hash mismatch: {path}")
            selected_renders[(board_id, side)] = {
                "recipe_variant": KICAD_WINNER,
                "render_path": str(path),
                "render_sha256": existing["render_sha256"],
                "render_origin": "reused_checksummed_recipe_artifact",
            }
            continue
        baseline = render_rows[(board_id, side)]
        staged_path = stage_render_root / board_id / f"{board_id}_{side}_{KICAD_WINNER}.png"
        final_path = final_render_root / board_id / f"{board_id}_{side}_{KICAD_WINNER}.png"
        try:
            if staged_path.is_file():
                image = cv2.imread(str(staged_path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError("existing winning-render checkpoint decode failed")
                evidence = {
                    "board_sha256": sha256_file(Path(row["normalized_board_path"])),
                    "baseline_meta_sha256": sha256_file(Path(baseline["render_meta_path"])),
                    "edge_nonzero_pixels": None,
                    "render_nonzero_pixels": int(np.count_nonzero(image)),
                }
            else:
                evidence = _derive_kicad_winner(
                    board_path=Path(row["normalized_board_path"]),
                    baseline_meta_path=Path(baseline["render_meta_path"]),
                    kicad_cli=kicad_cli,
                    destination=staged_path,
                )
            render_sha256 = sha256_file(staged_path)
            selected_renders[(board_id, side)] = {
                "recipe_variant": KICAD_WINNER,
                "render_path": str(final_path),
                "render_sha256": render_sha256,
                "render_origin": "derived_for_frozen_overlap",
            }
            derived_rows.append(
                {
                    "normalized_board_id": board_id,
                    "side": side,
                    "recipe_variant": KICAD_WINNER,
                    "render_path": str(final_path),
                    "render_sha256": render_sha256,
                    **evidence,
                }
            )
        except Exception as exc:
            selected_renders[(board_id, side)] = {
                "recipe_variant": "v3_base_fallback_after_recipe_failure",
                "render_path": row["render_path"],
                "render_sha256": row["render_sha256"],
                "render_origin": "explicit_baseline_fallback",
            }
            failures.append(
                {
                    "normalized_board_id": board_id,
                    "side": side,
                    "normalized_board_path": row["normalized_board_path"],
                    "error_type": exc.__class__.__name__,
                    "error_message": str(exc)[:2000],
                }
            )
    output_pairs = []
    for row in source_pairs:
        selected = selected_renders[(row["normalized_board_id"], row["side"])]
        output_pairs.append(
            {
                **row,
                "source_pair_id": row["pair_id"],
                "pair_id": "winning_recipe_pair_"
                + hashlib.sha256(
                    f"{row['pair_id']}\0{selected['recipe_variant']}".encode()
                ).hexdigest()[:24],
                "source_render_variant": row["render_variant"],
                "render_variant": selected["recipe_variant"],
                "render_path": selected["render_path"],
                "render_sha256": selected["render_sha256"],
                "render_origin": selected["render_origin"],
            }
        )
    output_pairs.sort(key=lambda row: row["pair_id"])
    derived_rows.sort(key=lambda row: (row["normalized_board_id"], row["side"]))
    failures.sort(key=lambda row: (row["normalized_board_id"], row["side"]))
    pairs_output = stage / "pairs.parquet"
    files_output = stage / "input_files.parquet"
    derived_output = stage / "derived_renders.parquet"
    failures_output = stage / "render_failures.parquet"
    pq.write_table(pa.Table.from_pylist(output_pairs), pairs_output, compression="zstd")
    pq.write_table(pq.read_table(input_files_path), files_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(derived_rows), derived_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(failures), failures_output, compression="zstd")
    summary = {
        "schema_version": "set-level-winning-render-manifest/v1",
        "boards": len({row["board_group_id"] for row in output_pairs}),
        "board_sides": len(side_rows),
        "pairs": len(output_pairs),
        "legacy_targets": sum(row["legacy_accepted_target"] for row in output_pairs),
        "selected_recipes_by_side": dict(
            sorted(Counter(value["recipe_variant"] for value in selected_renders.values()).items())
        ),
        "render_origins_by_side": dict(
            sorted(Counter(value["render_origin"] for value in selected_renders.values()).items())
        ),
        "render_failures": len(failures),
        "kicad_version": subprocess.check_output([str(kicad_cli), "--version"], text=True).strip(),
        "inputs": {
            "pairs_sha256": sha256_file(pairs_path),
            "input_files_sha256": sha256_file(input_files_path),
            "renders_sha256": sha256_file(renders_path),
            "existing_derived_sha256": [sha256_file(path) for path in existing_derived_paths],
        },
        "eagle_recipe_decision": "v3_base retained after native Eagle edge equivalents underperformed held-out baseline",
        "source_writes": False,
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_output = stage / "summary.json"
    summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    success = {
        "schema_version": "set-level-winning-render-manifest-success/v1",
        "pairs_sha256": sha256_file(pairs_output),
        "input_files_sha256": sha256_file(files_output),
        "derived_renders_sha256": sha256_file(derived_output),
        "render_failures_sha256": sha256_file(failures_output),
        "summary_sha256": sha256_file(summary_output),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--input-files", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--existing-derived", type=Path, action="append", default=[])
    parser.add_argument("--kicad-cli", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-staging", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                pairs_path=args.pairs,
                input_files_path=args.input_files,
                renders_path=args.renders,
                existing_derived_paths=args.existing_derived,
                kicad_cli=args.kicad_cli,
                output_dir=args.output_dir,
                resume_staging=args.resume_staging,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
