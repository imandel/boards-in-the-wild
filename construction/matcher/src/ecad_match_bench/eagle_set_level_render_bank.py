"""Add the corrected clean Eagle B-side render to a frozen set-level manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.eagle_render_recipe import EAGLE_VARIANTS, _derive_board

SELECTED_VARIANT = "v3_eagle_mask_silk_edge_native"
IMPLEMENTATION_VERSION = "eagle-set-level-clean-back-render/v2"


def build(
    *,
    pairs_path: Path,
    renders_path: Path,
    kicad_cli: Path,
    output_dir: Path,
    resume_staging: Path | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    source_pairs = [
        row
        for row in pq.read_table(pairs_path).to_pylist()
        if row["canonical_format"] == "eagle_brd" and row["side"] == "B"
    ]
    side_examples = {}
    for row in source_pairs:
        side_examples.setdefault((row["normalized_board_id"], row["side"]), row)
    baselines = {
        (row["normalized_board_id"], row["side"]): row
        for row in pq.read_table(renders_path).to_pylist()
        if row["success"] and row["render_variant"] == "v3_base"
    }
    stage = resume_staging or output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True, exist_ok=resume_staging is not None)
    stage_render_root = stage / "renders"
    final_render_root = output_dir / "renders"
    derived = {}
    failures = []
    for key, row in sorted(side_examples.items()):
        board_id, side = key
        baseline = baselines[key]
        staged_path = stage_render_root / board_id / f"{board_id}_{side}_{SELECTED_VARIANT}.png"
        final_path = final_render_root / board_id / f"{board_id}_{side}_{SELECTED_VARIANT}.png"
        try:
            if staged_path.is_file():
                image = cv2.imread(str(staged_path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError("existing clean Eagle render checkpoint decode failed")
                evidence = {
                    "board_sha256": sha256_file(Path(row["normalized_board_path"])),
                    "conversion_evidence": {},
                    "back_view_horizontal_flip": True,
                }
            else:
                with tempfile.TemporaryDirectory() as temporary_directory:
                    temporary = Path(temporary_directory)
                    destinations = {
                        variant: staged_path
                        if variant == SELECTED_VARIANT
                        else temporary / f"{variant}.png"
                        for variant in EAGLE_VARIANTS
                    }
                    evidence = _derive_board(
                        board_path=Path(row["normalized_board_path"]),
                        side_inputs={
                            side: (
                                Path(baseline["render_path"]),
                                Path(baseline["render_meta_path"]),
                                destinations,
                            )
                        },
                        kicad_cli=kicad_cli,
                    )
            image = cv2.imread(str(staged_path), cv2.IMREAD_GRAYSCALE)
            render_sha256 = sha256_file(staged_path)
            derived[key] = {
                "normalized_board_id": board_id,
                "side": side,
                "recipe_variant": SELECTED_VARIANT,
                "render_path": str(final_path),
                "render_sha256": render_sha256,
                "nonzero_pixels": int(np.count_nonzero(image)),
                "board_sha256": evidence["board_sha256"],
                "baseline_sha256": sha256_file(Path(baseline["render_path"])),
                "baseline_meta_sha256": sha256_file(Path(baseline["render_meta_path"])),
                "back_view_horizontal_flip": evidence["back_view_horizontal_flip"],
                "conversion_evidence_json": json.dumps(
                    evidence["conversion_evidence"], sort_keys=True
                ),
            }
        except Exception as exc:
            failures.append(
                {
                    "normalized_board_id": board_id,
                    "side": side,
                    "normalized_board_path": row["normalized_board_path"],
                    "error_type": exc.__class__.__name__,
                    "error_message": str(exc)[:2000],
                }
            )
    pair_rows = []
    for row in source_pairs:
        key = (row["normalized_board_id"], row["side"])
        render = derived.get(key)
        if render is None:
            continue
        pair_rows.append(
            {
                **row,
                "source_pair_id": row["pair_id"],
                "pair_id": "eagle_clean_pair_"
                + hashlib.sha256(
                    f"{IMPLEMENTATION_VERSION}\0{row['pair_id']}".encode()
                ).hexdigest()[:24],
                "source_render_variant": row["render_variant"],
                "render_variant": SELECTED_VARIANT,
                "render_path": render["render_path"],
                "render_sha256": render["render_sha256"],
                "render_origin": "corrected_eagle_back_view_clean_recipe",
            }
        )
    pair_rows.sort(key=lambda row: row["pair_id"])
    derived_rows = sorted(derived.values(), key=lambda row: row["normalized_board_id"])
    failures.sort(key=lambda row: row["normalized_board_id"])
    pairs_output = stage / "pairs.parquet"
    renders_output = stage / "derived_renders.parquet"
    failures_output = stage / "render_failures.parquet"
    pq.write_table(pa.Table.from_pylist(pair_rows), pairs_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(derived_rows), renders_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(failures), failures_output, compression="zstd")
    summary = {
        "schema_version": "eagle-set-level-clean-back-render/v2",
        "implementation_version": IMPLEMENTATION_VERSION,
        "board_sides": len(side_examples),
        "pairs": len(pair_rows),
        "derived_board_sides": len(derived),
        "render_failures": len(failures),
        "selected_variant": SELECTED_VARIANT,
        "back_view_horizontal_flip": True,
        "inputs": {
            "pairs_sha256": sha256_file(pairs_path),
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
        "schema_version": "eagle-set-level-clean-back-render-success/v2",
        "pairs_sha256": sha256_file(pairs_output),
        "derived_renders_sha256": sha256_file(renders_output),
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
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--kicad-cli", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-staging", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                pairs_path=args.pairs,
                renders_path=args.renders,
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
