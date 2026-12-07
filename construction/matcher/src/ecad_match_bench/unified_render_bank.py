"""Plan, execute, and merge a corpus-level registration render bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import cairosvg
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

PLAN_VERSION = "unified-registration-render-plan/v1"
WORKER_VERSION = "unified-registration-render-worker/v2"
MERGE_VERSION = "unified-registration-render-bank/v1"
CANVAS_SIZE = 1200
CONTENT_SIZE = 1120


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _completed(output_dir: Path, fingerprint: str, artifacts: tuple[tuple[str, str], ...]) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    summary_path = output_dir / "summary.json"
    if not success_path.is_file() or not summary_path.is_file():
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if sha256_file(summary_path) != success["summary_sha256"]:
        raise ValueError(f"summary checksum mismatch: {output_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("request_fingerprint") != fingerprint:
        raise FileExistsError(f"completed output has different inputs: {output_dir}")
    for name, key in artifacts:
        if sha256_file(output_dir / name) != success[key]:
            raise ValueError(f"artifact checksum mismatch: {output_dir / name}")
    return success


def plan(*, subjects_path: Path, shard_count: int, output_dir: Path) -> dict[str, Any]:
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    request = {
        "version": PLAN_VERSION,
        "subjects_sha256": sha256_file(subjects_path),
        "shard_count": shard_count,
    }
    fingerprint = _fingerprint(request)
    if output_dir.exists():
        return _completed(
            output_dir,
            fingerprint,
            (("work_items.parquet", "work_items_sha256"),),
        )
    work = []
    for row in pq.read_table(subjects_path).to_pylist():
        if not row["registration_render_eligible"]:
            continue
        subject_id = str(row["normalized_subject_id"])
        work.append(
            {
                "work_item_id": "render_work_"
                + hashlib.sha256(f"{PLAN_VERSION}\0{subject_id}".encode()).hexdigest()[:24],
                "shard_index": int(hashlib.sha256(subject_id.encode()).hexdigest()[:16], 16)
                % shard_count,
                "normalized_subject_id": subject_id,
                "normalized_object_id": str(row["normalized_object_id"]),
                "normalized_sha256": str(row["normalized_sha256"]),
                "side": str(row["side"]),
                "normalized_path_runtime": str(row["normalized_path_runtime"]),
                "normalized_input_suffix": str(row["normalized_input_suffix"]),
                "render_policy": str(row["registration_render_policy"]),
                "outline_status": str(row["outline_status"]),
                "region_status": str(row["region_status"]),
            }
        )
    work.sort(key=lambda row: row["work_item_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    work_path = stage / "work_items.parquet"
    pq.write_table(pa.Table.from_pylist(work), work_path, compression="zstd")
    counts = Counter(int(row["shard_index"]) for row in work)
    summary = {
        "schema_version": PLAN_VERSION,
        "work_items": len(work),
        "objects": len({row["normalized_object_id"] for row in work}),
        "shard_count": shard_count,
        "shard_size_min": min(counts.values(), default=0),
        "shard_size_max": max(counts.values(), default=0),
        "render_policy_counts": dict(sorted(Counter(row["render_policy"] for row in work).items())),
        "request_fingerprint": fingerprint,
        "inputs": request,
    }
    summary_path = stage / "summary.json"
    _write_json(summary_path, summary)
    success = {
        "schema_version": "unified-registration-render-plan-success/v1",
        "work_items_sha256": sha256_file(work_path),
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def _export_svg(*, board: Path, layers: str, destination: Path, kicad_cli: Path) -> None:
    subprocess.run(
        [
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
            str(destination),
            str(board),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )


def _svg_metadata(svg: bytes) -> dict[str, Any]:
    root = ET.fromstring(svg)
    viewbox = root.attrib.get("viewBox", "")
    return {
        "svg_viewbox": viewbox,
        "svg_width": root.attrib.get("width", ""),
        "svg_height": root.attrib.get("height", ""),
    }


def _rasterize_boardfit(svg: bytes, *, side: str) -> tuple[np.ndarray, dict[str, Any]]:
    png = cairosvg.svg2png(
        bytestring=svg,
        output_width=1600,
        output_height=1600,
        background_color="white",
    )
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("SVG rasterization decode failed")
    feature = 255 - image
    ys, xs = np.nonzero(feature > 2)
    if len(xs) < 32:
        raise ValueError("render has insufficient nonzero feature pixels")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = feature[y0:y1, x0:x1]
    scale = CONTENT_SIZE / max(crop.shape)
    width = max(1, round(crop.shape[1] * scale))
    height = max(1, round(crop.shape[0] * scale))
    resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    output = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    pad_x = (CANVAS_SIZE - width) // 2
    pad_y = (CANVAS_SIZE - height) // 2
    output[pad_y : pad_y + height, pad_x : pad_x + width] = resized
    flip_x = side == "B"
    if flip_x:
        output = cv2.flip(output, 1)
    meta = {
        **_svg_metadata(svg),
        "source_raster_size": [1600, 1600],
        "content_crop_xywh": [x0, y0, x1 - x0, y1 - y0],
        "resize_scale": scale,
        "resized_size": [width, height],
        "pad_xy": [pad_x, pad_y],
        "canvas_size": CANVAS_SIZE,
        "flip_x": flip_x,
        "nonzero_pixels": int(np.count_nonzero(output)),
    }
    return output, meta


def _derive(item: dict[str, Any], *, kicad_cli: Path, png_path: Path, meta_path: Path) -> dict[str, Any]:
    board = Path(item["normalized_path_runtime"])
    observed = os.lstat(board)
    if not stat.S_ISREG(observed.st_mode):
        raise ValueError("normalized input is not a regular file")
    board_sha = sha256_file(board)
    if board_sha != item["normalized_sha256"]:
        raise ValueError("normalized input SHA-256 mismatch")
    side = str(item["side"])
    policy = str(item["render_policy"])
    layers = (
        f"Edge.Cuts,{side}.Mask,{side}.SilkS"
        if policy == "mask_silk_edge_boardfit_v1"
        else f"{side}.Mask,{side}.SilkS"
        if policy == "mask_silk_region_boardfit_v1"
        else None
    )
    if layers is None:
        raise ValueError(f"unsupported render policy: {policy}")
    with tempfile.TemporaryDirectory() as temporary:
        temporary_path = Path(temporary)
        suffix = str(item.get("normalized_input_suffix") or ".kicad_pcb")
        staged_board = temporary_path / f"board{suffix}"
        staged_board.symlink_to(board)
        svg_path = temporary_path / "render.svg"
        _export_svg(
            board=staged_board, layers=layers, destination=svg_path, kicad_cli=kicad_cli
        )
        svg = svg_path.read_bytes()
    image, geometry = _rasterize_boardfit(svg, side=side)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(png_path), image):
        raise ValueError("failed to write render PNG")
    metadata = {
        "schema_version": "unified-registration-render-metadata/v1",
        "normalized_subject_id": item["normalized_subject_id"],
        "normalized_sha256": board_sha,
        "side": side,
        "render_policy": policy,
        "layers": layers,
        "svg_sha256": hashlib.sha256(svg).hexdigest(),
        **geometry,
    }
    _write_json(meta_path, metadata)
    return metadata


def run_shard(
    *,
    plan_dir: Path,
    shard_index: int,
    kicad_cli: Path,
    output_dir: Path,
) -> dict[str, Any]:
    plan_success = json.loads((plan_dir / "success.json").read_text(encoding="utf-8"))
    work_path = plan_dir / "work_items.parquet"
    if sha256_file(work_path) != plan_success["work_items_sha256"]:
        raise ValueError("render plan checksum mismatch")
    plan_summary = json.loads((plan_dir / "summary.json").read_text(encoding="utf-8"))
    shard_count = int(plan_summary["shard_count"])
    if not 0 <= shard_index < shard_count:
        raise ValueError("shard index out of range")
    kicad_version = subprocess.check_output([str(kicad_cli), "--version"], text=True).strip()
    request = {
        "version": WORKER_VERSION,
        "plan_work_items_sha256": plan_success["work_items_sha256"],
        "shard_index": shard_index,
        "shard_count": shard_count,
        "kicad_version": kicad_version,
    }
    fingerprint = _fingerprint(request)
    if output_dir.exists():
        return _completed(
            output_dir,
            fingerprint,
            (("records.parquet", "records_sha256"), ("failures.parquet", "failures_sha256")),
        )
    items = [
        row
        for row in pq.read_table(work_path).to_pylist()
        if int(row["shard_index"]) == shard_index
    ]
    stage = output_dir.with_name(f"{output_dir.name}.staging")
    stage.mkdir(parents=True, exist_ok=True)
    final_render_root = output_dir / "renders"
    records = []
    failures = []
    started = time.monotonic()
    for index, item in enumerate(items, 1):
        name = str(item["normalized_subject_id"]).replace(":", "_")
        staged_png = stage / "renders" / f"{name}.png"
        staged_meta = stage / "renders" / f"{name}.json"
        final_png = final_render_root / f"{name}.png"
        final_meta = final_render_root / f"{name}.json"
        try:
            if staged_png.is_file() and staged_meta.is_file():
                metadata = json.loads(staged_meta.read_text(encoding="utf-8"))
                image = cv2.imread(str(staged_png), cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape != (CANVAS_SIZE, CANVAS_SIZE):
                    raise ValueError("render checkpoint is invalid")
            else:
                metadata = _derive(
                    item,
                    kicad_cli=kicad_cli,
                    png_path=staged_png,
                    meta_path=staged_meta,
                )
            records.append(
                {
                    **item,
                    "status": "succeeded",
                    "reason_code": "render_succeeded",
                    "render_path": str(final_png),
                    "render_sha256": sha256_file(staged_png),
                    "render_meta_path": str(final_meta),
                    "render_meta_sha256": sha256_file(staged_meta),
                    "nonzero_pixels": int(metadata["nonzero_pixels"]),
                }
            )
        except Exception as exc:
            failures.append(
                {
                    **item,
                    "status": "failed",
                    "reason_code": f"render_{exc.__class__.__name__}",
                    "error_type": exc.__class__.__name__,
                    "error_message": str(exc)[:2000],
                }
            )
        if index % 25 == 0 or index == len(items):
            _write_json(
                stage / "progress.json",
                {
                    "completed": index,
                    "total": len(items),
                    "succeeded": len(records),
                    "failed": len(failures),
                    "elapsed_seconds": time.monotonic() - started,
                },
            )
    records.sort(key=lambda row: row["work_item_id"])
    failures.sort(key=lambda row: row["work_item_id"])
    records_path = stage / "records.parquet"
    failures_path = stage / "failures.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    if failures:
        pq.write_table(pa.Table.from_pylist(failures), failures_path, compression="zstd")
    else:
        pq.write_table(
            pa.table(
                {
                    "work_item_id": pa.array([], type=pa.string()),
                    "status": pa.array([], type=pa.string()),
                    "reason_code": pa.array([], type=pa.string()),
                    "error_type": pa.array([], type=pa.string()),
                    "error_message": pa.array([], type=pa.string()),
                }
            ),
            failures_path,
            compression="zstd",
        )
    summary = {
        "schema_version": WORKER_VERSION,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "planned": len(items),
        "succeeded": len(records),
        "failed": len(failures),
        "kicad_version": kicad_version,
        "request_fingerprint": fingerprint,
        "inputs": request,
        "runtime_seconds": time.monotonic() - started,
        "source_writes": False,
    }
    summary_path = stage / "summary.json"
    _write_json(summary_path, summary)
    success = {
        "schema_version": "unified-registration-render-worker-success/v1",
        "records_sha256": sha256_file(records_path),
        "failures_sha256": sha256_file(failures_path),
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def merge(*, plan_dir: Path, shards_root: Path, output_dir: Path) -> dict[str, Any]:
    plan_success = json.loads((plan_dir / "success.json").read_text(encoding="utf-8"))
    work_path = plan_dir / "work_items.parquet"
    if sha256_file(work_path) != plan_success["work_items_sha256"]:
        raise ValueError("render plan checksum mismatch")
    plan_summary = json.loads((plan_dir / "summary.json").read_text(encoding="utf-8"))
    shard_count = int(plan_summary["shard_count"])
    shard_inputs = []
    records = []
    failures = []
    for index in range(shard_count):
        shard = shards_root / f"shard_{index:04d}"
        success_path = shard / "success.json"
        if not success_path.is_file():
            raise ValueError(f"missing completed render shard: {index}")
        success = json.loads(success_path.read_text(encoding="utf-8"))
        for name, key in (("records.parquet", "records_sha256"), ("failures.parquet", "failures_sha256")):
            if sha256_file(shard / name) != success[key]:
                raise ValueError(f"render shard checksum mismatch: {shard / name}")
        shard_inputs.append(sha256_file(success_path))
        records.extend(pq.read_table(shard / "records.parquet").to_pylist())
        failure_table = pq.read_table(shard / "failures.parquet")
        if "normalized_subject_id" in failure_table.schema.names:
            failures.extend(failure_table.to_pylist())
    request = {
        "version": MERGE_VERSION,
        "plan_work_items_sha256": plan_success["work_items_sha256"],
        "shard_success_sha256": shard_inputs,
    }
    fingerprint = _fingerprint(request)
    if output_dir.exists():
        return _completed(
            output_dir,
            fingerprint,
            (("renders.parquet", "renders_sha256"), ("failures.parquet", "failures_sha256")),
        )
    expected = {row["work_item_id"] for row in pq.read_table(work_path).to_pylist()}
    observed = {row["work_item_id"] for row in records} | {row["work_item_id"] for row in failures}
    if expected != observed or len(records) + len(failures) != len(expected):
        raise ValueError("render shard merge does not exactly cover the plan")
    records.sort(key=lambda row: row["normalized_subject_id"])
    failures.sort(key=lambda row: row["normalized_subject_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    renders_path = stage / "renders.parquet"
    failures_path = stage / "failures.parquet"
    pq.write_table(pa.Table.from_pylist(records), renders_path, compression="zstd")
    if failures:
        pq.write_table(pa.Table.from_pylist(failures), failures_path, compression="zstd")
    else:
        pq.write_table(pa.table({"normalized_subject_id": pa.array([], type=pa.string())}), failures_path)
    summary = {
        "schema_version": MERGE_VERSION,
        "planned": len(expected),
        "succeeded": len(records),
        "failed": len(failures),
        "render_policy_counts": dict(sorted(Counter(row["render_policy"] for row in records).items())),
        "failure_reason_counts": dict(sorted(Counter(row["reason_code"] for row in failures).items())),
        "request_fingerprint": fingerprint,
        "inputs": request,
        "source_writes": False,
    }
    summary_path = stage / "summary.json"
    _write_json(summary_path, summary)
    success = {
        "schema_version": "unified-registration-render-bank-success/v1",
        "renders_sha256": sha256_file(renders_path),
        "failures_sha256": sha256_file(failures_path),
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser("plan")
    plan_parser.add_argument("--subjects", type=Path, required=True)
    plan_parser.add_argument("--shard-count", type=int, default=128)
    plan_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser = sub.add_parser("run-shard")
    run_parser.add_argument("--plan-dir", type=Path, required=True)
    run_parser.add_argument("--shard-index", type=int, required=True)
    run_parser.add_argument("--kicad-cli", type=Path, required=True)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    merge_parser = sub.add_parser("merge")
    merge_parser.add_argument("--plan-dir", type=Path, required=True)
    merge_parser.add_argument("--shards-root", type=Path, required=True)
    merge_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        result = plan(
            subjects_path=args.subjects,
            shard_count=args.shard_count,
            output_dir=args.output_dir,
        )
    elif args.command == "run-shard":
        result = run_shard(
            plan_dir=args.plan_dir,
            shard_index=args.shard_index,
            kicad_cli=args.kicad_cli,
            output_dir=args.output_dir,
        )
    else:
        result = merge(
            plan_dir=args.plan_dir,
            shards_root=args.shards_root,
            output_dir=args.output_dir,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
