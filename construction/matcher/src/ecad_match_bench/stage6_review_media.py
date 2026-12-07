"""Materialize bounded Stage 6 review overlays from a frozen exact-file manifest."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import stat
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "stage6-relation-review-media/v1"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _request_fingerprint(inputs: dict[str, str], source_roots: dict[str, Path]) -> str:
    payload = json.dumps(
        {
            "implementation": VERSION,
            "inputs": inputs,
            "source_root_ids": sorted(source_roots),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    request_path = output_dir / "request.json"
    if not success_path.is_file() or not request_path.is_file():
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError(f"completed media has a different request fingerprint: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success.get("outputs", {}).items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"completed output checksum mismatch: {path}")
    for row in pq.read_table(output_dir / "media_manifest.parquet").to_pylist():
        path = output_dir / str(row["relative_path"])
        if not path.is_file() or sha256_file(path) != str(row["sha256"]):
            raise ValueError(f"completed media checksum mismatch: {path}")
    return success


def _safe_relative_bytes(row: dict[str, Any]) -> bytes:
    encoded = str(row.get("path_bytes_b64") or "")
    raw = base64.b64decode(encoded) if encoded else os.fsencode(str(row["relative_path"]))
    if raw.startswith(b"/") or b"\x00" in raw:
        raise ValueError(f"unsafe source relative path: {row['file_location_id']}")
    normalized = os.path.normpath(raw)
    if normalized in {b"", b"."} or normalized == b".." or normalized.startswith(b"../"):
        raise ValueError(f"source relative path escapes root: {row['file_location_id']}")
    return normalized


def _exact_source_path(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    root_id = str(row["logical_root_id"])
    root = roots.get(root_id)
    if root is None:
        raise ValueError(f"unregistered logical source root: {root_id}")
    raw_path = os.path.join(os.fsencode(root), _safe_relative_bytes(row))
    path = Path(os.fsdecode(raw_path))
    expected = str(row["absolute_path_runtime"])
    if os.fsencode(expected) != raw_path:
        raise ValueError(f"runtime path does not match frozen logical path: {row['file_location_id']}")
    return path


def _preflight_sources(
    manifest: list[dict[str, Any]], roots: dict[str, Path]
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    paths: dict[str, Path] = {}
    evidence = []
    for row in manifest:
        location = str(row["file_location_id"])
        path = _exact_source_path(row, roots)
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"manifested source is not a regular file: {location}")
        if observed.st_size != int(row["catalog_size_bytes"]):
            raise ValueError(f"source size drift: {location}")
        if observed.st_mtime_ns != int(row["catalog_mtime_ns"]):
            raise ValueError(f"source mtime drift: {location}")
        paths[location] = path
        evidence.append(
            {
                "file_location_id": location,
                "logical_root_id": str(row["logical_root_id"]),
                "relative_path": str(row["relative_path"]),
                "status": "catalog_stat_match",
                "observed_size_bytes": observed.st_size,
                "observed_mtime_ns": observed.st_mtime_ns,
            }
        )
    return paths, evidence


def _preflight_renders(rows: list[dict[str, Any]]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for row in rows:
        pair_id = str(row["pair_id"])
        path = Path(str(row["render_path"]))
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"review render is not regular: {pair_id}")
        if sha256_file(path) != str(row["render_sha256"]):
            raise ValueError(f"review render checksum mismatch: {pair_id}")
        result[pair_id] = path
    return result


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0], 1.0)
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _overlay(photo: np.ndarray, render: np.ndarray, homography_json: str) -> np.ndarray:
    if not homography_json:
        return photo.copy()
    try:
        homography = np.asarray(json.loads(homography_json), dtype=np.float64)
    except (json.JSONDecodeError, TypeError, ValueError):
        return photo.copy()
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        return photo.copy()
    gray = cv2.cvtColor(render, cv2.COLOR_BGR2GRAY)
    warped = cv2.warpPerspective(gray, homography, (photo.shape[1], photo.shape[0]))
    alpha = np.clip(warped.astype(np.float32) / 170.0, 0, 0.72)[..., None]
    magenta = np.zeros_like(photo, dtype=np.float32)
    magenta[:] = (230, 20, 235)
    return np.clip(photo * (1 - alpha) + magenta * alpha, 0, 255).astype(np.uint8)


def _put_line(image: np.ndarray, text: str, x: int, y: int, scale: float = 0.5) -> None:
    cv2.putText(
        image,
        text[:180],
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (28, 28, 28),
        1,
        cv2.LINE_AA,
    )


def _overview(row: dict[str, Any], photo: np.ndarray, render: np.ndarray) -> np.ndarray:
    panel_width = 640
    panel_height = 560
    header_height = 116
    render_panel = _fit(render, panel_width, panel_height)
    photo_panel = _fit(photo, panel_width, panel_height)
    overlay_panel = _fit(_overlay(photo, render, str(row["q75_homography_json"])), panel_width, panel_height)
    height = max(render_panel.shape[0], photo_panel.shape[0], overlay_panel.shape[0])
    sheet = np.full((header_height + height, panel_width * 3, 3), 255, dtype=np.uint8)
    for index, panel in enumerate((render_panel, photo_panel, overlay_panel)):
        x = index * panel_width + (panel_width - panel.shape[1]) // 2
        y = header_height + (height - panel.shape[0]) // 2
        sheet[y : y + panel.shape[0], x : x + panel.shape[1]] = panel
    _put_line(sheet, "CAD render", 12, 22, 0.58)
    _put_line(sheet, "Photo", panel_width + 12, 22, 0.58)
    _put_line(sheet, "Registration overlay (magenta)", panel_width * 2 + 12, 22, 0.58)
    _put_line(
        sheet,
        f"stratum={row['review_stratum']} status={row['selection_status']} route={row['predicted_route']} side={row['side']} format={row['canonical_format']}",
        12,
        52,
    )
    delta = row["loma_roma_corner_delta"]
    delta_text = "none" if delta is None else f"{100 * float(delta):.3f}%"
    _put_line(
        sheet,
        f"candidate_rank={row['candidate_rank']} batch={row['matcher_batch_index']} delta={delta_text} q75_inliers={row['q75_inlier_count']} loma_inliers={row['loma_inlier_count']} window={row['window_status']}",
        12,
        76,
    )
    evidence = (
        f"matcher_feed={row['matcher_feed_label'] or '-'} old_rank={row['matcher_feed_old_rank']} "
        f"calibration={','.join(row['calibration_labels']) or '-'} reason={row['joint_selection_reason']}"
    )
    _put_line(sheet, evidence, 12, 100)
    return sheet


def run(
    *,
    evaluation_dir: Path,
    source_roots: dict[str, Path],
    output_dir: Path,
) -> dict[str, Any]:
    review_plan_path = evaluation_dir / "relation_review_plan.parquet"
    input_manifest_path = evaluation_dir / "review_input_files.parquet"
    evaluation_success_path = evaluation_dir / "success.json"
    inputs = {
        "review_plan": sha256_file(review_plan_path),
        "input_manifest": sha256_file(input_manifest_path),
        "evaluation_success": sha256_file(evaluation_success_path),
    }
    fingerprint = _request_fingerprint(inputs, source_roots)
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    rows = pq.read_table(review_plan_path).to_pylist()
    manifest = pq.read_table(input_manifest_path).to_pylist()
    source_paths, preflight = _preflight_sources(manifest, source_roots)
    render_paths = _preflight_renders(rows)

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media_dir = stage / "media"
    media_dir.mkdir(parents=True)
    review_rows = []
    media_hashes = []
    for index, row in enumerate(rows, 1):
        photo = cv2.imread(
            str(source_paths[str(row["photo_file_location_id"])]), cv2.IMREAD_UNCHANGED
        )
        render = cv2.imread(str(render_paths[str(row["pair_id"])]), cv2.IMREAD_UNCHANGED)
        if photo is None:
            raise ValueError(f"could not decode manifested photo: {row['photo_file_location_id']}")
        if render is None:
            raise ValueError(f"could not decode review render: {row['pair_id']}")
        overview = _overview(row, _as_bgr(photo), _as_bgr(render))
        relative = Path("media") / f"{row['review_id']}.jpg"
        destination = stage / relative
        if not cv2.imwrite(str(destination), overview, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f"could not write review media: {destination}")
        digest = sha256_file(destination)
        media_hashes.append(
            {
                "review_id": str(row["review_id"]),
                "relative_path": str(relative),
                "sha256": digest,
                "size_bytes": destination.stat().st_size,
            }
        )
        review_rows.append(
            {
                **row,
                "overview_uri": f"media://stage6/{relative.as_posix()}",
                "review_status": "unresolved",
                "review_order": index,
            }
        )

    pq.write_table(pa.Table.from_pylist(review_rows), stage / "review_rows.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(preflight), stage / "source_preflight.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(media_hashes), stage / "media_manifest.parquet", compression="zstd")
    request = {
        "schema_version": "stage6-relation-review-media-request/v1",
        "implementation": VERSION,
        "inputs": inputs,
        "source_root_ids": sorted(source_roots),
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    summary = {
        "schema_version": VERSION,
        "review_rows": len(review_rows),
        "unique_source_photos": len(source_paths),
        "source_preflight_status_counts": dict(
            sorted(Counter(row["status"] for row in preflight).items())
        ),
        "review_strata": dict(
            sorted(Counter(str(row["review_stratum"]) for row in review_rows).items())
        ),
        "legacy_directories_enumerated": False,
        "source_writes": False,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "summary.json", summary)
    output_names = [
        "review_rows.parquet",
        "source_preflight.parquet",
        "media_manifest.parquet",
        "request.json",
        "summary.json",
    ]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": "stage6-relation-review-media-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def _root(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source root must be LOGICAL_ROOT_ID=PATH")
    root_id, path = value.split("=", 1)
    if not root_id or not path:
        raise argparse.ArgumentTypeError("source root must be LOGICAL_ROOT_ID=PATH")
    return root_id, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--source-root", action="append", type=_root, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                evaluation_dir=args.evaluation_dir,
                source_roots=dict(args.source_root),
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
