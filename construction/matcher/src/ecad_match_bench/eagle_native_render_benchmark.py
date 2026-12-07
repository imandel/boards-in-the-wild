"""Render a frozen native-Eagle benchmark plan with source-only variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cairosvg
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.eagle_native_benchmark import _validate_manifested_file
from ecad_match_bench.eagle_render_recipe import (
    _export_svg,
    _remap_eagle_xml,
    _stroked_text_mask_svg,
)

RENDER_SCHEMA_VERSION = "eagle-native-benchmark-render/v2"
RECIPE_VERSION = "native-eagle-full-silk-declared-alternate/v11"
BASELINE_KICAD_VERSION = "10.0.3"


def _command_version(executable: Path) -> str:
    completed = subprocess.run(
        [str(executable), "--version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return completed.stdout.strip().splitlines()[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _set_native_face(root: ET.Element, face: str) -> None:
    if face not in {"legacy", "modern"}:
        raise ValueError(f"unsupported native Eagle face: {face}")
    settings = root.find("drawing/settings")
    if settings is None:
        raise ValueError("Eagle drawing has no settings element")
    setting = settings.find("setting[@keepoldvectorfont]")
    if setting is None:
        setting = ET.SubElement(settings, "setting")
    setting.set("keepoldvectorfont", "yes" if face == "legacy" else "no")


def _prepare_native_board(
    source: Path,
    destination: Path,
    *,
    side: str,
    face: str,
    mode: str,
) -> dict[str, Any]:
    if mode not in {"full_silk", "text_only", "artwork_only"}:
        raise ValueError(f"unsupported native Eagle preparation mode: {mode}")
    remapped = destination.with_name(f"{destination.stem}.remapped.brd")
    evidence = _remap_eagle_xml(
        source,
        remapped,
        hide_names=True,
        legacy_vector_text_mode=None,
        generic_bitmap_policy="package-local-front/v2",
    )
    tree = ET.parse(remapped)
    root = tree.getroot()
    _set_native_face(root, face)
    selected_layer = "22" if side == "B" else "21"
    physical_layers = {"21", "22"}
    kept = 0
    hidden = 0
    for element in root.iter():
        if element.get("layer") not in physical_layers:
            continue
        literal = element.text or ""
        is_text = element.tag == "text"
        is_name_or_value = literal.strip().upper() in {">NAME", ">VALUE"}
        keep = (
            (mode == "full_silk" and not (is_text and is_name_or_value))
            or (
                mode == "text_only"
                and is_text
                and bool(literal)
                and not is_name_or_value
            )
            or (mode == "artwork_only" and not is_text)
        )
        if keep:
            kept += 1
            continue
        element.set("layer", "47")
        hidden += 1
    kept_polygon_layers = (
        {"20", "21", "22"} if mode in {"full_silk", "artwork_only"} else {"20"}
    )
    removed_polygons = 0
    for parent in root.iter():
        for child in list(parent):
            if (
                child.tag == "polygon"
                and child.get("layer") not in kept_polygon_layers
            ):
                parent.remove(child)
                removed_polygons += 1
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    remapped.unlink()
    return {
        "face": face,
        "mode": mode,
        "selected_layer": selected_layer,
        "physical_layer_elements_kept": kept,
        "physical_layer_elements_hidden": hidden,
        "non_dimension_polygons_removed": removed_polygons,
        "remap_evidence": evidence,
    }


def _prepare_text_only_board(
    source: Path,
    destination: Path,
    *,
    side: str,
    face: str,
) -> dict[str, Any]:
    """Compatibility wrapper used by focused transform tests."""

    evidence = _prepare_native_board(
        source,
        destination,
        side=side,
        face=face,
        mode="text_only",
    )
    return {
        **evidence,
        "text_elements_kept": evidence["physical_layer_elements_kept"],
        "selected_layer_elements_hidden": evidence[
            "physical_layer_elements_hidden"
        ],
    }


def _run_eagle_eps(
    *,
    board: Path,
    layer: str,
    destination: Path,
    eagle_cli: Path,
    eagle_library_path: Path | None,
    xvfb_run: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    environment = dict(os.environ)
    if eagle_library_path is not None:
        environment["LD_LIBRARY_PATH"] = str(eagle_library_path)
    command = [
        str(xvfb_run),
        "-a",
        str(eagle_cli),
        "-U-",
        "-X",
        "-dEPS",
        f"-o{destination}",
        str(board),
        layer,
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    runtime = time.monotonic() - started
    if completed.returncode or not destination.is_file() or not destination.stat().st_size:
        raise RuntimeError(
            "native Eagle EPS failed: "
            f"returncode={completed.returncode} "
            f"stdout={completed.stdout[-2000:]} stderr={completed.stderr[-2000:]}"
        )
    return {
        "command": command,
        "returncode": completed.returncode,
        "runtime_seconds": runtime,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "eps_sha256": _sha256(destination),
    }


def _raster_eps(
    source: Path, destination: Path, *, ghostscript: Path, dpi: int = 1200
) -> np.ndarray:
    subprocess.run(
        [
            str(ghostscript),
            "-q",
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-dEPSCrop",
            "-sDEVICE=pnggray",
            f"-r{dpi}",
            "-dTextAlphaBits=4",
            "-dGraphicsAlphaBits=4",
            f"-sOutputFile={destination}",
            str(source),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    image = cv2.imread(str(destination), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"failed to decode EPS raster: {destination}")
    return 255 - image


def _raster_svg(
    source: Path,
    *,
    output_width: int = 2400,
    output_height: int | None = None,
) -> np.ndarray:
    payload = cairosvg.svg2png(
        bytestring=source.read_bytes(),
        output_width=output_width,
        output_height=output_height,
        background_color="white",
    )
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"failed to rasterize SVG: {source}")
    return 255 - image


def _apply_baseline_geometry(
    image: np.ndarray, render_meta: dict[str, Any]
) -> np.ndarray:
    """Apply the exact crop/resize/pad/mirror used by the frozen baseline."""

    if render_meta.get("schema_version") != "unified-registration-render-metadata/v1":
        raise ValueError("exact baseline geometry requires unified render metadata")
    source_width, source_height = map(int, render_meta["source_raster_size"])
    if image.shape != (source_height, source_width):
        raise ValueError(
            "raster does not match baseline source geometry: "
            f"{image.shape} != {(source_height, source_width)}"
        )
    x, y, width, height = map(int, render_meta["content_crop_xywh"])
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("invalid baseline content crop")
    crop = image[y : y + height, x : x + width]
    target_width, target_height = map(int, render_meta["resized_size"])
    resized = cv2.resize(
        crop, (target_width, target_height), interpolation=cv2.INTER_AREA
    )
    size = int(render_meta["canvas_size"])
    offset_x, offset_y = map(int, render_meta["pad_xy"])
    canvas = np.zeros((size, size), dtype=np.uint8)
    canvas[
        offset_y : offset_y + target_height,
        offset_x : offset_x + target_width,
    ] = resized
    return cv2.flip(canvas, 1) if render_meta.get("flip_x") else canvas


def _native_alignment_geometry(
    imported_edge: np.ndarray, render_meta: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit native CAD coordinates to the normalized outline in baseline space."""

    geometry_edge = (
        cv2.flip(imported_edge, 1)
        if render_meta.get("flip_x")
        else imported_edge
    )
    points = cv2.findNonZero((geometry_edge > 8).astype(np.uint8))
    if points is None:
        raise ValueError("normalized Edge.Cuts raster is empty")
    x, y, width, height = map(int, cv2.boundingRect(points))
    baseline_width, baseline_height = map(int, render_meta["resized_size"])
    if width < baseline_width * 0.25 or height < baseline_height * 0.25:
        raise ValueError("normalized Edge.Cuts extent is implausibly small")
    native_geometry = dict(render_meta)
    native_geometry["resized_size"] = [width, height]
    native_geometry["pad_xy"] = [x, y]
    return native_geometry, {
        "policy": "normalized-edge-bbox-in-frozen-baseline-space/v1",
        "baseline_content_size": [baseline_width, baseline_height],
        "native_target_xywh_preflip": [x, y, width, height],
    }


def _canvas_geometry(render_meta: dict[str, Any]) -> tuple[int, int, int, int, int, bool]:
    if render_meta.get("schema_version") == "unified-registration-render-metadata/v1":
        width, height = map(int, render_meta["resized_size"])
        offset_x, offset_y = map(int, render_meta["pad_xy"])
        return (
            int(render_meta["canvas_size"]),
            width,
            height,
            offset_x,
            offset_y,
            bool(render_meta["flip_x"]),
        )
    raster = render_meta.get("raster")
    if raster is None:
        raise ValueError("unsupported render metadata schema")
    _, _, crop_width, crop_height = map(float, raster["crop_xywh"])
    scale = float(raster["resize_scale"])
    return (
        int(raster["size"]),
        max(1, int(crop_width * scale)),
        max(1, int(crop_height * scale)),
        int(raster["pad_xy"][0]),
        int(raster["pad_xy"][1]),
        bool(raster["flip_x"]),
    )


def _align_to_canvas(
    edge: np.ndarray,
    masks: list[np.ndarray],
    render_meta: dict[str, Any],
) -> tuple[np.ndarray, list[np.ndarray]]:
    if any(mask.shape != edge.shape for mask in masks):
        raise ValueError("edge and layer rasters do not share a coordinate frame")
    points = cv2.findNonZero((edge > 8).astype(np.uint8))
    if points is None:
        raise ValueError("source board edge raster is empty")
    x, y, width, height = cv2.boundingRect(points)
    size, target_width, target_height, offset_x, offset_y, flip_x = _canvas_geometry(
        render_meta
    )

    def align(image: np.ndarray) -> np.ndarray:
        crop = image[y : y + height, x : x + width]
        resized = cv2.resize(
            crop, (target_width, target_height), interpolation=cv2.INTER_AREA
        )
        canvas = np.zeros((size, size), dtype=np.uint8)
        end_x = min(size, offset_x + target_width)
        end_y = min(size, offset_y + target_height)
        if offset_x < 0 or offset_y < 0 or end_x <= offset_x or end_y <= offset_y:
            raise ValueError("invalid board-fit canvas placement")
        canvas[offset_y:end_y, offset_x:end_x] = resized[
            : end_y - offset_y, : end_x - offset_x
        ]
        return cv2.flip(canvas, 1) if flip_x else canvas

    return align(edge), [align(mask) for mask in masks]


def _edge_metrics(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    # KiCad imports can plot drill openings as filled Edge.Cuts flashes while
    # native Eagle plots their circumferences. Compare boundaries rather than
    # filled pixels so this diagnostic measures geometry instead of fill policy.
    first_binary = (first > 24).astype(np.uint8) * 255
    second_binary = (second > 24).astype(np.uint8) * 255
    first_boundary = (cv2.Canny(first_binary, 32, 96) > 0).astype(np.uint8)
    second_boundary = (cv2.Canny(second_binary, 32, 96) > 0).astype(np.uint8)
    if not first_boundary.any() or not second_boundary.any():
        return {
            "edge_boundary_support_within_3px": 0.0,
            "edge_symmetric_mean_distance_px": float("inf"),
        }
    distance_to_second = cv2.distanceTransform(
        1 - second_boundary, cv2.DIST_L2, 3
    )
    distance_to_first = cv2.distanceTransform(1 - first_boundary, cv2.DIST_L2, 3)
    distances = []
    supports = []
    if first_boundary.any():
        first_distances = distance_to_second[first_boundary > 0]
        distances.append(float(first_distances.mean()))
        supports.append(float((first_distances <= 3.0).mean()))
    if second_boundary.any():
        second_distances = distance_to_first[second_boundary > 0]
        distances.append(float(second_distances.mean()))
        supports.append(float((second_distances <= 3.0).mean()))
    return {
        "edge_boundary_support_within_3px": float(np.mean(supports)) if supports else 0.0,
        "edge_symmetric_mean_distance_px": float(np.mean(distances)) if distances else float("inf"),
    }


def _mask_components(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    binary = (image > 32).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
    selected = [
        index
        for index in range(1, count)
        if 10 <= stats[index, cv2.CC_STAT_AREA] <= image.size * 0.2
    ]
    return (
        np.asarray([centers[index] for index in selected], dtype=np.float32),
        np.asarray(
            [stats[index, cv2.CC_STAT_AREA] for index in selected],
            dtype=np.float32,
        ),
    )


def _minimum_native_mask_ransac_inliers(pair_count: int) -> int:
    return max(6, int(np.ceil(pair_count * 0.25)))


def _mask_boundary_alignment_improved(
    before_metrics: dict[str, float],
    after_metrics: dict[str, float],
) -> tuple[bool, dict[str, float]]:
    support_gain = (
        after_metrics["edge_boundary_support_within_3px"]
        - before_metrics["edge_boundary_support_within_3px"]
    )
    mean_distance_regression = (
        after_metrics["edge_symmetric_mean_distance_px"]
        - before_metrics["edge_symmetric_mean_distance_px"]
    )
    maximum_mean_distance_regression = max(
        0.5,
        before_metrics["edge_symmetric_mean_distance_px"] * 0.02,
    )
    evidence = {
        "mask_boundary_support_gain": support_gain,
        "mask_boundary_mean_distance_regression_px": mean_distance_regression,
        "maximum_mask_boundary_mean_distance_regression_px": (
            maximum_mean_distance_regression
        ),
    }
    return (
        support_gain >= 0.05
        and mean_distance_regression <= maximum_mean_distance_regression,
        evidence,
    )


def _estimate_native_mask_affine(
    native_mask: np.ndarray,
    normalized_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Register native EAGLE coordinates to the normalized CAD mask channel."""

    identity = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    native_centers, native_areas = _mask_components(native_mask)
    normalized_centers, normalized_areas = _mask_components(normalized_mask)
    evidence: dict[str, Any] = {
        "policy": "native-mask-to-normalized-mask-axis-affine/v2",
        "coordinate_frame": "frozen_canvas_after_side_flip",
        "native_components": int(len(native_centers)),
        "normalized_components": int(len(normalized_centers)),
        "photo_pixels_used": False,
    }
    if len(native_centers) < 6 or len(normalized_centers) < 6:
        return identity, {**evidence, "status": "insufficient_components"}

    distances = np.linalg.norm(
        native_centers[:, None, :] - normalized_centers[None, :, :], axis=2
    )
    area_ratio = normalized_areas[None, :] / native_areas[:, None]
    valid = (
        (distances <= 120.0)
        & (area_ratio >= 0.2)
        & (area_ratio <= 5.0)
    )
    score = distances + 8.0 * np.abs(np.log(np.maximum(area_ratio, 1e-6)))
    score[~valid] = np.inf
    native_best = np.argmin(score, axis=1)
    normalized_best = np.argmin(score, axis=0)
    pairs = [
        (native_index, int(normalized_index))
        for native_index, normalized_index in enumerate(native_best)
        if np.isfinite(score[native_index, normalized_index])
        and normalized_best[normalized_index] == native_index
    ]
    evidence["mutual_component_pairs"] = len(pairs)
    if len(pairs) < 6:
        return identity, {**evidence, "status": "insufficient_component_pairs"}

    source = np.asarray(
        [native_centers[native_index] for native_index, _ in pairs],
        dtype=np.float32,
    )
    target = np.asarray(
        [normalized_centers[normalized_index] for _, normalized_index in pairs],
        dtype=np.float32,
    )
    cv2.setRNGSeed(0)
    unconstrained, ransac_inliers = cv2.estimateAffine2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=6.0,
        maxIters=10000,
        confidence=0.999,
        refineIters=50,
    )
    if unconstrained is None or ransac_inliers is None:
        return identity, {**evidence, "status": "affine_estimation_failed"}
    inliers = ransac_inliers.ravel().astype(bool)
    minimum_ransac_inliers = _minimum_native_mask_ransac_inliers(len(pairs))
    evidence["minimum_ransac_inliers"] = minimum_ransac_inliers
    if int(inliers.sum()) < minimum_ransac_inliers:
        return identity, {
            **evidence,
            "status": "insufficient_affine_inliers",
            "ransac_inliers": int(inliers.sum()),
        }
    if abs(float(unconstrained[0, 1])) > 0.03 or abs(float(unconstrained[1, 0])) > 0.03:
        return identity, {
            **evidence,
            "status": "implausible_affine_rotation_or_shear",
            "unconstrained_affine": unconstrained.tolist(),
        }

    def fit_axis(values: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
        design = np.column_stack((values, np.ones(len(values))))
        slope, offset = np.linalg.lstsq(design, expected, rcond=None)[0]
        return float(slope), float(offset)

    scale_x, offset_x = fit_axis(source[inliers, 0], target[inliers, 0])
    scale_y, offset_y = fit_axis(source[inliers, 1], target[inliers, 1])
    affine = np.asarray(
        [[scale_x, 0.0, offset_x], [0.0, scale_y, offset_y]],
        dtype=np.float64,
    )
    transformed = cv2.transform(source[None, :, :], affine)[0]
    residuals = np.linalg.norm(transformed - target, axis=1)
    refined_inliers = residuals <= 6.0
    if int(refined_inliers.sum()) >= 6:
        scale_x, offset_x = fit_axis(
            source[refined_inliers, 0], target[refined_inliers, 0]
        )
        scale_y, offset_y = fit_axis(
            source[refined_inliers, 1], target[refined_inliers, 1]
        )
        affine = np.asarray(
            [[scale_x, 0.0, offset_x], [0.0, scale_y, offset_y]],
            dtype=np.float64,
        )
        transformed = cv2.transform(source[None, :, :], affine)[0]
        residuals = np.linalg.norm(transformed - target, axis=1)
        inliers = residuals <= 6.0

    before_residuals = np.linalg.norm(source - target, axis=1)
    median_before = float(np.median(before_residuals[inliers]))
    median_after = float(np.median(residuals[inliers]))
    evidence.update(
        {
            "unconstrained_affine": unconstrained.tolist(),
            "axis_aligned_affine": affine.tolist(),
            "affine_inliers": int(inliers.sum()),
            "median_component_residual_before_px": median_before,
            "median_component_residual_after_px": median_after,
        }
    )
    if not (0.8 <= scale_x <= 1.25 and 0.8 <= scale_y <= 1.25):
        return identity, {**evidence, "status": "implausible_affine_scale"}
    if abs(offset_x) > 180 or abs(offset_y) > 180:
        return identity, {**evidence, "status": "implausible_affine_translation"}
    if median_after > 4.0:
        return identity, {**evidence, "status": "affine_residual_too_high"}
    if median_before <= 2.0 or median_before - median_after < 1.0:
        return identity, {**evidence, "status": "initial_alignment_sufficient"}

    corrected = cv2.warpAffine(
        native_mask,
        affine,
        (native_mask.shape[1], native_mask.shape[0]),
        flags=cv2.INTER_AREA,
    )
    before_metrics = _edge_metrics(normalized_mask, native_mask)
    after_metrics = _edge_metrics(normalized_mask, corrected)
    evidence["mask_boundary_metrics_before"] = before_metrics
    evidence["mask_boundary_metrics_after"] = after_metrics
    alignment_improved, improvement_evidence = _mask_boundary_alignment_improved(
        before_metrics,
        after_metrics,
    )
    evidence.update(improvement_evidence)
    # Filled-versus-annular importer differences can make the symmetric mean
    # distance slightly worse even when substantially more corresponding CAD
    # mask boundaries agree. Permit only a bounded regression and still require
    # a strong support gain; unmatched geometry never supplies pixels.
    if not alignment_improved:
        return identity, {**evidence, "status": "mask_alignment_did_not_improve"}
    return affine, {**evidence, "status": "applied"}


def _apply_native_mask_affine(image: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(
        image,
        affine,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_AREA,
    )


def _photo_support(
    photo: np.ndarray, text_mask: np.ndarray, homography_json: str
) -> dict[str, float | int]:
    homography = np.asarray(json.loads(homography_json), dtype=np.float64)
    warped = cv2.warpPerspective(
        text_mask,
        homography,
        (photo.shape[1], photo.shape[0]),
        flags=cv2.INTER_LINEAR,
    )
    core = (warped > 48).astype(np.uint8)
    pixels = int(core.sum())
    if not pixels:
        return {
            "photo_text_pixels": 0,
            "photo_text_core_luma": 0.0,
            "photo_text_ring_luma": 0.0,
            "photo_text_local_contrast": 0.0,
        }
    ring = cv2.dilate(
        core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    ring[core > 0] = 0
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    core_mean = float(gray[core > 0].mean())
    ring_mean = float(gray[ring > 0].mean()) if ring.any() else core_mean
    return {
        "photo_text_pixels": pixels,
        "photo_text_core_luma": core_mean,
        "photo_text_ring_luma": ring_mean,
        "photo_text_local_contrast": core_mean - ring_mean,
    }


def _write_image(path: Path, image: np.ndarray) -> str:
    if not cv2.imwrite(str(path), image):
        raise ValueError(f"failed to write image: {path}")
    return _sha256(path)


def _validate_runtime_input(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise ValueError(f"runtime input is not a regular file: {path}")
    if expected_sha256 and _sha256(path) != expected_sha256:
        raise ValueError(f"runtime input checksum mismatch: {path}")


def _render_one(
    row: dict[str, Any],
    *,
    output: Path,
    roots: dict[str, Path],
    eagle_cli: Path,
    eagle_library_path: Path | None,
    xvfb_run: Path,
    ghostscript: Path,
    kicad_cli: Path,
    tool_fingerprints: dict[str, str],
    timeout_seconds: int,
) -> dict[str, Any]:
    subject_id = row["normalized_subject_id"]
    item_name = subject_id.replace(":", "_")
    item_output = output / "items" / item_name
    input_fingerprint = _json_fingerprint(
        {
            "recipe_version": RECIPE_VERSION,
            "row": row,
            "tools": tool_fingerprints,
        }
    )
    success_path = item_output / "success.json"
    if success_path.is_file():
        success = json.loads(success_path.read_text())
        if success.get("input_fingerprint") == input_fingerprint:
            return json.loads((item_output / "result.json").read_text())
        raise ValueError(f"completed item fingerprint changed: {subject_id}")
    if item_output.exists():
        raise FileExistsError(f"incomplete item output already exists: {item_output}")

    started = time.monotonic()
    stage = item_output.with_name(f"{item_output.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    try:
        source = _validate_manifested_file(row, roots)
        if _sha256(source) != row["source_content_sha256"]:
            raise ValueError(f"manifested source content checksum changed: {source}")
        baseline_path = Path(row["baseline_render_path"])
        baseline_meta_path = Path(row["baseline_render_meta_path"])
        normalized_path = Path(row["normalized_board_path"])
        photo_path = roots[row["photo_logical_root_id"]] / row["photo_relative_path"]
        _validate_runtime_input(baseline_path, row["baseline_render_sha256"])
        _validate_runtime_input(
            baseline_meta_path, row["baseline_render_meta_sha256"]
        )
        if not normalized_path.is_file():
            raise ValueError(f"normalized board is not a regular file: {normalized_path}")
        photo_info = os.lstat(photo_path)
        if (
            photo_info.st_size != row["photo_size_bytes"]
            or photo_info.st_mtime_ns != row["photo_mtime_ns"]
        ):
            raise ValueError(f"photo stat fingerprint drift: {photo_path}")
        render_meta = json.loads(baseline_meta_path.read_text())
        baseline = cv2.imread(str(baseline_path), cv2.IMREAD_GRAYSCALE)
        photo = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
        if baseline is None or photo is None:
            raise ValueError("failed to decode baseline render or photo")

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            normalized_link = temporary / "normalized.kicad_pcb"
            normalized_link.symlink_to(normalized_path)
            imported_edge_svg = temporary / "imported_edge.svg"
            imported_silk_svg = temporary / "imported_silk.svg"
            imported_text_svg = temporary / "imported_text.svg"
            normalized_mask_svg = temporary / "normalized_mask.svg"
            _export_svg(
                board_path=normalized_link,
                layers="Edge.Cuts",
                kicad_cli=kicad_cli,
                output_path=imported_edge_svg,
            )
            _export_svg(
                board_path=normalized_link,
                layers=f"{row['side']}.SilkS",
                kicad_cli=kicad_cli,
                output_path=imported_silk_svg,
            )
            _export_svg(
                board_path=normalized_link,
                layers=f"{row['side']}.Mask",
                kicad_cli=kicad_cli,
                output_path=normalized_mask_svg,
            )
            imported_text_svg.write_text(
                _stroked_text_mask_svg(imported_silk_svg.read_text())
            )
            source_width, source_height = map(
                int, render_meta["source_raster_size"]
            )
            imported_edge_raw = _raster_svg(
                imported_edge_svg,
                output_width=source_width,
                output_height=source_height,
            )
            imported_edge = _apply_baseline_geometry(
                imported_edge_raw, render_meta
            )
            native_render_meta, native_alignment_evidence = (
                _native_alignment_geometry(imported_edge, render_meta)
            )
            imported_text = _apply_baseline_geometry(
                _raster_svg(
                    imported_text_svg,
                    output_width=source_width,
                    output_height=source_height,
                ),
                render_meta,
            )
            normalized_mask = _apply_baseline_geometry(
                _raster_svg(
                    normalized_mask_svg,
                    output_width=source_width,
                    output_height=source_height,
                ),
                render_meta,
            )

            selected_layer = "22" if row["side"] == "B" else "21"
            face_full_masks: dict[str, np.ndarray] = {}
            face_text_masks: dict[str, np.ndarray] = {}
            face_edges: dict[str, np.ndarray] = {}
            face_evidence: dict[str, Any] = {}
            native_mask_affine = np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
            )
            native_mask_alignment_evidence: dict[str, Any] = {
                "status": "not_estimated"
            }
            native_mask_command: dict[str, Any] | None = None
            native_mask_initial: np.ndarray | None = None
            native_mask_registered: np.ndarray | None = None
            candidate_faces = json.loads(row["candidate_faces_json"])
            if not candidate_faces or candidate_faces[0] != row["declared_face"]:
                raise ValueError("declared native face must be rendered first")
            for face in candidate_faces:
                full_board = temporary / f"native_{face}_full.brd"
                text_board = temporary / f"native_{face}_text.brd"
                full_prepare = _prepare_native_board(
                    source,
                    full_board,
                    side=row["side"],
                    face=face,
                    mode="full_silk",
                )
                text_prepare = _prepare_native_board(
                    source,
                    text_board,
                    side=row["side"],
                    face=face,
                    mode="text_only",
                )
                full_eps = temporary / f"native_{face}_full.eps"
                text_eps = temporary / f"native_{face}_text.eps"
                full_edge_eps = temporary / f"native_{face}_full_edge.eps"
                text_edge_eps = temporary / f"native_{face}_text_edge.eps"
                full_command = _run_eagle_eps(
                    board=full_board,
                    layer=selected_layer,
                    destination=full_eps,
                    eagle_cli=eagle_cli,
                    eagle_library_path=eagle_library_path,
                    xvfb_run=xvfb_run,
                    timeout_seconds=timeout_seconds,
                )
                text_command = _run_eagle_eps(
                    board=text_board,
                    layer=selected_layer,
                    destination=text_eps,
                    eagle_cli=eagle_cli,
                    eagle_library_path=eagle_library_path,
                    xvfb_run=xvfb_run,
                    timeout_seconds=timeout_seconds,
                )
                full_edge_command = _run_eagle_eps(
                    board=full_board,
                    layer="20",
                    destination=full_edge_eps,
                    eagle_cli=eagle_cli,
                    eagle_library_path=eagle_library_path,
                    xvfb_run=xvfb_run,
                    timeout_seconds=timeout_seconds,
                )
                text_edge_command = _run_eagle_eps(
                    board=text_board,
                    layer="20",
                    destination=text_edge_eps,
                    eagle_cli=eagle_cli,
                    eagle_library_path=eagle_library_path,
                    xvfb_run=xvfb_run,
                    timeout_seconds=timeout_seconds,
                )
                full_raw = _raster_eps(
                    full_eps,
                    temporary / f"native_{face}_full.png",
                    ghostscript=ghostscript,
                )
                text_raw = _raster_eps(
                    text_eps,
                    temporary / f"native_{face}_text.png",
                    ghostscript=ghostscript,
                )
                full_edge_raw = _raster_eps(
                    full_edge_eps,
                    temporary / f"native_{face}_full_edge.png",
                    ghostscript=ghostscript,
                )
                text_edge_raw = _raster_eps(
                    text_edge_eps,
                    temporary / f"native_{face}_text_edge.png",
                    ghostscript=ghostscript,
                )
                full_edge, [full_mask] = _align_to_canvas(
                    full_edge_raw, [full_raw], native_render_meta
                )
                _, [text_mask] = _align_to_canvas(
                    text_edge_raw, [text_raw], native_render_meta
                )
                if face == row["declared_face"]:
                    native_mask_eps = temporary / "native_alignment_mask.eps"
                    native_mask_command = _run_eagle_eps(
                        board=full_board,
                        layer="30" if row["side"] == "B" else "29",
                        destination=native_mask_eps,
                        eagle_cli=eagle_cli,
                        eagle_library_path=eagle_library_path,
                        xvfb_run=xvfb_run,
                        timeout_seconds=timeout_seconds,
                    )
                    native_mask_raw = _raster_eps(
                        native_mask_eps,
                        temporary / "native_alignment_mask.png",
                        ghostscript=ghostscript,
                    )
                    _, [native_mask_initial] = _align_to_canvas(
                        full_edge_raw, [native_mask_raw], native_render_meta
                    )
                    (
                        native_mask_affine,
                        native_mask_alignment_evidence,
                    ) = _estimate_native_mask_affine(
                        native_mask_initial, normalized_mask
                    )
                    native_mask_registered = _apply_native_mask_affine(
                        native_mask_initial, native_mask_affine
                    )
                full_edge = _apply_native_mask_affine(
                    full_edge, native_mask_affine
                )
                full_mask = _apply_native_mask_affine(
                    full_mask, native_mask_affine
                )
                text_mask = _apply_native_mask_affine(
                    text_mask, native_mask_affine
                )
                face_full_masks[face] = full_mask
                face_text_masks[face] = text_mask
                face_edges[face] = full_edge
                face_evidence[face] = {
                    "full_prepare": full_prepare,
                    "full_command": full_command,
                    "full_edge_command": full_edge_command,
                    "text_prepare": text_prepare,
                    "text_command": text_command,
                    "text_edge_command": text_edge_command,
                }

            artwork_board = temporary / "native_artwork.brd"
            artwork_prepare = _prepare_native_board(
                source,
                artwork_board,
                side=row["side"],
                face=row["declared_face"],
                mode="artwork_only",
            )
            artwork_eps = temporary / "native_artwork.eps"
            artwork_edge_eps = temporary / "native_artwork_edge.eps"
            artwork_command = _run_eagle_eps(
                board=artwork_board,
                layer=selected_layer,
                destination=artwork_eps,
                eagle_cli=eagle_cli,
                eagle_library_path=eagle_library_path,
                xvfb_run=xvfb_run,
                timeout_seconds=timeout_seconds,
            )
            artwork_edge_command = _run_eagle_eps(
                board=artwork_board,
                layer="20",
                destination=artwork_edge_eps,
                eagle_cli=eagle_cli,
                eagle_library_path=eagle_library_path,
                xvfb_run=xvfb_run,
                timeout_seconds=timeout_seconds,
            )
            raw_artwork = _raster_eps(
                artwork_eps,
                temporary / "native_artwork.png",
                ghostscript=ghostscript,
            )
            artwork_edge_raw = _raster_eps(
                artwork_edge_eps,
                temporary / "native_artwork_edge.png",
                ghostscript=ghostscript,
            )
            _, [native_artwork] = _align_to_canvas(
                artwork_edge_raw, [raw_artwork], native_render_meta
            )
            native_artwork = _apply_native_mask_affine(
                native_artwork, native_mask_affine
            )
            native_edge = face_edges[row["declared_face"]]
            face_evidence["shared"] = {
                "artwork_prepare": artwork_prepare,
                "artwork_command": artwork_command,
                "artwork_edge_command": artwork_edge_command,
                "native_alignment": native_alignment_evidence,
                "native_mask_command": native_mask_command,
                "native_mask_alignment": native_mask_alignment_evidence,
            }

        if native_mask_initial is None or native_mask_registered is None:
            raise ValueError("native mask alignment channel was not rendered")

        declared_text = face_text_masks[row["declared_face"]]
        declared_silk = face_full_masks[row["declared_face"]]
        textless = np.maximum(normalized_mask, native_artwork)
        canonical = np.maximum(normalized_mask, declared_silk)
        image_hashes = {
            "baseline": row["baseline_render_sha256"],
            "imported_text": _write_image(stage / "imported_text.png", imported_text),
            "normalized_mask": _write_image(
                stage / "normalized_mask.png", normalized_mask
            ),
            "native_declared_text": _write_image(
                stage / "native_declared_text.png", declared_text
            ),
            "native_declared_silk": _write_image(
                stage / "native_declared_silk.png", declared_silk
            ),
            "native_artwork": _write_image(
                stage / "native_artwork.png", native_artwork
            ),
            "native_declared": _write_image(stage / "native_declared.png", canonical),
            "text_suppressed": _write_image(stage / "text_suppressed.png", textless),
            "imported_edge": _write_image(stage / "imported_edge.png", imported_edge),
            "native_declared_edge": _write_image(
                stage / "native_declared_edge.png", native_edge
            ),
            "native_mask_initial": _write_image(
                stage / "native_mask_initial.png", native_mask_initial
            ),
            "native_mask_registered": _write_image(
                stage / "native_mask_registered.png", native_mask_registered
            ),
        }
        alternate = None
        if row["alternate_face"]:
            alternate_text = face_text_masks[row["alternate_face"]]
            alternate_silk = face_full_masks[row["alternate_face"]]
            alternate = np.maximum(normalized_mask, alternate_silk)
            image_hashes["native_alternate_text"] = _write_image(
                stage / "native_alternate_text.png", alternate_text
            )
            image_hashes["native_alternate_silk"] = _write_image(
                stage / "native_alternate_silk.png", alternate_silk
            )
            image_hashes["native_alternate"] = _write_image(
                stage / "native_alternate.png", alternate
            )

        edge_metrics = _edge_metrics(imported_edge, native_edge)
        declared_support = _photo_support(
            photo, declared_text, row["q75_homography_json"]
        )
        alternate_support: dict[str, float | int] = {}
        alternate_diff_pixels = 0
        if row["alternate_face"]:
            alternate_text = face_text_masks[row["alternate_face"]]
            alternate_support = _photo_support(
                photo, alternate_text, row["q75_homography_json"]
            )
            alternate_diff_pixels = int(
                np.count_nonzero(cv2.absdiff(declared_text, alternate_text))
            )
        result = {
            "schema_version": RENDER_SCHEMA_VERSION,
            "recipe_version": RECIPE_VERSION,
            "status": "succeeded",
            "reason_code": "native_full_silk_variants_rendered",
            "normalized_subject_id": subject_id,
            "benchmark_index": row["benchmark_index"],
            "input_fingerprint": input_fingerprint,
            "canonical_face": row["declared_face"],
            "alternate_face": row["alternate_face"],
            "canonical_render": str(item_output / "native_declared.png"),
            "normalized_mask_render": str(item_output / "normalized_mask.png"),
            "native_declared_silk_render": str(
                item_output / "native_declared_silk.png"
            ),
            "native_declared_text_render": str(
                item_output / "native_declared_text.png"
            ),
            "native_artwork_render": str(item_output / "native_artwork.png"),
            "text_suppressed_render": str(item_output / "text_suppressed.png"),
            "alternate_render": (
                str(item_output / "native_alternate.png")
                if row["alternate_face"]
                else None
            ),
            "native_alternate_silk_render": (
                str(item_output / "native_alternate_silk.png")
                if row["alternate_face"]
                else None
            ),
            "native_alternate_text_render": (
                str(item_output / "native_alternate_text.png")
                if row["alternate_face"]
                else None
            ),
            "source_file_location_id": row["source_file_location_id"],
            "side": row["side"],
            "face_bucket": row["face_bucket"],
            "stress_tags": row["stress_tags"],
            "selected_text_records": row["selected_text_records"],
            "native_mask_alignment_status": native_mask_alignment_evidence[
                "status"
            ],
            "native_mask_affine_json": json.dumps(
                native_mask_affine.tolist(), separators=(",", ":")
            ),
            "imported_text_pixels": int(np.count_nonzero(imported_text > 8)),
            "normalized_mask_pixels": int(np.count_nonzero(normalized_mask > 8)),
            "declared_text_pixels": int(np.count_nonzero(declared_text > 8)),
            "declared_silk_pixels": int(np.count_nonzero(declared_silk > 8)),
            "native_artwork_pixels": int(np.count_nonzero(native_artwork > 8)),
            "alternate_text_pixels": (
                int(np.count_nonzero(face_text_masks[row["alternate_face"]] > 8))
                if row["alternate_face"]
                else 0
            ),
            "alternate_silk_pixels": (
                int(np.count_nonzero(face_full_masks[row["alternate_face"]] > 8))
                if row["alternate_face"]
                else 0
            ),
            "declared_alternate_diff_pixels": alternate_diff_pixels,
            "declared_silk_decomposition_diff_pixels": int(
                np.count_nonzero(
                    cv2.absdiff(
                        declared_silk,
                        np.maximum(declared_text, native_artwork),
                    )
                )
            ),
            "baseline_declared_diff_pixels": int(
                np.count_nonzero(cv2.absdiff(baseline, canonical))
            ),
            "baseline_textless_diff_pixels": int(
                np.count_nonzero(cv2.absdiff(baseline, textless))
            ),
            **edge_metrics,
            "declared_photo_text_local_contrast": declared_support[
                "photo_text_local_contrast"
            ],
            "alternate_photo_text_local_contrast": alternate_support.get(
                "photo_text_local_contrast", 0.0
            ),
            "photo_text_contrast_delta_alternate_minus_declared": (
                float(alternate_support["photo_text_local_contrast"])
                - float(declared_support["photo_text_local_contrast"])
                if row["alternate_face"]
                else None
            ),
            "declared_photo_support_json": json.dumps(
                declared_support, sort_keys=True, separators=(",", ":")
            ),
            "alternate_photo_support_json": json.dumps(
                alternate_support, sort_keys=True, separators=(",", ":")
            ),
            "runtime_seconds": time.monotonic() - started,
            "tool_fingerprints_json": json.dumps(
                tool_fingerprints, sort_keys=True, separators=(",", ":")
            ),
            "image_sha256_json": json.dumps(
                image_hashes, sort_keys=True, separators=(",", ":")
            ),
            "face_evidence_json": json.dumps(
                face_evidence, sort_keys=True, separators=(",", ":")
            ),
        }
        (stage / "result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        (stage / "success.json").write_text(
            json.dumps(
                {
                    "schema_version": RENDER_SCHEMA_VERSION,
                    "status": "succeeded",
                    "input_fingerprint": input_fingerprint,
                    "result_sha256": _sha256(stage / "result.json"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        item_output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, item_output)
        return result
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _render_one_wrapper(arguments: tuple[Any, ...]) -> dict[str, Any]:
    row, keywords = arguments
    return _render_one(row, **keywords)


def render_plan(
    *,
    plan_path: Path,
    output: Path,
    roots: dict[str, Path],
    eagle_cli: Path,
    eagle_library_path: Path | None,
    xvfb_run: Path,
    ghostscript: Path,
    kicad_cli: Path,
    workers: int,
    shard_index: int,
    shard_count: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard index/count")
    output.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for row in pq.read_table(plan_path).to_pylist()
        if int(row["benchmark_index"]) % shard_count == shard_index
    ]
    kicad_version = _command_version(kicad_cli)
    if kicad_version != BASELINE_KICAD_VERSION:
        raise ValueError(
            "native benchmark must reproduce the frozen baseline's KiCad frame: "
            f"expected {BASELINE_KICAD_VERSION}, observed {kicad_version}"
        )
    tool_fingerprints = {
        "eagle_cli_sha256": _sha256(eagle_cli),
        "ghostscript_sha256": _sha256(ghostscript),
        "kicad_cli_sha256": _sha256(kicad_cli),
        "xvfb_run_sha256": _sha256(xvfb_run),
        "kicad_version": kicad_version,
    }
    summary_path = output / f"summary_shard_{shard_index:04d}.json"
    result_path = output / f"results_shard_{shard_index:04d}.parquet"
    plan_sha256 = _sha256(plan_path)
    if summary_path.is_file() and result_path.is_file():
        existing = json.loads(summary_path.read_text())
        if (
            existing.get("schema_version") == RENDER_SCHEMA_VERSION
            and existing.get("recipe_version") == RECIPE_VERSION
            and existing.get("plan_sha256") == plan_sha256
            and existing.get("shard_index") == shard_index
            and existing.get("shard_count") == shard_count
            and existing.get("planned") == len(rows)
            and existing.get("succeeded") == len(rows)
            and existing.get("failed") == 0
            and existing.get("tool_fingerprints") == tool_fingerprints
        ):
            return {**existing, "no_op": True}
        raise FileExistsError("existing render shard has a different fingerprint")
    keywords = {
        "output": output,
        "roots": roots,
        "eagle_cli": eagle_cli,
        "eagle_library_path": eagle_library_path,
        "xvfb_run": xvfb_run,
        "ghostscript": ghostscript,
        "kicad_cli": kicad_cli,
        "tool_fingerprints": tool_fingerprints,
        "timeout_seconds": timeout_seconds,
    }
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_rows = {
            executor.submit(_render_one_wrapper, (row, keywords)): row
            for row in rows
        }
        for completed, future in enumerate(as_completed(future_rows), start=1):
            row = future_rows[future]
            try:
                result = future.result()
                results.append(result)
                status = "ok"
            except Exception as error:
                failures.append(
                    {
                        "schema_version": RENDER_SCHEMA_VERSION,
                        "normalized_subject_id": row["normalized_subject_id"],
                        "benchmark_index": row["benchmark_index"],
                        "status": "failed",
                        "error_type": error.__class__.__name__,
                        "error_message": str(error),
                    }
                )
                status = f"failed:{error.__class__.__name__}"
            elapsed = time.monotonic() - started
            print(
                f"[{completed}/{len(rows)}] {row['normalized_subject_id']} {status} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            _atomic_json(
                output / f"progress_shard_{shard_index:04d}.json",
                {
                    "schema_version": RENDER_SCHEMA_VERSION,
                    "shard_index": shard_index,
                    "shard_count": shard_count,
                    "planned": len(rows),
                    "completed": completed,
                    "succeeded": len(results),
                    "failed": len(failures),
                    "elapsed_seconds": elapsed,
                },
            )
    results.sort(key=lambda row: row["normalized_subject_id"])
    failures.sort(key=lambda row: row["normalized_subject_id"])
    failure_path = output / f"failures_shard_{shard_index:04d}.parquet"
    if results:
        pq.write_table(pa.Table.from_pylist(results), result_path)
    if failures:
        pq.write_table(pa.Table.from_pylist(failures), failure_path)
    summary = {
        "schema_version": RENDER_SCHEMA_VERSION,
        "recipe_version": RECIPE_VERSION,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "planned": len(rows),
        "succeeded": len(results),
        "failed": len(failures),
        "runtime_seconds": time.monotonic() - started,
        "tool_fingerprints": tool_fingerprints,
        "plan_path": str(plan_path),
        "plan_sha256": plan_sha256,
    }
    _atomic_json(summary_path, summary)
    return summary


def _parse_mapping(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        key, separator, raw_path = value.partition("=")
        if not separator:
            raise ValueError(f"expected LOGICAL_ID=PATH: {value}")
        result[key] = Path(raw_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", action="append", default=[], required=True)
    parser.add_argument("--eagle-cli", type=Path, required=True)
    parser.add_argument("--eagle-library-path", type=Path)
    parser.add_argument("--xvfb-run", type=Path, default=Path("/usr/bin/xvfb-run"))
    parser.add_argument("--ghostscript", type=Path, default=Path("/usr/bin/gs"))
    parser.add_argument("--kicad-cli", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    arguments = parser.parse_args()
    summary = render_plan(
        plan_path=arguments.plan,
        output=arguments.output,
        roots=_parse_mapping(arguments.root),
        eagle_cli=arguments.eagle_cli,
        eagle_library_path=arguments.eagle_library_path,
        xvfb_run=arguments.xvfb_run,
        ghostscript=arguments.ghostscript,
        kicad_cli=arguments.kicad_cli,
        workers=arguments.workers,
        shard_index=arguments.shard_index,
        shard_count=arguments.shard_count,
        timeout_seconds=arguments.timeout_seconds,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
