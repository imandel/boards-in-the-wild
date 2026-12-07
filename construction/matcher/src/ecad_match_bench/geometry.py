"""Shared homography estimation and matcher-independent geometric evidence."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class HomographyEvidence:
    status: str
    reason_code: str
    homography: list[list[float]] | None
    match_count: int
    inlier_count: int
    inlier_ratio: float
    source_grid_coverage: float
    target_grid_coverage: float
    symmetric_error_median: float | None
    symmetric_error_p90: float | None
    projected_area_ratio: float | None
    projected_in_frame_fraction: float | None
    orientation_preserved: bool | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _grid_coverage(points: np.ndarray, size: tuple[int, int], cells: int = 4) -> float:
    if len(points) == 0:
        return 0.0
    width, height = size
    x = np.clip((points[:, 0] / max(width, 1) * cells).astype(int), 0, cells - 1)
    y = np.clip((points[:, 1] / max(height, 1) * cells).astype(int), 0, cells - 1)
    return len(set(zip(x.tolist(), y.tolist(), strict=True))) / float(cells * cells)


def spatially_balance(
    source: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    source_size: tuple[int, int],
    *,
    cells: int = 6,
    per_cell: int = 12,
) -> np.ndarray:
    """Return deterministic indices retaining strongest matches across source cells."""

    width, height = source_size
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, point in enumerate(source):
        cell = (
            min(cells - 1, max(0, int(point[0] / max(width, 1) * cells))),
            min(cells - 1, max(0, int(point[1] / max(height, 1) * cells))),
        )
        buckets.setdefault(cell, []).append(index)
    selected: list[int] = []
    for cell in sorted(buckets):
        indexes = sorted(buckets[cell], key=lambda index: (-float(confidence[index]), index))
        selected.extend(indexes[:per_cell])
    return np.asarray(sorted(selected), dtype=np.int64)


def estimate_homography(
    source: np.ndarray,
    target: np.ndarray,
    confidence: np.ndarray,
    *,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
    reprojection_threshold: float = 4.0,
    spatial_balance: bool = True,
    confidence_quantile: float = 0.0,
) -> HomographyEvidence:
    source = np.asarray(source, dtype=np.float32).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float32).reshape(-1, 2)
    confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
    finite = (
        np.isfinite(source).all(axis=1) & np.isfinite(target).all(axis=1) & np.isfinite(confidence)
    )
    source, target, confidence = source[finite], target[finite], confidence[finite]
    if len(source) and confidence_quantile > 0:
        threshold = float(np.quantile(confidence, confidence_quantile))
        keep = confidence >= threshold
        source, target, confidence = source[keep], target[keep], confidence[keep]
    if spatial_balance and len(source):
        indexes = spatially_balance(source, target, confidence, source_size)
        source, target, confidence = source[indexes], target[indexes], confidence[indexes]
    if len(source) < 4:
        return _failure("insufficient_correspondences", len(source))

    homography, mask = cv2.findHomography(
        source,
        target,
        cv2.USAC_MAGSAC,
        reprojection_threshold,
        maxIters=20_000,
        confidence=0.999,
    )
    if homography is None or mask is None or not np.isfinite(homography).all():
        return _failure("homography_estimation_failed", len(source))
    inliers = mask.reshape(-1).astype(bool)
    if int(inliers.sum()) < 4:
        return _failure("insufficient_inliers", len(source), int(inliers.sum()))

    try:
        inverse = np.linalg.inv(homography)
    except np.linalg.LinAlgError:
        return _failure("singular_homography", len(source), int(inliers.sum()))
    src_in = source[inliers]
    dst_in = target[inliers]
    forward = cv2.perspectiveTransform(src_in[None], homography)[0]
    backward = cv2.perspectiveTransform(dst_in[None], inverse)[0]
    errors = 0.5 * (
        np.linalg.norm(forward - dst_in, axis=1) + np.linalg.norm(backward - src_in, axis=1)
    )

    source_width, source_height = source_size
    target_width, target_height = target_size
    corners = np.float32(
        [[[0, 0], [source_width, 0], [source_width, source_height], [0, source_height]]]
    )
    projected = cv2.perspectiveTransform(corners, homography)[0]
    if not np.isfinite(projected).all():
        return _failure("nonfinite_projected_corners", len(source), int(inliers.sum()))
    signed_area = float(cv2.contourArea(projected.astype(np.float32), oriented=True))
    area = abs(signed_area)
    image_area = max(float(target_width * target_height), 1.0)
    clipped = projected.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, target_width)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, target_height)
    clipped_area = abs(float(cv2.contourArea(clipped.astype(np.float32))))

    return HomographyEvidence(
        status="succeeded",
        reason_code="estimated",
        homography=[[float(value) for value in row] for row in homography],
        match_count=len(source),
        inlier_count=int(inliers.sum()),
        inlier_ratio=float(inliers.mean()),
        source_grid_coverage=_grid_coverage(src_in, source_size),
        target_grid_coverage=_grid_coverage(dst_in, target_size),
        symmetric_error_median=float(np.median(errors)),
        symmetric_error_p90=float(np.quantile(errors, 0.9)),
        projected_area_ratio=area / image_area,
        projected_in_frame_fraction=min(1.0, clipped_area / max(area, 1e-9)),
        orientation_preserved=signed_area > 0,
    )


def normalized_corner_delta(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> float:
    width, height = source_size
    corners = np.float32([[[0, 0], [width, 0], [width, height], [0, height]]])
    candidate_points = cv2.perspectiveTransform(corners, candidate)[0]
    reference_points = cv2.perspectiveTransform(corners, reference)[0]
    diagonal = math.hypot(*target_size)
    return float(
        np.linalg.norm(candidate_points - reference_points, axis=1).mean() / max(diagonal, 1e-9)
    )


def _failure(reason: str, matches: int, inliers: int = 0) -> HomographyEvidence:
    return HomographyEvidence(
        status="failed",
        reason_code=reason,
        homography=None,
        match_count=matches,
        inlier_count=inliers,
        inlier_ratio=0.0,
        source_grid_coverage=0.0,
        target_grid_coverage=0.0,
        symmetric_error_median=None,
        symmetric_error_p90=None,
        projected_area_ratio=None,
        projected_in_frame_fraction=None,
        orientation_preserved=None,
    )
