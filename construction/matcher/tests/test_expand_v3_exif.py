"""v3 photo frame: an orientation=6 JPEG must be decoded exactly as the matcher decodes it."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from ecad_match_bench.expand_v3_exif import (  # noqa: E402
    PHOTO_FRAME,
    exif_orientation,
    frames_differ,
    load_photo_v3_frame,
)


def _oriented_jpeg(path: Path, orientation: int) -> np.ndarray:
    # 60 wide x 30 tall stored raster with a bright block in the stored top-left corner.
    stored = np.zeros((30, 60, 3), dtype=np.uint8)
    stored[:10, :10] = 255
    image = Image.fromarray(stored)
    exif = Image.Exif()
    exif[0x0112] = orientation
    image.save(path, format="JPEG", quality=100, exif=exif.tobytes())
    return stored


def test_orientation_6_uses_matcher_frame(tmp_path: Path) -> None:
    path = tmp_path / "rotated.jpg"
    _oriented_jpeg(path, 6)
    assert exif_orientation(path) == 6
    matcher = cv2.imread(str(path), cv2.IMREAD_COLOR)  # production matcher decode
    v3 = load_photo_v3_frame(path)
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert PHOTO_FRAME == "cv2_imread_color_exif_applied/v1"
    assert np.array_equal(v3, matcher)
    assert raw.shape[:2] == (30, 60)
    assert v3.shape[:2] == (60, 30)  # orientation 6 = rotate 90 degrees clockwise for display
    # The stored top-left block is displayed at the top-right after a clockwise rotation.
    assert v3[:10, -10:].mean() > 200 and v3[-10:, :10].mean() < 50
    check = frames_differ(path)
    assert check["frames_differ"] is True
    assert check["raw_to_matcher_transform"] == "rotate_90_cw"


def test_orientation_6_polygon_lands_on_the_block(tmp_path: Path) -> None:
    """A homography estimated in the matcher frame must address the same pixels in v3 media."""
    path = tmp_path / "rotated.jpg"
    _oriented_jpeg(path, 6)
    v3 = load_photo_v3_frame(path)
    # Identity-scaled "homography" from a 10x10 render onto the displayed block location.
    homography = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [10, 0], [10, 10], [0, 10]]]), homography)[0]
    x1, y1 = corners.min(axis=0).astype(int)
    x2, y2 = corners.max(axis=0).astype(int)
    assert v3[y1:y2, x1:x2].mean() > 200
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    # The legacy raw review frame puts different content at the same coordinates.
    assert raw[y1:y2, x1:x2].mean() < 50
    json.dumps({"frame": PHOTO_FRAME})


def test_orientation_1_frames_agree(tmp_path: Path) -> None:
    path = tmp_path / "upright.jpg"
    _oriented_jpeg(path, 1)
    assert frames_differ(path)["frames_differ"] is False
