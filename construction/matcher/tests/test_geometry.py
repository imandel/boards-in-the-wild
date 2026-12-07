from __future__ import annotations

import unittest

import cv2
import numpy as np

from ecad_match_bench.geometry import estimate_homography, normalized_corner_delta


class GeometryTests(unittest.TestCase):
    def test_common_estimator_recovers_known_homography_with_outliers(self) -> None:
        rng = np.random.default_rng(7)
        source = rng.uniform([20, 20], [1180, 1180], size=(120, 2)).astype(np.float32)
        truth = np.asarray(
            [[0.62, 0.03, 80], [-0.04, 0.48, 55], [0.00008, -0.00004, 1]],
            dtype=np.float64,
        )
        target = cv2.perspectiveTransform(source[None], truth)[0]
        target += rng.normal(0, 0.4, target.shape).astype(np.float32)
        target[-20:] = rng.uniform([0, 0], [960, 720], size=(20, 2))
        confidence = np.ones(len(source), dtype=np.float32)
        result = estimate_homography(
            source,
            target,
            confidence,
            source_size=(1200, 1200),
            target_size=(960, 720),
        )
        self.assertEqual(result.status, "succeeded")
        self.assertGreater(result.inlier_count, 90)
        delta = normalized_corner_delta(
            np.asarray(result.homography),
            truth,
            source_size=(1200, 1200),
            target_size=(960, 720),
        )
        self.assertLess(delta, 0.005)

    def test_insufficient_correspondences_are_structured(self) -> None:
        points = np.zeros((3, 2), dtype=np.float32)
        result = estimate_homography(
            points,
            points,
            np.ones(3, dtype=np.float32),
            source_size=(100, 100),
            target_size=(100, 100),
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.reason_code, "insufficient_correspondences")


if __name__ == "__main__":
    unittest.main()
