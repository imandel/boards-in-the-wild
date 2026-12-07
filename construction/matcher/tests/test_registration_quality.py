from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from ecad_match_bench.real_registration_experiment import (
    _alignment,
    _edge_context,
    _photo_representations,
    _render_representations,
)
from ecad_match_bench.registration_manifest import _root_relative, _split


class RegistrationQualityTests(unittest.TestCase):
    def test_root_relative_is_lexical_and_does_not_accept_prefix_collision(self) -> None:
        roots = {"legacy": Path("/registered/root")}
        self.assertEqual(
            _root_relative("/registered/root/design/photo.png", roots),
            ("legacy", "design/photo.png"),
        )
        self.assertIsNone(_root_relative("/registered/root-other/photo.png", roots))

    def test_group_split_is_stable(self) -> None:
        self.assertEqual(_split("group-a"), _split("group-a"))
        self.assertIn(_split("group-a"), {"train", "calibration", "test"})

    def test_representations_preserve_geometry_and_shape(self) -> None:
        image = np.zeros((64, 96, 3), dtype=np.uint8)
        cv2.rectangle(image, (10, 12), (80, 50), (255, 255, 255), 2)
        render_reps = _render_representations(image)
        photo_reps = _photo_representations(image)
        self.assertEqual(
            set(render_reps),
            {"render_native", "render_inverted", "render_green", "render_distance"},
        )
        self.assertEqual(set(photo_reps), {"photo_rgb", "photo_gray", "photo_clahe"})
        self.assertTrue(all(value.shape == image.shape for value in render_reps.values()))
        self.assertTrue(all(value.shape == image.shape for value in photo_reps.values()))

    def test_identity_alignment_has_edge_support(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(image, (20, 20), (80, 80), (255, 255, 255), 2)
        context = _edge_context(image, image)
        metrics = _alignment(np.eye(3), *context)
        self.assertGreater(metrics["projected_line_points"], 0)
        self.assertGreater(metrics["edge_support_3px"], 0.5)


if __name__ == "__main__":
    unittest.main()
