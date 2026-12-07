from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.photo_challenges import (
    PhotoChallengeInputs,
    build_examples,
    build_photo_challenge_run,
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PhotoChallengeTests(unittest.TestCase):
    def fixture(self, root: Path) -> PhotoChallengeInputs:
        media = root / "generated"
        media.mkdir()
        for name in ("xfeat.jpg", "full.jpg", "focused.jpg", "0000.jpg", "0007_combo.jpg"):
            (media / name).write_bytes(b"generated-review-media")

        decisions = root / "decisions.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "subject_id": "attempt-1",
                        "revision": 1,
                        "created_at": "2026-01-01T00:00:00Z",
                        "decision_id": "decision-1",
                        "label": "bare_or_unpopulated",
                        "comment": "populated board is on the left half",
                    },
                    {
                        "subject_id": "attempt-1",
                        "revision": 2,
                        "created_at": "2026-01-01T00:00:01Z",
                        "decision_id": "decision-2",
                        "label": "bare_or_unpopulated",
                        "comment": "crop to populated left half",
                    },
                ]
            ),
            decisions,
        )
        manifest = root / "xfeat.json"
        manifest.write_text(
            json.dumps(
                {
                    "items": [
                        {
                            "id": "attempt-1",
                            "media": {"overlay": str(media / "xfeat.jpg")},
                            "metadata": {
                                "pair_id": "pair-1",
                                "design_id": "design-x",
                                "score": 12.5,
                                "side": "B",
                            },
                        }
                    ]
                }
            )
        )
        crops = root / "crops.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "qa_card": 7,
                        "match_candidate_id": "candidate-7",
                        "source_review": "audit",
                        "source_design": "design-crop",
                        "status": "requested_not_applied",
                        "reason": "mixed bare and populated",
                        "note": "left half",
                        "crop_instruction": "left_half",
                        "side": "F",
                        "source_photo_path": "/protected/photo.jpg",
                    }
                ]
            ),
            crops,
        )
        audit = root / "audit"
        (audit / "assets").mkdir(parents=True)
        (audit / "assets" / "0007_combo.jpg").write_bytes(b"combo")

        overrides = root / "overrides.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "photo_prefilter_override_id": "override-full",
                        "photo_prefilter_id": "prefilter-full",
                        "file_id": "file-full",
                        "image_asset_id": "image-full",
                        "design_id": "design-full",
                        "override_decision": "MATCH_CANDIDATE",
                        "model_decision": "REJECT",
                        "model_reject_type": "BARE_UNPOPULATED_PCB",
                        "model_confidence": 1.0,
                        "feedback_source": "full_balanced_v4_accept_feedback_v2",
                        "override_reason": "human keep",
                        "feedback_notes": "populated",
                        "source_photo_path": "/registered/source/protected.jpg",
                        "image_path": "/registered/source/protected.jpg",
                    },
                    {
                        "photo_prefilter_override_id": "override-focused",
                        "photo_prefilter_id": "prefilter-focused",
                        "file_id": "file-focused",
                        "image_asset_id": "image-focused",
                        "design_id": "design-focused",
                        "override_decision": "REJECT",
                        "model_decision": "MATCH_CANDIDATE",
                        "model_reject_type": "",
                        "model_confidence": 0.9,
                        "feedback_source": "focused_feedback_v1",
                        "override_reason": "human reject",
                        "feedback_notes": "not a board",
                        "source_photo_path": "/protected/focused.jpg",
                        "image_path": "/protected/focused.jpg",
                    },
                    {
                        "photo_prefilter_override_id": "override-blocked",
                        "photo_prefilter_id": "prefilter-blocked",
                        "file_id": "file-blocked",
                        "image_asset_id": "image-blocked",
                        "design_id": "design-blocked",
                        "override_decision": "MATCH_CANDIDATE",
                        "model_decision": "REJECT",
                        "model_reject_type": "ECAD_RENDER_LAYOUT",
                        "model_confidence": 0.8,
                        "feedback_source": "legacy_final_coco_blocked_review_keep_v1",
                        "override_reason": "human keep",
                        "feedback_notes": "usable",
                        "source_photo_path": "/protected/blocked.jpg",
                        "image_path": "/protected/blocked.jpg",
                    },
                ]
            ),
            overrides,
        )
        full_root = root / "full"
        focused_root = root / "focused"
        blocked_root = root / "blocked"
        (full_root / "thumbs").mkdir(parents=True)
        (focused_root / "thumbs").mkdir(parents=True)
        (blocked_root / "thumbs").mkdir(parents=True)
        (full_root / "thumbs" / "full.jpg").write_bytes(b"full")
        (focused_root / "thumbs" / "focused.jpg").write_bytes(b"focused")
        (blocked_root / "thumbs" / "0000.jpg").write_bytes(b"blocked")
        full_rows = root / "full.csv"
        focused_rows = root / "focused.csv"
        blocked_rows = root / "blocked.csv"
        write_csv(
            full_rows,
            [{"review_id": "prefilter-full", "thumb": "thumbs/full.jpg", "file_id": "x"}],
        )
        write_csv(
            focused_rows,
            [{"review_id": "FDB1", "thumb": "thumbs/focused.jpg", "file_id": "file-focused"}],
        )
        write_csv(blocked_rows, [{"source_photo_path": "/protected/blocked.jpg"}])
        return PhotoChallengeInputs(
            xfeat_decisions=decisions,
            xfeat_manifest=manifest,
            crop_requests=crops,
            vlm_overrides=overrides,
            full_vlm_review_rows=full_rows,
            full_vlm_review_root=full_root,
            focused_vlm_review_rows=focused_rows,
            focused_vlm_review_root=focused_root,
            blocked_rows=blocked_rows,
            blocked_review_root=blocked_root,
            stratified_audit_root=audit,
        )

    def test_builds_task_separated_examples_using_generated_media_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inputs = self.fixture(Path(directory))
            rows = build_examples(inputs)
        self.assertEqual(len(rows), 5)
        self.assertEqual(
            {row["category"] for row in rows},
            {
                "mixed_or_partial_scene_comment",
                "explicit_populated_region_crop",
                "vlm_false_reject",
                "vlm_false_accept",
            },
        )
        self.assertTrue(all(row["media_available"] for row in rows))
        comment = next(
            row for row in rows if row["evidence_source"] == "xfeat_near_miss_human_comment"
        )
        self.assertIn("crop", comment["comment"])

    def test_atomic_run_is_a_verified_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = self.fixture(root)
            output = root / "out"
            first = build_photo_challenge_run(inputs, output)
            second = build_photo_challenge_run(inputs, output)
            self.assertEqual(first, second)
            self.assertEqual(first["rows"], 5)
            self.assertTrue((output / "examples.parquet").is_file())
            self.assertTrue((output / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
