from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.review.session import (
    ReviewSessionError,
    _content_sha256,
    build_quick_session,
    build_table_session,
)

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000a49444154789c6360000000020001e221bc330000000049454e44ae426082"
)


def _write_media(directory: Path, *names: str) -> list[Path]:
    paths = []
    for name in names:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".svg"):
            path.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 4 4"/>')
        else:
            path.write_bytes(_PNG)
        paths.append(path)
    return paths


class QuickSessionTests(unittest.TestCase):
    def test_path_items_build_a_deterministic_single_image_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media = _write_media(root, "a.svg", "b.png")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "task_id": "outline_review",
                        "labels": [
                            {"value": "good", "hotkey": "g"},
                            {"value": "bad", "hotkey": "b"},
                        ],
                        "items": [str(media[0]), "b.png"],
                    }
                )
            )
            first = build_quick_session(manifest)
            second = build_quick_session(manifest)
            self.assertEqual(first.spec.task_id, "outline_review")
            self.assertEqual(first.spec.mode, "single_image")
            self.assertEqual(len(first.items), 2)
            self.assertEqual(
                [item.subject_id for item in first.items],
                [item.subject_id for item in second.items],
            )
            self.assertTrue(all(item.subject_id.startswith("quick_") for item in first.items))
            self.assertEqual(first.items[0].media[0].content_type, "image/svg+xml")
            self.assertEqual(first.items[1].media[0].content_type, "image/png")

    def test_grouped_media_items_become_side_by_side(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_media(root, "overlay.svg", "photo.png")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "labels": [{"value": "good"}],
                        "items": [
                            {
                                "id": "board-1",
                                "media": {"overlay": "overlay.svg", "photo": "photo.png"},
                                "metadata": {"design": "d1"},
                            }
                        ],
                    }
                )
            )
            session = build_quick_session(manifest)
            self.assertEqual(session.spec.mode, "side_by_side")
            self.assertEqual(session.items[0].subject_id, "board-1")
            self.assertEqual([m.key for m in session.items[0].media], ["overlay", "photo"])
            self.assertEqual(session.items[0].metadata["design"], "d1")

    def test_missing_media_and_duplicates_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "m.json").write_text(
                json.dumps({"labels": [{"value": "good"}], "items": ["missing.png"]})
            )
            with self.assertRaisesRegex(ReviewSessionError, "does not exist"):
                build_quick_session(root / "m.json")
            media = _write_media(root, "a.png")
            (root / "dup.json").write_text(
                json.dumps({"labels": [{"value": "good"}], "items": [str(media[0]), str(media[0])]})
            )
            with self.assertRaisesRegex(ReviewSessionError, "duplicate subject"):
                build_quick_session(root / "dup.json")


class TableSessionTests(unittest.TestCase):
    def test_parquet_rows_resolve_media_roots_and_sorting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_media(root, "media/x.png", "media/y.png")
            spec_path = root / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "schema_version": "review-spec/v1",
                        "spec_id": "table-test",
                        "task": {"id": "table_task", "subject_type": "asset"},
                        "subject": {"id_field": "subject_id"},
                        "media": [{"key": "image", "uri_field": "image_uri"}],
                        "layout": {"mode": "single_image"},
                        "labels": [{"value": "good", "hotkey": "g"}],
                        "metadata": ["stratum"],
                        "ordering": {"sort": [{"field": "stratum", "direction": "desc"}]},
                    }
                )
            )
            table = root / "rows.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "subject_id": "s1",
                            "image_uri": "media://m/x.png",
                            "stratum": "alpha",
                        },
                        {
                            "subject_id": "s2",
                            "image_uri": "media://m/y.png",
                            "stratum": "beta",
                        },
                    ]
                ),
                table,
            )
            session = build_table_session(
                table_path=table,
                spec_path=spec_path,
                media_roots={"m": root / "media"},
            )
            self.assertEqual([item.subject_id for item in session.items], ["s2", "s1"])
            self.assertTrue(session.items[0].media[0].path.name == "y.png")

    def test_media_digest_cache_is_keyed_by_resolved_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "image.bin"
            image.write_bytes(b"first")
            cache: dict[Path, str] = {}
            digest = _content_sha256(image, cache)
            image.write_bytes(b"second")
            self.assertEqual(_content_sha256(root / "." / "image.bin", cache), digest)
            self.assertEqual(len(cache), 1)

    def test_session_retains_expected_media_hash_and_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = _write_media(root, "media/x.png")[0]
            expected = hashlib.sha256(image.read_bytes()).hexdigest()
            spec_path = root / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "schema_version": "review-spec/v1",
                        "spec_id": "bound-test",
                        "task": {"id": "bound", "subject_type": "asset"},
                        "subject": {"id_field": "subject_id"},
                        "media": [
                            {
                                "key": "image",
                                "uri_field": "image_uri",
                                "sha256_field": "image_sha256",
                            }
                        ],
                        "layout": {"mode": "single_image"},
                        "geometry": {"land": "land_polygons"},
                        "labels": [{"value": "good"}],
                    }
                )
            )
            table = root / "rows.jsonl"
            table.write_text(
                json.dumps(
                    {
                        "subject_id": "s1",
                        "image_uri": "media://m/x.png",
                        "image_sha256": expected,
                        "land_polygons": [[[0, 0], [1, 0], [0, 1]]],
                    }
                )
                + "\n"
            )
            session = build_table_session(
                table_path=table, spec_path=spec_path, media_roots={"m": root / "media"}
            )
            self.assertEqual(session.items[0].media[0].actual_sha256, expected)
            self.assertEqual(session.items[0].media[0].expected_sha256, expected)
            self.assertEqual(session.items[0].geometry["land_polygons"], [[[0, 0], [1, 0], [0, 1]]])
            self.assertRegex(session.content_fingerprint(), r"^[0-9a-f]{64}$")
            self.assertEqual(session.content_fingerprint(), session.content_fingerprint())
            bound = session.content_fingerprint()
            session.items[0].metadata["changed"] = True
            self.assertNotEqual(bound, session.content_fingerprint())
            session.items[0].metadata.pop("changed")
            object.__setattr__(session.items[0], "rank", 7)
            self.assertNotEqual(bound, session.content_fingerprint())
            object.__setattr__(session.items[0], "rank", None)
            first_fingerprint = session.content_fingerprint()
            self.assertNotEqual(
                first_fingerprint,
                replace(
                    session,
                    items=(replace(session.items[0], metadata={"review": "changed"}),),
                ).content_fingerprint(),
            )
            self.assertNotEqual(
                first_fingerprint,
                replace(
                    session,
                    items=(replace(session.items[0], rank=7),),
                ).content_fingerprint(),
            )
            changed_bytes = image.read_bytes() + b"changed"
            image.write_bytes(changed_bytes)
            table.write_text(
                json.dumps(
                    {
                        "subject_id": "s1",
                        "image_uri": "media://m/x.png",
                        "image_sha256": hashlib.sha256(changed_bytes).hexdigest(),
                        "land_polygons": [[[0, 0], [2, 0], [0, 2]]],
                    }
                )
                + "\n"
            )
            changed = build_table_session(
                table_path=table, spec_path=spec_path, media_roots={"m": root / "media"}
            )
            self.assertNotEqual(first_fingerprint, changed.content_fingerprint())

            row = json.loads(table.read_text())
            row["image_sha256"] = "b" * 64
            table.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ReviewSessionError, "declared SHA-256"):
                build_table_session(
                    table_path=table,
                    spec_path=spec_path,
                    media_roots={"m": root / "media"},
                )

    def test_structured_form_table_session_preserves_generic_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_media(root, "media/raw.png", "media/overlay.png")
            spec_path = root / "structured.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "schema_version": "review-spec/v1",
                        "spec_id": "structured-session",
                        "task": {"id": "structured", "subject_type": "crop"},
                        "subject": {"id_field": "crop_id"},
                        "media": [
                            {"key": "raw", "uri_field": "raw_uri"},
                            {"key": "overlay", "uri_field": "overlay_uri"},
                        ],
                        "layout": {"mode": "structured_form"},
                        "labels": [{"value": "in_progress"}, {"value": "complete"}],
                        "form": {
                            "fields": [
                                {
                                    "key": "mapping",
                                    "required": True,
                                    "options": [{"value": "correct"}, {"value": "wrong"}],
                                }
                            ],
                            "context": {"receipt": "abc"},
                        },
                    }
                )
            )
            table = root / "structured.jsonl"
            table.write_text(
                json.dumps(
                    {
                        "crop_id": "crop-1",
                        "raw_uri": "media://f/raw.png",
                        "overlay_uri": "media://f/overlay.png",
                    }
                )
                + "\n"
            )
            session = build_table_session(
                table_path=table,
                spec_path=spec_path,
                media_roots={"f": root / "media"},
            )
            self.assertEqual(session.spec.mode, "structured_form")
            self.assertEqual(session.spec.form_fields[0].key, "mapping")
            self.assertEqual([media.key for media in session.items[0].media], ["raw", "overlay"])
            self.assertTrue(all(media.actual_sha256 for media in session.items[0].media))
            self.assertTrue(
                all(media.expected_sha256 is None for media in session.items[0].media)
            )

    def test_uri_escaping_root_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_media(root, "media/x.png")
            (root / "escape.png").write_bytes(_PNG)
            spec_path = root / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "schema_version": "review-spec/v1",
                        "spec_id": "escape-test",
                        "task": {"id": "t", "subject_type": "asset"},
                        "subject": {"id_field": "subject_id"},
                        "media": [{"key": "image", "uri_field": "image_uri"}],
                        "layout": {"mode": "single_image"},
                        "labels": [{"value": "good"}],
                    }
                )
            )
            table = root / "rows.jsonl"
            table.write_text(
                json.dumps({"subject_id": "s1", "image_uri": "media://m/../escape.png"}) + "\n"
            )
            with self.assertRaisesRegex(ReviewSessionError, "escapes its root"):
                build_table_session(
                    table_path=table, spec_path=spec_path, media_roots={"m": root / "media"}
                )


if __name__ == "__main__":
    unittest.main()
