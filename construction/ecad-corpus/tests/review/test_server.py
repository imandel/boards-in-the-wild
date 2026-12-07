from __future__ import annotations

import hashlib
import json
import math
import stat
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

from ecad_corpus.review.decisions import DecisionValidationError
from ecad_corpus.review.server import ReviewServerState, make_server
from ecad_corpus.review.session import UNDO_LABEL, build_quick_session, build_table_session

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000a49444154789c6360000000020001e221bc330000000049454e44ae426082"
)

_GEOMETRY_SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"/>'


def _structured_session(root: Path):
    media = root / "structured-media"
    media.mkdir(exist_ok=True)
    (media / "raw.png").write_bytes(_PNG)
    (media / "overlay.png").write_bytes(_PNG)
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
    spec = root / "structured-spec.json"
    spec.write_text(
        json.dumps(
            {
                "schema_version": "review-spec/v1",
                "spec_id": "structured-fixture",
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
                            "key": "occupancy",
                            "title": "Occupancy",
                            "required": True,
                            "options": [{"value": "populated"}, {"value": "unclear"}],
                        },
                        {
                            "key": "mapping",
                            "title": "Mapping",
                            "required": True,
                            "options": [{"value": "correct"}, {"value": "wrong"}],
                        },
                    ],
                    "legend": [{"color": "#ff8c00", "label": "body/housing"}],
                    "context": {"artifact_success_sha256": "a" * 64},
                },
            }
        )
    )
    return build_table_session(table_path=table, spec_path=spec, media_roots={"f": media})


def _geometry_session(root: Path):
    media = root / "geometry-media"
    media.mkdir(exist_ok=True)
    image = media / "crop.svg"
    image.write_bytes(_GEOMETRY_SVG)
    table = root / "geometry.jsonl"
    table.write_text(
        json.dumps(
            {
                "contact_id": "contact-1",
                "crop_uri": "media://g/crop.svg",
                "crop_sha256": hashlib.sha256(_GEOMETRY_SVG).hexdigest(),
                "image_size": [100, 100],
                "cad_land": [[[10, 10], [90, 10], [90, 90], [10, 90]]],
            }
        )
        + "\n"
    )
    spec = root / "geometry-spec.json"
    spec.write_text(
        json.dumps(
            {
                "schema_version": "review-spec/v1",
                "spec_id": "geometry-fixture",
                "task": {"id": "geometry", "subject_type": "crop"},
                "subject": {"id_field": "contact_id"},
                "media": [
                    {
                        "key": "crop",
                        "uri_field": "crop_uri",
                        "sha256_field": "crop_sha256",
                    }
                ],
                "layout": {"mode": "geometry_form"},
                "labels": [{"value": "in_progress"}, {"value": "complete"}],
                "form": {
                    "fields": [
                        {
                            "key": "visibility",
                            "title": "Visibility",
                            "options": [
                                {"value": "visible_complete"},
                                {"value": "visible_partial"},
                                {"value": "not_visible"},
                                {"value": "unclear"},
                            ],
                        },
                        *[
                            {
                                "key": key,
                                "title": title,
                                "options": [
                                    {"value": "visible"},
                                    {"value": "occluded_or_not_visible"},
                                    {"value": "outside_crop"},
                                    {"value": "not_applicable_contact_type"},
                                    {"value": "unclear"},
                                ],
                            }
                            for key, title in (
                                ("root_status", "Root status"),
                                ("tip_status", "Tip status"),
                            )
                        ],
                    ],
                    "context": {"receipt": "fixture"},
                },
                "annotation": {
                    "profile": "visible_contact",
                    "image_media_key": "crop",
                    "image_size_field": "image_size",
                    "reference_polygon_fields": ["cad_land"],
                    "editable_polygon_set_key": "visible_regions",
                    "points": [
                        {"key": "root_xy", "title": "Contact root", "status_field": "root_status"},
                        {"key": "tip_xy", "title": "Contact tip", "status_field": "tip_status"},
                    ],
                    "status_field": "visibility",
                },
            }
        )
    )
    return build_table_session(table_path=table, spec_path=spec, media_roots={"g": media})

def _marker_session(root: Path):
    _geometry_session(root)
    spec_path = root / "geometry-spec.json"
    spec = json.loads(spec_path.read_text())
    spec["spec_id"] = "marker-fixture"
    spec["media"][0].pop("sha256_field")
    spec["form"]["fields"] = [
        {
            "key": "marker_visibility",
            "title": "Marker visibility",
            "options": [
                {"value": "visible"},
                {"value": "not_visible"},
                {"value": "unclear"},
            ],
        }
    ]
    spec["annotation"] = {
        "profile": "point_marker",
        "image_media_key": "crop",
        "image_size_field": "image_size",
        "reference_polygon_fields": ["cad_land"],
        "points": [
            {"key": "marker_xy", "title": "Package marker", "status_field": "marker_visibility"}
        ],
        "status_field": "marker_visibility",
    }
    spec_path.write_text(json.dumps(spec))
    return build_table_session(
        table_path=root / "geometry.jsonl",
        spec_path=spec_path,
        media_roots={"g": root / "geometry-media"},
    )


def _marker_payload(visibility: str | None, point=None, *, include_geometry: bool = True) -> str:
    return json.dumps(
        {
            "schema_version": "geometry-form/v1",
            "fields": ({"marker_visibility": visibility} if visibility is not None else {}),
            "geometry": ({"marker_xy": point} if include_geometry else {}),
            "notes": "",
            "context": {"receipt": "fixture"},
        }
    )


def _geometry_payload(
    visibility: str | None,
    *,
    regions=None,
    root_status: str | None = None,
    root_point=None,
    tip_status: str | None = None,
    tip_point=None,
) -> str:
    return json.dumps(
        {
            "schema_version": "geometry-form/v1",
            "fields": {
                **({"visibility": visibility} if visibility is not None else {}),
                **({"root_status": root_status} if root_status is not None else {}),
                **({"tip_status": tip_status} if tip_status is not None else {}),
            },
            "geometry": {
                "visible_regions": regions or [],
                "root_xy": root_point,
                "tip_xy": tip_point,
            },
            "notes": "",
            "context": {"receipt": "fixture"},
        }
    )


class ReviewServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        for name in ("one.png", "two.png"):
            (root / name).write_bytes(_PNG)
        manifest = root / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "task_id": "server_test",
                    "labels": [
                        {"value": "good", "hotkey": "g"},
                        {"value": "bad", "hotkey": "b"},
                    ],
                    "items": ["one.png", "two.png"],
                }
            )
        )
        self.decisions_root = root / "decisions"
        self.session = build_quick_session(manifest)
        self.server, self.state = make_server(
            self.session, self.decisions_root, host="127.0.0.1", port=0
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def _get(self, path: str) -> tuple[int, bytes, str]:
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}")
        with urllib.request.urlopen(request) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "")

    def _post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())

    def test_full_review_round_trip(self) -> None:
        status, body, content_type = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", content_type)
        self.assertIn(b"ecad review", body)
        self.assertIn(b"let saving = false", body)
        self.assertIn(b"resynced to unresolved item", body)
        # Lowercase label hotkeys must not be shadowed by navigation. In particular,
        # `s` is commonly the wrong-side label, so skip requires Shift+s.
        self.assertIn(b"Shift+s skip", body)
        self.assertIn(b'if (k === "S")', body)
        self.assertNotIn(b'if (k === "s"){ go(1)', body)

        status, body, _ = self._get("/api/session")
        payload = json.loads(body)
        self.assertEqual(payload["task"]["id"], "server_test")
        self.assertEqual(len(payload["items"]), 2)
        self.assertIsNone(payload["items"][0]["label"])
        subject = payload["items"][0]["subject_id"]

        media_url = payload["items"][0]["media"][0]["url"]
        self.assertRegex(media_url, r"^/media/0/image\?v=[0-9a-f]{16}$")
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{media_url}")
        with urllib.request.urlopen(request) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("Content-Type"), "image/png")
            self.assertEqual(response.headers.get("Cache-Control"), "no-store")
            self.assertEqual(response.read(), _PNG)

        # Session media is content-bound even when the spec omitted a declared hash.
        # Replacing bytes keeps the bound URL and makes the media request fail closed.
        self.session.items[0].media[0].path.write_bytes(_PNG + b"revision")
        _, body, _ = self._get("/api/session")
        revised_url = json.loads(body)["items"][0]["media"][0]["url"]
        self.assertEqual(revised_url, media_url)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}{revised_url}")
        self.assertEqual(caught.exception.status, 409)

        saved = self._post(
            "/api/decision", {"subject_id": subject, "label": "good", "comment": "ok"}
        )
        self.assertEqual(saved["revision"], 1)
        self.assertEqual(saved["progress"]["labeled"], 1)

        # Files agents read directly, without any export step.
        log_lines = (self.decisions_root / "decisions.jsonl").read_text().splitlines()
        self.assertEqual(len(log_lines), 1)
        record = json.loads(log_lines[0])
        self.assertEqual((record["subject_id"], record["label"]), (subject, "good"))
        status_payload = json.loads((self.decisions_root / "status.json").read_text())
        self.assertEqual((status_payload["labeled"], status_payload["total"]), (1, 2))
        table = pq.read_table(self.decisions_root / "decisions.parquet").to_pylist()
        self.assertEqual(len(table), 1)
        self.assertEqual(stat.S_IMODE(self.decisions_root.stat().st_mode), 0o2770)
        for path in (
            self.decisions_root / "session.json",
            self.decisions_root / "status.json",
            self.decisions_root / "decisions.jsonl",
            self.decisions_root / "decisions.parquet",
        ):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o660)

        # Undo appends a superseding revision; the subject becomes unresolved again.
        undone = self._post("/api/decision", {"subject_id": subject, "label": UNDO_LABEL})
        self.assertEqual(undone["revision"], 2)
        self.assertEqual(undone["progress"]["labeled"], 0)
        _, body, _ = self._get("/api/session")
        item = json.loads(body)["items"][0]
        self.assertIsNone(item["label"])
        self.assertEqual(item["revision"], 2)

        # Relabel; the append-only log preserves the full history.
        relabeled = self._post("/api/decision", {"subject_id": subject, "label": "bad"})
        self.assertEqual(relabeled["revision"], 3)
        self.assertEqual(len((self.decisions_root / "decisions.jsonl").read_text().splitlines()), 3)

    def test_bound_media_bytes_are_verified_before_serving(self) -> None:
        media = self.session.items[0].media[0]
        _, body, _ = self._get("/api/session")
        url = json.loads(body)["items"][0]["media"][0]["url"]
        self.assertIn(media.actual_sha256[:16], url)
        media.path.write_bytes(_PNG + b"drift")
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}{url}")
        self.assertEqual(caught.exception.status, 409)
        self.assertIn("session-bound SHA-256", json.loads(caught.exception.read())["error"])

    def test_session_manifest_binds_geometry_and_media_hashes(self) -> None:
        manifest = json.loads((self.decisions_root / "session.json").read_text())
        self.assertEqual(manifest["content_fingerprint"], self.session.content_fingerprint())
        self.assertEqual(manifest["content_fingerprint_schema"], "review-session-content/v1")

    def test_invalid_labels_subjects_and_paths_fail_clearly(self) -> None:
        subject = self.session.items[0].subject_id
        for payload, fragment in (
            ({"subject_id": subject, "label": "nope"}, "not defined"),
            ({"subject_id": "ghost", "label": "good"}, "unknown subject"),
        ):
            request = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/decision",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request)
            self.assertEqual(caught.exception.status, 400)
            self.assertIn(fragment, json.loads(caught.exception.read())["error"])
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/media/9/image")
        self.assertEqual(caught.exception.status, 404)

    def test_resume_after_restart_reuses_decisions(self) -> None:
        subject = self.session.items[1].subject_id
        self._post("/api/decision", {"subject_id": subject, "label": "good"})
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

        self.server, self.state = make_server(
            self.session, self.decisions_root, host="127.0.0.1", port=0
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        _, body, _ = self._get("/api/session")
        items = json.loads(body)["items"]
        self.assertEqual(items[1]["label"], "good")
        self.assertEqual(json.loads(body)["progress"]["labeled"], 1)

    def test_point_correspondence_progress_and_payload_validation(self) -> None:
        root = Path(self._tmp.name)
        manifest = root / "points.json"
        manifest.write_text(
            json.dumps(
                {
                    "task_id": "point_test",
                    "layout_mode": "point_correspondence",
                    "labels": [
                        {"value": "in_progress"},
                        {"value": "complete"},
                        {"value": "unusable"},
                    ],
                    "items": [
                        {
                            "id": "relation-1",
                            "media": {"cad": "one.png", "photo": "two.png"},
                        }
                    ],
                }
            )
        )
        session = build_quick_session(manifest)
        server, state = make_server(session, root / "point-decisions", host="127.0.0.1", port=0)
        try:
            payload = {
                "schema_version": "point-correspondence/v1",
                "points": [
                    {
                        "landmark_id": f"landmark-{index}",
                        "cad_x": float(index),
                        "cad_y": float(index + 1),
                        "photo_x": float(index + 2),
                        "photo_y": float(index + 3),
                    }
                    for index in range(4)
                ],
            }
            state.record_decision("relation-1", "in_progress", json.dumps(payload))
            self.assertEqual(state.progress()["unresolved"], 1)
            state.record_decision("relation-1", "complete", json.dumps(payload))
            self.assertEqual(state.progress()["labeled"], 1)
            with self.assertRaisesRegex(ValueError, "four points"):
                state.record_decision(
                    "relation-1",
                    "complete",
                    json.dumps({"schema_version": "point-correspondence/v1", "points": []}),
                )
        finally:
            server.server_close()

    def test_legacy_manifest_can_reopen_only_the_same_non_geometry_session(self) -> None:
        path = self.decisions_root / "session.json"
        manifest = json.loads(path.read_text())
        manifest.pop("content_fingerprint")
        manifest.pop("content_fingerprint_schema")
        path.write_text(json.dumps(manifest))

        ReviewServerState(self.session, self.decisions_root)
        manifest["subjects"] = list(reversed(manifest["subjects"]))
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "different legacy session"):
            ReviewServerState(self.session, self.decisions_root)

    def test_decisions_root_is_bound_to_one_session(self) -> None:
        other_root = Path(self._tmp.name) / "other"
        (Path(self._tmp.name) / "three.png").write_bytes(_PNG)
        manifest = Path(self._tmp.name) / "other.json"
        manifest.write_text(
            json.dumps(
                {
                    "task_id": "different_task",
                    "labels": [{"value": "good"}],
                    "items": ["three.png"],
                }
            )
        )
        other_session = build_quick_session(manifest)
        with self.assertRaisesRegex(ValueError, "different session"):
            make_server(other_session, self.decisions_root, host="127.0.0.1", port=0)
        server, _ = make_server(other_session, other_root, host="127.0.0.1", port=0)
        server.server_close()


class GeometryFormServerTests(unittest.TestCase):
    def test_valid_visible_geometry_appends_partial_and_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = ReviewServerState(_geometry_session(root), root / "decisions")
            regions = [[[10, 10], [80, 10], [80, 80], [10, 80]]]
            payload = _geometry_payload(
                "visible_complete",
                regions=regions,
                root_status="visible",
                root_point=[10, 10],
                tip_status="visible",
                tip_point=[70, 70],
            )
            state.record_decision("contact-1", "in_progress", payload)
            self.assertEqual(state.progress()["labeled"], 0)
            complete = state.record_decision("contact-1", "complete", payload)
            self.assertEqual(complete.revision, 2)
            self.assertEqual(state.progress()["labeled"], 1)
            session_payload = state.session_payload()
            self.assertEqual(session_payload["form"]["schema_version"], "geometry-form/v1")
            self.assertEqual(session_payload["annotation"]["status_field"], "visibility")
            self.assertEqual(
                session_payload["annotation"]["points"],
                [
                    {"key": "root_xy", "title": "Contact root", "status_field": "root_status"},
                    {"key": "tip_xy", "title": "Contact tip", "status_field": "tip_status"},
                ],
            )
            self.assertEqual(session_payload["items"][0]["geometry"]["image_size"], [100, 100])

    def test_marker_profile_accepts_only_one_point_and_no_polygon_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = ReviewServerState(_marker_session(root), root / "decisions")
            annotation = state.session_payload()["annotation"]
            self.assertEqual(annotation["profile"], "point_marker")
            self.assertEqual(annotation["status_field"], "marker_visibility")
            self.assertNotIn("editable_polygon_set_key", annotation)
            self.assertEqual(annotation["reference_polygon_fields"], ["cad_land"])

            state.record_decision(
                "contact-1", "in_progress", _marker_payload("visible", include_geometry=False)
            )
            with self.assertRaisesRegex(DecisionValidationError, "missing geometry keys"):
                state.record_decision(
                    "contact-1", "complete", _marker_payload("visible", include_geometry=False)
                )
            state.record_decision(
                "contact-1", "complete", _marker_payload("visible", [25, 40])
            )
            with self.assertRaisesRegex(DecisionValidationError, "visible marker requires"):
                state.record_decision("contact-1", "complete", _marker_payload("visible"))
            state.record_decision(
                "contact-1", "complete", _marker_payload("not_visible")
            )
            with self.assertRaisesRegex(DecisionValidationError, "geometry keys"):
                payload = json.loads(_marker_payload("visible", [25, 40]))
                payload["geometry"]["visible_regions"] = []
                state.record_decision("contact-1", "in_progress", json.dumps(payload))
            with self.assertRaisesRegex(DecisionValidationError, "requires visible status"):
                state.record_decision(
                    "contact-1", "complete", _marker_payload("unclear", [1, 1])
                )

    def test_conditional_visibility_rules_reject_stale_or_incomplete_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = ReviewServerState(_geometry_session(root), root / "decisions")
            in_progress = json.loads(_geometry_payload(None))
            in_progress["geometry"] = {}
            state.record_decision("contact-1", "in_progress", json.dumps(in_progress))
            state.record_decision(
                "contact-1",
                "in_progress",
                _geometry_payload(None, root_status="visible"),
            )
            state.record_decision(
                "contact-1", "in_progress", _geometry_payload("not_visible")
            )
            state.record_decision("contact-1", "in_progress", _geometry_payload("unclear"))
            polygon = [[[10, 10], [80, 10], [10, 80]]]
            with self.assertRaisesRegex(DecisionValidationError, "two visible points"):
                state.record_decision(
                    "contact-1",
                    "complete",
                    _geometry_payload(
                        "visible_complete",
                        regions=polygon,
                        root_status="visible",
                        tip_status="visible",
                    ),
                )
            with self.assertRaisesRegex(DecisionValidationError, "stale geometry"):
                state.record_decision(
                    "contact-1",
                    "complete",
                    _geometry_payload(
                        "not_visible",
                        regions=polygon,
                        root_status="occluded_or_not_visible",
                        tip_status="outside_crop",
                    ),
                )
            partial = _geometry_payload(
                "visible_partial",
                regions=polygon,
                root_status="visible",
                root_point=[20, 20],
                tip_status="occluded_or_not_visible",
            )
            state.record_decision("contact-1", "complete", partial)
            with self.assertRaisesRegex(DecisionValidationError, "non-visible point status"):
                state.record_decision(
                    "contact-1",
                    "complete",
                    _geometry_payload(
                        "visible_partial",
                        regions=polygon,
                        root_status="visible",
                        root_point=[20, 20],
                        tip_status="visible",
                        tip_point=[25, 25],
                    ),
                )
            hidden = _geometry_payload(
                "not_visible",
                root_status="outside_crop",
                tip_status="not_applicable_contact_type",
            )
            state.record_decision("contact-1", "complete", hidden)
            with self.assertRaisesRegex(DecisionValidationError, "visible point status"):
                state.record_decision(
                    "contact-1",
                    "in_progress",
                    _geometry_payload(
                        "not_visible", root_status="visible", tip_status="outside_crop"
                    ),
                )
            state.record_decision(
                "contact-1",
                "complete",
                _geometry_payload("unclear", root_status="unclear", tip_status="unclear"),
            )
            with self.assertRaisesRegex(DecisionValidationError, "stale point statuses"):
                state.record_decision(
                    "contact-1",
                    "in_progress",
                    _geometry_payload(
                        "unclear", root_status="unclear", tip_status="outside_crop"
                    ),
                )
            with self.assertRaisesRegex(DecisionValidationError, "invalid option"):
                state.record_decision(
                    "contact-1",
                    "in_progress",
                    _geometry_payload(
                        "visible_partial",
                        regions=polygon,
                        root_status="not_visible",
                        tip_status="outside_crop",
                    ),
                )

            old_shape = json.loads(
                _geometry_payload(
                    "visible_partial",
                    regions=polygon,
                    root_status="visible",
                    root_point=[20, 20],
                    tip_status="outside_crop",
                )
            )
            old_shape["geometry"]["root_xy"] = {
                "status": "visible",
                "point": [20, 20],
            }
            with self.assertRaisesRegex(DecisionValidationError, "must be an"):
                state.record_decision("contact-1", "in_progress", json.dumps(old_shape))

    def test_coordinates_polygons_and_payload_size_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = ReviewServerState(_geometry_session(root), root / "decisions")
            cases = (
                (
                    _geometry_payload(
                        "visible_complete",
                        regions=[[[True, 1], [10, 1], [10, 10]]],
                        root_status="visible",
                        root_point=[2, 2],
                        tip_status="visible",
                        tip_point=[3, 3],
                    ),
                    "finite non-boolean",
                ),
                (
                    _geometry_payload(
                        "visible_complete",
                        regions=[[[0, 0], [101, 0], [0, 10]]],
                        root_status="visible",
                        root_point=[2, 2],
                        tip_status="visible",
                        tip_point=[3, 3],
                    ),
                    "pixel-edge bounds",
                ),
                (
                    _geometry_payload(
                        "visible_complete",
                        regions=[[[0, 0], [1, 1], [2, 2]]],
                        root_status="visible",
                        root_point=[1, 1],
                        tip_status="visible",
                        tip_point=[1, 1],
                    ),
                    "positive area",
                ),
                (
                    _geometry_payload(
                        "visible_complete",
                        regions=[[[10, 10], [40, 40], [10, 40], [40, 10], [60, 30]]],
                        root_status="visible",
                        root_point=[20, 20],
                        tip_status="visible",
                        tip_point=[30, 30],
                    ),
                    "self-intersect",
                ),
                (
                    _geometry_payload(
                        "visible_complete",
                        regions=[[[10, 10], [40, 10], [10, 40]]],
                        root_status="visible",
                        root_point=[20, 20],
                        tip_status="visible",
                        tip_point=[90, 90],
                    ),
                    "polygon union",
                ),
            )
            for payload, message in cases:
                with (
                    self.subTest(message=message),
                    self.assertRaisesRegex(DecisionValidationError, message),
                ):
                    state.record_decision("contact-1", "in_progress", payload)
            oversized = _geometry_payload(None)[:-1] + ',"padding":"' + "x" * 1_000_000 + '"}'
            with self.assertRaisesRegex(DecisionValidationError, "bounded JSON payload"):
                state.record_decision("contact-1", "in_progress", oversized)

    def test_session_fingerprint_rejects_geometry_or_media_hash_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = _geometry_session(root)
            decisions = root / "decisions"
            ReviewServerState(session, decisions)
            session.items[0].geometry["cad_land"] = [[[0, 0], [2, 0], [0, 2]]]
            with self.assertRaisesRegex(ValueError, "content fingerprint changed"):
                ReviewServerState(session, decisions)

            second_root = root / "second"
            second_root.mkdir()
            second = _geometry_session(second_root)
            second_decisions = root / "second-decisions"
            ReviewServerState(second, second_decisions)
            object.__setattr__(second.items[0].media[0], "actual_sha256", "f" * 64)
            with self.assertRaisesRegex(ValueError, "content fingerprint changed"):
                ReviewServerState(second, second_decisions)

    def test_region_and_vertex_limits_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = ReviewServerState(_geometry_session(root), root / "decisions")
            triangle = [[1, 1], [2, 1], [1, 2]]
            with self.assertRaisesRegex(DecisionValidationError, "too large"):
                state.record_decision(
                    "contact-1",
                    "in_progress",
                    _geometry_payload(None, regions=[triangle] * 65),
                )
            oversized_region = [
                [
                    50 + 40 * math.cos(index * 2 * math.pi / 513),
                    50 + 40 * math.sin(index * 2 * math.pi / 513),
                ]
                for index in range(513)
            ]
            with self.assertRaisesRegex(DecisionValidationError, "too many vertices"):
                state.record_decision(
                    "contact-1",
                    "in_progress",
                    _geometry_payload(None, regions=[oversized_region]),
                )


class StructuredFormServerTests(unittest.TestCase):
    def payload(self, fields):
        return json.dumps(
            {
                "schema_version": "structured-form/v1",
                "fields": fields,
                "notes": "independent review",
                "context": {"artifact_success_sha256": "a" * 64},
            },
            sort_keys=True,
        )

    def test_partial_forms_append_but_only_complete_forms_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = ReviewServerState(
                _structured_session(root), root / "decisions", reviewer_id="r"
            )
            partial = state.record_decision(
                "crop-1", "in_progress", self.payload({"occupancy": "populated"})
            )
            self.assertEqual(partial.revision, 1)
            self.assertEqual(state.progress()["labeled"], 0)
            with self.assertRaisesRegex(DecisionValidationError, "missing required fields"):
                state.record_decision(
                    "crop-1", "complete", self.payload({"occupancy": "populated"})
                )
            with self.assertRaisesRegex(DecisionValidationError, "invalid option"):
                state.record_decision("crop-1", "in_progress", self.payload({"occupancy": "maybe"}))
            wrong_context = json.loads(self.payload({"occupancy": "populated"}))
            wrong_context["context"] = {"artifact_success_sha256": "b" * 64}
            with self.assertRaisesRegex(DecisionValidationError, "differs"):
                state.record_decision("crop-1", "in_progress", json.dumps(wrong_context))
            complete = state.record_decision(
                "crop-1",
                "complete",
                self.payload({"occupancy": "populated", "mapping": "correct"}),
            )
            self.assertEqual(complete.revision, 2)
            self.assertEqual(state.progress()["labeled"], 1)
            form = state.session_payload()["form"]
            self.assertEqual(form["legend"][0]["label"], "body/housing")
            self.assertEqual(form["context"]["artifact_success_sha256"], "a" * 64)

    def test_legacy_non_geometry_manifest_reopens_after_strict_identity_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = _structured_session(root)
            decisions = root / "decisions"
            ReviewServerState(session, decisions)
            manifest_path = decisions / "session.json"
            legacy = json.loads(manifest_path.read_text())
            legacy.pop("content_fingerprint")
            legacy.pop("content_fingerprint_schema")
            manifest_path.write_text(json.dumps(legacy))

            ReviewServerState(session, decisions)
            self.assertEqual(json.loads(manifest_path.read_text()), legacy)
            tampered = dict(legacy)
            tampered["subjects"] = ["other"]
            manifest_path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "legacy non-geometry"):
                ReviewServerState(session, decisions)

    def test_geometry_manifest_without_fingerprint_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = _geometry_session(root)
            decisions = root / "decisions"
            ReviewServerState(session, decisions)
            manifest_path = decisions / "session.json"
            manifest = json.loads(manifest_path.read_text())
            manifest.pop("content_fingerprint")
            manifest.pop("content_fingerprint_schema")
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "require a content fingerprint"):
                ReviewServerState(session, decisions)

    def test_append_authority_survives_derived_output_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = _structured_session(root)
            decisions = root / "decisions"
            state = ReviewServerState(session, decisions, reviewer_id="r")

            def fail_refresh() -> None:
                raise OSError("simulated derived-output failure")

            state.refresh_outputs = fail_refresh  # type: ignore[method-assign]
            with self.assertRaisesRegex(OSError, "simulated"):
                state.record_decision(
                    "crop-1", "in_progress", self.payload({"occupancy": "unclear"})
                )
            self.assertEqual(len(state.log.records()), 1)
            restarted = ReviewServerState(session, decisions, reviewer_id="r")
            recovered = restarted.current_decisions()["crop-1"]
            self.assertEqual(recovered.label, "in_progress")
            self.assertEqual(json.loads(recovered.comment)["fields"], {"occupancy": "unclear"})

    def test_client_has_structured_controls_and_immediate_partial_save(self) -> None:
        client = (Path(__file__).parents[2] / "src/ecad_corpus/review/client.html").read_text()
        self.assertIn("function renderStructuredControls", client)
        self.assertIn("saveStructured(false)", client)
        self.assertIn("notes.oninput", client)
        self.assertIn("complete.disabled=!structuredReady()", client)
        self.assertIn("Overlay legend", client)
        self.assertIn("structuredMode() && saving", client)
        self.assertIn("complete && formQueuedSave === null", client)


if __name__ == "__main__":
    unittest.main()
