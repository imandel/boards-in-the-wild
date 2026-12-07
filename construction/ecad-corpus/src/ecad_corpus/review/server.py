"""Keyboard-first review server over the canonical spec/decision contracts.

The server owns all persistence: an append-only ``decisions.jsonl`` write authority, a
deterministic ``decisions.parquet`` projection, and an atomically replaced
``status.json`` progress snapshot. Agents consume those files directly from the session
directory; no browser storage or manual export step is authoritative.

Media are streamed only by ``(subject index, media key)`` lookup into paths that were
resolved at session-build time, so nothing outside the reviewed rows is ever servable.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

from .decisions import (
    DecisionLog,
    DecisionRecord,
    DecisionValidationError,
    ParquetUnavailableError,
    compact_to_parquet,
)
from .session import UNDO_LABEL, ReviewSession, SessionItem
from .spec import (
    GEOMETRY_FORM_PAYLOAD_VERSION,
    GEOMETRY_VISIBILITY_VALUES,
    POINT_MARKER_VISIBILITY_VALUES,
    STRUCTURED_FORM_COMPLETE_LABEL,
    STRUCTURED_FORM_PARTIAL_LABEL,
    ReviewSpec,
)

PARQUET_INTERVAL_S = 15.0
SERVER_VERSION = "review-server/v1"
POINT_PAYLOAD_VERSION = "point-correspondence/v1"
POINT_FINAL_LABELS = frozenset({"complete", "unusable"})
STRUCTURED_FORM_PAYLOAD_VERSION = "structured-form/v1"
MAX_DECISION_BODY_BYTES = 1_100_000
MAX_GEOMETRY_PAYLOAD_BYTES = 1_000_000
MAX_GEOMETRY_REGIONS = 64
MAX_GEOMETRY_VERTICES_PER_REGION = 512
MAX_GEOMETRY_VERTICES = 4096


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _atomic_write(path: Path, payload: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.chmod(temporary, 0o660)
    os.replace(temporary, path)


def _validate_point_payload(label: str, comment: str | None) -> None:
    if label == "unusable":
        return
    if label not in {"in_progress", "complete"}:
        raise DecisionValidationError(
            "point-correspondence decisions must be in_progress, complete, or unusable"
        )
    if not comment:
        raise DecisionValidationError("point-correspondence decisions require a JSON payload")
    try:
        payload = json.loads(comment)
    except json.JSONDecodeError as exc:
        raise DecisionValidationError("point-correspondence payload is not valid JSON") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != POINT_PAYLOAD_VERSION:
        raise DecisionValidationError(
            f"point-correspondence payload must use {POINT_PAYLOAD_VERSION}"
        )
    points = payload.get("points")
    if not isinstance(points, list):
        raise DecisionValidationError("point-correspondence payload.points must be a list")
    if label == "complete" and len(points) < 4:
        raise DecisionValidationError("complete point-correspondence decisions require four points")
    landmark_ids = []
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise DecisionValidationError(f"point-correspondence points[{index}] must be an object")
        landmark_id = point.get("landmark_id")
        if not isinstance(landmark_id, str) or not landmark_id:
            raise DecisionValidationError(
                f"point-correspondence points[{index}].landmark_id must be text"
            )
        landmark_ids.append(landmark_id)
        for field in ("cad_x", "cad_y", "photo_x", "photo_y"):
            value = point.get(field)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise DecisionValidationError(
                    f"point-correspondence points[{index}].{field} must be finite and nonnegative"
                )
    if len(set(landmark_ids)) != len(landmark_ids):
        raise DecisionValidationError("point-correspondence landmark IDs must be unique")


def validate_structured_form_payload(spec: ReviewSpec, label: str, comment: str | None) -> None:
    """Validate one structured-form decision without reading or mutating server state."""

    if label not in {STRUCTURED_FORM_PARTIAL_LABEL, STRUCTURED_FORM_COMPLETE_LABEL}:
        raise DecisionValidationError("structured-form decisions must be in_progress or complete")
    if not comment:
        raise DecisionValidationError("structured-form decisions require a JSON payload")
    try:
        payload = json.loads(comment)
    except json.JSONDecodeError as exc:
        raise DecisionValidationError("structured-form payload is not valid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {
        "schema_version",
        "fields",
        "notes",
        "context",
    }:
        raise DecisionValidationError("structured-form payload fields are invalid")
    if payload["schema_version"] != STRUCTURED_FORM_PAYLOAD_VERSION:
        raise DecisionValidationError(
            f"structured-form payload must use {STRUCTURED_FORM_PAYLOAD_VERSION}"
        )
    fields, notes = payload["fields"], payload["notes"]
    if not isinstance(fields, dict) or not isinstance(notes, str) or len(notes) > 10_000:
        raise DecisionValidationError("structured-form fields or notes are invalid")
    definitions = {field.key: field for field in spec.form_fields}
    if not set(fields).issubset(definitions):
        raise DecisionValidationError("structured-form payload contains an unknown field")
    for key, value in fields.items():
        if not isinstance(value, str) or value not in {
            option.value for option in definitions[key].options
        }:
            raise DecisionValidationError(f"structured-form field {key!r} has an invalid option")
    if payload["context"] != dict(spec.form_context):
        raise DecisionValidationError(
            "structured-form payload context differs from its review spec"
        )
    missing = [
        field.key for field in spec.form_fields if field.required and field.key not in fields
    ]
    if label == STRUCTURED_FORM_COMPLETE_LABEL and missing:
        raise DecisionValidationError(
            f"complete structured form is missing required fields: {missing}"
        )


def _image_size(item: SessionItem, field: str) -> tuple[float, float]:
    value = item.geometry.get(field)
    if isinstance(value, dict) and set(value) == {"width", "height"}:
        value = [value["width"], value["height"]]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise DecisionValidationError(
            f"geometry image size field {field!r} must be [width, height]"
        )
    width, height = value
    if any(
        not isinstance(dimension, (int, float))
        or isinstance(dimension, bool)
        or not math.isfinite(dimension)
        or dimension <= 0
        for dimension in (width, height)
    ):
        raise DecisionValidationError("geometry image dimensions must be finite and positive")
    return float(width), float(height)


def _coordinate(value: Any, width: float, height: float, context: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise DecisionValidationError(f"{context} must be an [x, y] coordinate")
    x, y = value
    if any(
        not isinstance(coordinate, (int, float))
        or isinstance(coordinate, bool)
        or not math.isfinite(coordinate)
        for coordinate in (x, y)
    ):
        raise DecisionValidationError(f"{context} coordinates must be finite non-boolean numbers")
    if not 0 <= x <= width or not 0 <= y <= height:
        raise DecisionValidationError(f"{context} must be within crop pixel-edge bounds")
    return float(x), float(y)


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: tuple[float, float], b: tuple[float, float], point: tuple[float, float]) -> bool:
    epsilon = 1e-9
    return (
        abs(_orientation(a, b, point)) <= epsilon
        and min(a[0], b[0]) - epsilon <= point[0] <= max(a[0], b[0]) + epsilon
        and min(a[1], b[1]) - epsilon <= point[1] <= max(a[1], b[1]) + epsilon
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    orientations = (
        _orientation(a, b, c),
        _orientation(a, b, d),
        _orientation(c, d, a),
        _orientation(c, d, b),
    )
    if (orientations[0] > 0 > orientations[1] or orientations[1] > 0 > orientations[0]) and (
        orientations[2] > 0 > orientations[3] or orientations[3] > 0 > orientations[2]
    ):
        return True
    return any(
        abs(orientation) <= 1e-9 and _on_segment(start, end, point)
        for orientation, start, end, point in (
            (orientations[0], a, b, c),
            (orientations[1], a, b, d),
            (orientations[2], c, d, a),
            (orientations[3], c, d, b),
        )
    )


def _polygon(value: Any, width: float, height: float, context: str) -> list[tuple[float, float]]:
    if not isinstance(value, list) or len(value) < 3:
        raise DecisionValidationError(f"{context} must contain at least three vertices")
    if len(value) > MAX_GEOMETRY_VERTICES_PER_REGION:
        raise DecisionValidationError(f"{context} has too many vertices")
    vertices = [
        _coordinate(vertex, width, height, f"{context}[{index}]")
        for index, vertex in enumerate(value)
    ]
    if len(set(vertices)) < 3:
        raise DecisionValidationError(f"{context} must contain at least three distinct vertices")
    twice_area = sum(
        a[0] * b[1] - b[0] * a[1]
        for a, b in zip(vertices, vertices[1:] + vertices[:1], strict=True)
    )
    if abs(twice_area) <= 1e-9:
        raise DecisionValidationError(f"{context} must have positive area")
    edge_count = len(vertices)
    for left in range(edge_count):
        for right in range(left + 1, edge_count):
            if right in {left, left + 1} or (left == 0 and right == edge_count - 1):
                continue
            if _segments_intersect(
                vertices[left],
                vertices[(left + 1) % edge_count],
                vertices[right],
                vertices[(right + 1) % edge_count],
            ):
                raise DecisionValidationError(f"{context} must not self-intersect")
    return vertices


def _point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if _on_segment(a, b, point):
            return True
        if (a[1] > point[1]) != (b[1] > point[1]):
            crossing_x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if crossing_x > point[0]:
                inside = not inside
    return inside


def validate_geometry_form_payload(
    spec: ReviewSpec, item: SessionItem, label: str, comment: str | None
) -> None:
    """Validate bounded editable geometry and its fixed visibility semantics."""

    if label not in {STRUCTURED_FORM_PARTIAL_LABEL, STRUCTURED_FORM_COMPLETE_LABEL}:
        raise DecisionValidationError("geometry-form decisions must be in_progress or complete")
    if (
        not isinstance(comment, str)
        or not comment
        or len(comment.encode("utf-8")) > MAX_GEOMETRY_PAYLOAD_BYTES
    ):
        raise DecisionValidationError("geometry-form decisions require a bounded JSON payload")
    try:
        payload = json.loads(comment)
    except json.JSONDecodeError as exc:
        raise DecisionValidationError("geometry-form payload is not valid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {
        "schema_version",
        "fields",
        "geometry",
        "notes",
        "context",
    }:
        raise DecisionValidationError("geometry-form payload fields are invalid")
    if payload["schema_version"] != GEOMETRY_FORM_PAYLOAD_VERSION:
        raise DecisionValidationError(
            f"geometry-form payload must use {GEOMETRY_FORM_PAYLOAD_VERSION}"
        )
    fields, geometry, notes = payload["fields"], payload["geometry"], payload["notes"]
    if not isinstance(fields, dict) or not isinstance(geometry, dict):
        raise DecisionValidationError("geometry-form fields and geometry must be objects")
    if not isinstance(notes, str) or len(notes) > 10_000:
        raise DecisionValidationError("geometry-form notes are invalid")
    definitions = {field.key: field for field in spec.form_fields}
    if not set(fields).issubset(definitions):
        raise DecisionValidationError("geometry-form payload contains an unknown field")
    for key, value in fields.items():
        if not isinstance(value, str) or value not in {
            option.value for option in definitions[key].options
        }:
            raise DecisionValidationError(f"geometry-form field {key!r} has an invalid option")
    if payload["context"] != dict(spec.form_context):
        raise DecisionValidationError("geometry-form payload context differs from its review spec")
    annotation = spec.annotation
    if annotation is None:  # pragma: no cover - construction enforces this
        raise DecisionValidationError("geometry-form spec has no annotation contract")
    expected_geometry_keys = {point.key for point in annotation.points}
    if annotation.editable_polygon_set_key is not None:
        expected_geometry_keys.add(annotation.editable_polygon_set_key)
    unknown_geometry_keys = set(geometry) - expected_geometry_keys
    if unknown_geometry_keys:
        raise DecisionValidationError(
            f"geometry-form payload contains unknown geometry keys: {sorted(unknown_geometry_keys)}"
        )
    width, height = _image_size(item, annotation.image_size_field)
    polygons: list[tuple[tuple[float, float], ...]] = []
    editable_key = annotation.editable_polygon_set_key
    if editable_key is not None and editable_key in geometry:
        regions = geometry[editable_key]
        if not isinstance(regions, list) or len(regions) > MAX_GEOMETRY_REGIONS:
            raise DecisionValidationError("geometry-form polygon set is invalid or too large")
        polygons = [
            _polygon(region, width, height, f"geometry region {index}")
            for index, region in enumerate(regions)
        ]
        if sum(map(len, polygons)) > MAX_GEOMETRY_VERTICES:
            raise DecisionValidationError("geometry-form polygon set has too many total vertices")

    point_values: dict[str, tuple[float, float] | None] = {}
    for point in annotation.points:
        coordinate = None
        if point.key in geometry and geometry[point.key] is not None:
            coordinate = _coordinate(
                geometry[point.key], width, height, f"geometry point {point.key!r}"
            )
        status = fields.get(point.status_field)
        if coordinate is not None and status != "visible":
            raise DecisionValidationError(f"geometry point {point.key!r} requires visible status")
        if (
            annotation.profile == "visible_contact"
            and coordinate is not None
            and polygons
            and not any(_point_in_polygon(coordinate, polygon) for polygon in polygons)
        ):
            raise DecisionValidationError(
                f"visible geometry point {point.key!r} must lie inside or on the polygon union"
            )
        point_values[point.key] = coordinate

    visibility = fields.get(annotation.status_field)
    statuses = {point.key: fields.get(point.status_field) for point in annotation.points}
    if annotation.profile == "visible_contact" and visibility in {"not_visible", "unclear"}:
        if polygons or any(coordinate is not None for coordinate in point_values.values()):
            raise DecisionValidationError(
                "not_visible and unclear contact decisions cannot retain stale geometry"
            )
        if visibility == "not_visible" and any(status == "visible" for status in statuses.values()):
            raise DecisionValidationError("not_visible contact cannot retain visible point status")
        if visibility == "unclear" and any(
            status not in {None, "unclear"} for status in statuses.values()
        ):
            raise DecisionValidationError("unclear contact cannot retain stale point statuses")
    if annotation.profile in {"point_marker", "paired_point_marker"} and visibility in {"not_visible", "unclear"}:
        if any(coordinate is not None for coordinate in point_values.values()):
            raise DecisionValidationError(
                "non-visible marker decisions cannot retain stale coordinates"
            )

    if label != STRUCTURED_FORM_COMPLETE_LABEL:
        return
    missing = [
        field.key for field in spec.form_fields if field.required and field.key not in fields
    ]
    if missing:
        raise DecisionValidationError(
            f"complete geometry form is missing required fields: {missing}"
        )
    missing_geometry = expected_geometry_keys - set(geometry)
    if missing_geometry:
        raise DecisionValidationError(
            f"complete geometry form is missing geometry keys: {sorted(missing_geometry)}"
        )
    if annotation.profile == "paired_point_marker":
        if visibility not in POINT_MARKER_VISIBILITY_VALUES:
            raise DecisionValidationError("paired markers require an overall visibility status")
        for key, status in statuses.items():
            if status not in POINT_MARKER_VISIBILITY_VALUES:
                raise DecisionValidationError("paired markers require each point status")
            if (status == "visible") != (point_values[key] is not None):
                raise DecisionValidationError("visible paired marker requires coordinates; others require null")
        if visibility == "visible" and not any(status == "visible" for status in statuses.values()):
            raise DecisionValidationError("visible paired markers require at least one visible point")
        if visibility == "not_visible" and any(status != "not_visible" for status in statuses.values()):
            raise DecisionValidationError("not_visible paired markers require both points not_visible")
        if visibility == "unclear" and not any(status == "unclear" for status in statuses.values()):
            raise DecisionValidationError("unclear paired markers require an unclear point")
        return

    if annotation.profile == "point_marker":
        if visibility not in POINT_MARKER_VISIBILITY_VALUES:
            raise DecisionValidationError("complete marker geometry requires a visibility status")
        marker = annotation.points[0]
        if statuses[marker.key] != visibility:
            raise DecisionValidationError(
                "complete marker point status must match its overall status"
            )
        coordinate = point_values[marker.key]
        if (visibility == "visible") != (coordinate is not None):
            raise DecisionValidationError(
                "visible marker requires a point; not_visible and unclear require null"
            )
        return

    if visibility not in GEOMETRY_VISIBILITY_VALUES:
        raise DecisionValidationError("complete contact geometry requires a visibility status")
    status_values = list(statuses.values())
    if visibility == "visible_complete":
        if (
            not polygons
            or any(status != "visible" for status in status_values)
            or any(coordinate is None for coordinate in point_values.values())
        ):
            raise DecisionValidationError(
                "visible_complete requires polygons and two visible points"
            )
    elif visibility == "visible_partial":
        if not polygons or any(status is None for status in status_values):
            raise DecisionValidationError(
                "visible_partial requires polygons and two explicit point statuses"
            )
        if all(status == "visible" for status in status_values):
            raise DecisionValidationError(
                "visible_partial requires at least one non-visible point status"
            )
        if any(
            statuses[key] == "visible" and coordinate is None
            for key, coordinate in point_values.items()
        ):
            raise DecisionValidationError(
                "visible_partial requires coordinates for every visible point"
            )
    elif visibility == "not_visible":
        if any(status in {None, "visible"} for status in status_values):
            raise DecisionValidationError(
                "not_visible requires two explicit non-visible point statuses"
            )
    elif any(status != "unclear" for status in status_values):
        raise DecisionValidationError("unclear requires two unclear point statuses")


class ReviewServerState:
    """Session, decision log, and derived progress shared by request threads."""

    def __init__(
        self,
        session: ReviewSession,
        decisions_root: str | Path,
        *,
        reviewer_id: str = "reviewer",
    ):
        self.session = session
        self.reviewer_id = reviewer_id
        self.decisions_root = Path(decisions_root)
        self.decisions_root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.decisions_root, 0o2770)
        self.log = DecisionLog(self.decisions_root / "decisions.jsonl")
        self.parquet_path = self.decisions_root / "decisions.parquet"
        self.status_path = self.decisions_root / "status.json"
        self._lock = threading.Lock()
        self._last_parquet_s = 0.0
        self._parquet_stale = False
        self._write_session_manifest()
        self.refresh_outputs(force_parquet=True)

    # -- decision handling -------------------------------------------------------

    def current_decisions(self) -> dict[str, DecisionRecord]:
        replay = self.log.replay() if self.log.path.exists() else None
        if replay is None:
            return {}
        return {
            subject_id: record
            for (task_id, subject_id), record in replay.current.items()
            if task_id == self.session.spec.task_id
        }

    def record_decision(self, subject_id: str, label: str, comment: str | None) -> DecisionRecord:
        item = self.session.item_by_subject(subject_id)
        if item is None:
            raise DecisionValidationError(f"unknown subject_id: {subject_id!r}")
        allowed = set(self.session.spec.label_values()) | {UNDO_LABEL}
        if label not in allowed:
            raise DecisionValidationError(f"label {label!r} is not defined by the review spec")
        if self.session.spec.mode == "point_correspondence" and label != UNDO_LABEL:
            _validate_point_payload(label, comment)
        if self.session.spec.mode == "structured_form" and label != UNDO_LABEL:
            validate_structured_form_payload(self.session.spec, label, comment)
        if self.session.spec.mode == "geometry_form" and label != UNDO_LABEL:
            validate_geometry_form_payload(self.session.spec, item, label, comment)
        with self._lock:
            current = self.current_decisions().get(subject_id)
            revision = (current.revision if current else 0) + 1
            created_at = _utc_now()
            decision_id = (
                "dec_"
                + hashlib.sha256(
                    "|".join(
                        [self.session.spec.task_id, subject_id, str(revision), label, created_at]
                    ).encode("utf-8")
                ).hexdigest()[:24]
            )
            record = DecisionRecord(
                decision_id=decision_id,
                reviewer_id=self.reviewer_id,
                created_at=created_at,
                task_id=self.session.spec.task_id,
                subject_id=subject_id,
                label=label,
                revision=revision,
                base_revision=revision - 1,
                comment=comment,
                supersedes_decision_id=current.decision_id if current else None,
            )
            self.log.append(record)
            self.refresh_outputs()
            return record

    # -- derived outputs ----------------------------------------------------------

    def progress(self) -> dict[str, Any]:
        current = self.current_decisions()
        by_label: dict[str, int] = {}
        labeled = 0
        for item in self.session.items:
            record = current.get(item.subject_id)
            if record is None or record.label == UNDO_LABEL:
                continue
            if (
                self.session.spec.mode == "point_correspondence"
                and record.label not in POINT_FINAL_LABELS
            ):
                continue
            if (
                self.session.spec.mode == "structured_form"
                and record.label != STRUCTURED_FORM_COMPLETE_LABEL
            ):
                continue
            if (
                self.session.spec.mode == "geometry_form"
                and record.label != STRUCTURED_FORM_COMPLETE_LABEL
            ):
                continue
            labeled += 1
            by_label[record.label] = by_label.get(record.label, 0) + 1
        return {
            "schema_version": SERVER_VERSION,
            "task_id": self.session.spec.task_id,
            "spec_id": self.session.spec.spec_id,
            "source": self.session.source_description,
            "total": len(self.session.items),
            "labeled": labeled,
            "unresolved": len(self.session.items) - labeled,
            "by_label": dict(sorted(by_label.items())),
            "decisions_jsonl": str(self.log.path),
            "decisions_parquet": str(self.parquet_path),
            "updated_at": _utc_now(),
        }

    def refresh_outputs(self, *, force_parquet: bool = False) -> None:
        _atomic_write(
            self.status_path, json.dumps(self.progress(), indent=2, sort_keys=True) + "\n"
        )
        # The Parquet projection is a whole-log rewrite, which on shared storage costs
        # seconds. A reviewer saves on every field, so doing it per decision made the form
        # feel slow as the log grew. Rebuild it at most every PARQUET_INTERVAL_S; the
        # canonical log and status snapshot are still written every time, and freezing
        # reads the log rather than the projection.
        if not self.log.path.exists():
            return
        now = time.monotonic()
        if not force_parquet and now - self._last_parquet_s < PARQUET_INTERVAL_S:
            self._parquet_stale = True
            return
        try:
            compact_to_parquet(self.log.path, self.parquet_path)
            os.chmod(self.parquet_path, 0o660)
            self._last_parquet_s = now
            self._parquet_stale = False
        except ParquetUnavailableError:  # pragma: no cover - pyarrow is installed here
            pass

    def _write_session_manifest(self) -> None:
        spec = self.session.spec
        manifest = {
            "schema_version": SERVER_VERSION,
            "content_fingerprint_schema": "review-session-content/v1",
            "content_fingerprint": self.session.content_fingerprint(),
            "task_id": spec.task_id,
            "spec_id": spec.spec_id,
            "layout_mode": spec.mode,
            "labels": [
                {"value": label.value, "title": label.title, "hotkey": label.hotkey}
                for label in spec.labels
            ],
            "subjects": [item.subject_id for item in self.session.items],
            "source": self.session.source_description,
            "reviewer_id": self.reviewer_id,
            "created_at": _utc_now(),
        }
        if spec.mode in {"structured_form", "geometry_form"}:
            manifest["form"] = self._form_payload()
        if spec.mode == "geometry_form":
            manifest["annotation"] = self._annotation_payload()
        path = self.decisions_root / "session.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            previous_fingerprint = previous.get("content_fingerprint")
            if previous_fingerprint is None:
                if spec.mode == "geometry_form":
                    raise ValueError("geometry review roots require a content fingerprint")
                legacy_expected = dict(manifest)
                legacy_expected.pop("content_fingerprint", None)
                legacy_expected.pop("content_fingerprint_schema", None)
                legacy_expected["created_at"] = previous.get("created_at")
                if previous != legacy_expected:
                    raise ValueError(
                        "different legacy session; legacy non-geometry session manifest "
                        "differs; use a new directory"
                    )
                return
            if previous_fingerprint != manifest["content_fingerprint"]:
                raise ValueError(
                    "decisions root already belongs to a different session "
                    "(content fingerprint changed); use a new directory"
                )
            return
        _atomic_write(path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    # -- payloads -----------------------------------------------------------------

    def _form_payload(self) -> dict[str, Any]:
        spec = self.session.spec
        return {
            "schema_version": (
                GEOMETRY_FORM_PAYLOAD_VERSION
                if spec.mode == "geometry_form"
                else STRUCTURED_FORM_PAYLOAD_VERSION
            ),
            "fields": [
                {
                    "key": field.key,
                    "title": field.title,
                    "required": field.required,
                    "options": [
                        {"value": option.value, "title": option.title} for option in field.options
                    ],
                }
                for field in spec.form_fields
            ],
            "legend": [{"color": color, "label": label} for color, label in spec.form_legend],
            "context": dict(spec.form_context),
        }

    def _annotation_payload(self) -> dict[str, Any]:
        annotation = self.session.spec.annotation
        if annotation is None:  # pragma: no cover - construction enforces this
            return {}
        payload = {
            "profile": annotation.profile,
            "image_media_key": annotation.image_media_key,
            "image_size_field": annotation.image_size_field,
            "reference_polygon_fields": list(annotation.reference_polygon_fields),
            "points": [
                {
                    "key": point.key,
                    "title": point.title,
                    "status_field": point.status_field,
                }
                for point in annotation.points
            ],
            "status_field": annotation.status_field,
        }
        if annotation.editable_polygon_set_key is not None:
            payload["editable_polygon_set_key"] = annotation.editable_polygon_set_key
        return payload

    def session_payload(self) -> dict[str, Any]:
        spec = self.session.spec
        current = self.current_decisions()
        items = []
        for item in self.session.items:
            record = current.get(item.subject_id)
            active = record is not None and record.label != UNDO_LABEL
            items.append(
                {
                    "index": item.index,
                    "subject_id": item.subject_id,
                    "media": [
                        {
                            "key": media.key,
                            "kind": media.kind,
                            "role": media.role,
                            "content_type": media.content_type,
                            "url": (
                                f"/media/{item.index}/{media.key}?v={media.actual_sha256[:16]}"
                            ),
                        }
                        for media in item.media
                    ],
                    "metadata": item.metadata,
                    "geometry": item.geometry,
                    "rank": item.rank,
                    "label": record.label if active else None,
                    "revision": record.revision if record else 0,
                    "comment": record.comment if active else None,
                }
            )
        return {
            "schema_version": SERVER_VERSION,
            "task": {"id": spec.task_id, "title": spec.task_title},
            "spec_id": spec.spec_id,
            "layout_mode": spec.mode,
            "labels": [
                {"value": label.value, "title": label.title, "hotkey": label.hotkey}
                for label in spec.labels
            ],
            "keyboard": dict(spec.keyboard),
            "undo_label": UNDO_LABEL,
            "form": (
                self._form_payload() if spec.mode in {"structured_form", "geometry_form"} else None
            ),
            "annotation": self._annotation_payload() if spec.mode == "geometry_form" else None,
            "items": items,
            "progress": self.progress(),
        }


class _ReviewRequestHandler(BaseHTTPRequestHandler):
    state: ReviewServerState  # injected by serve()/make_server()

    server_version = "ecad-review/1"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib name
        pass

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        path = self.path.split("?", 1)[0]
        if path in {"/", "/index.html"}:
            body = resources.files("ecad_corpus.review").joinpath("client.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/session":
            self._send_json(self.state.session_payload())
            return
        if path == "/api/status":
            self._send_json(self.state.progress())
            return
        if path.startswith("/media/"):
            self._serve_media(path)
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"unknown path {path!r}")

    def _serve_media(self, path: str) -> None:
        parts = path.split("/")
        if len(parts) != 4:
            self._send_error_json(HTTPStatus.NOT_FOUND, "media URLs are /media/<index>/<key>")
            return
        try:
            index = int(parts[2])
        except ValueError:
            self._send_error_json(HTTPStatus.NOT_FOUND, "invalid media index")
            return
        items = self.state.session.items
        if not 0 <= index < len(items):
            self._send_error_json(HTTPStatus.NOT_FOUND, "unknown media index")
            return
        media = next((m for m in items[index].media if m.key == parts[3]), None)
        if media is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, "unknown media key")
            return
        try:
            body = media.path.read_bytes()
        except OSError as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"media read failed: {exc}")
            return
        actual_sha256 = hashlib.sha256(body).hexdigest()
        if actual_sha256 != media.actual_sha256:
            self._send_error_json(
                HTTPStatus.CONFLICT,
                "media content differs from the session-bound SHA-256 digest",
            )
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", media.content_type)
        self.send_header("Content-Length", str(len(body)))
        # The digest query identifies the session-bound bytes. Keep no-store as
        # the authoritative policy so every response is reverified against disk.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        path = self.path.split("?", 1)[0]
        if path != "/api/decision":
            self._send_error_json(HTTPStatus.NOT_FOUND, f"unknown path {path!r}")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_DECISION_BODY_BYTES:
                raise ValueError("decision payload is too large")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("decision payload must be an object")
            subject_id = payload["subject_id"]
            label = payload["label"]
            comment = payload.get("comment") or None
            if comment is not None and not isinstance(comment, str):
                raise ValueError("decision comment must be text")
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"invalid decision payload: {exc}")
            return
        try:
            record = self.state.record_decision(str(subject_id), str(label), comment)
        except DecisionValidationError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._send_json(
            {
                "decision_id": record.decision_id,
                "subject_id": record.subject_id,
                "label": record.label,
                "revision": record.revision,
                "progress": self.state.progress(),
            }
        )


def make_server(
    session: ReviewSession,
    decisions_root: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    reviewer_id: str = "reviewer",
) -> tuple[ThreadingHTTPServer, ReviewServerState]:
    """Create (but do not run) a review server bound to ``host:port``."""

    state = ReviewServerState(session, decisions_root, reviewer_id=reviewer_id)
    handler = type("BoundReviewHandler", (_ReviewRequestHandler,), {"state": state})
    server = ThreadingHTTPServer((host, port), handler)
    return server, state


def serve_forever(
    session: ReviewSession,
    decisions_root: str | Path,
    *,
    host: str,
    port: int,
    reviewer_id: str = "reviewer",
) -> None:
    server, state = make_server(
        session, decisions_root, host=host, port=port, reviewer_id=reviewer_id
    )
    progress = state.progress()
    print(f"review task    : {session.spec.task_id} ({session.spec.mode})")
    print(f"items          : {progress['total']} total, {progress['unresolved']} unresolved")
    print(f"decisions root : {state.decisions_root}")
    print(f"listening on   : http://{host}:{server.server_address[1]}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - interactive shutdown
        pass
    finally:
        # The projection is throttled during a session, so make it current on the way out.
        state.refresh_outputs(force_parquet=True)
        server.server_close()


__all__ = [
    "SERVER_VERSION",
    "GEOMETRY_FORM_PAYLOAD_VERSION",
    "STRUCTURED_FORM_PAYLOAD_VERSION",
    "ReviewServerState",
    "make_server",
    "serve_forever",
    "validate_structured_form_payload",
    "validate_geometry_form_payload",
]
