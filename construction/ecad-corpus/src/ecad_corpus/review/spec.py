"""Declarative contracts for the small, server-backed review surface.

The module deliberately contains no web-server or browser code.  A review spec
names columns in an input row and describes how a client may present them; media
values themselves must be URI values (for example ``artifact://...`` or
``https://...``), never machine-specific paths.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SPEC_SCHEMA_VERSION = "review-spec/v1"
LAYOUT_MODES = frozenset(
    {
        "single_image",
        "side_by_side",
        "overlay",
        "ranked_gallery",
        "coco_component_overlay",
        "point_correspondence",
        "structured_form",
        "geometry_form",
    }
)
_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")
_FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
STRUCTURED_FORM_PARTIAL_LABEL = "in_progress"
STRUCTURED_FORM_COMPLETE_LABEL = "complete"
GEOMETRY_FORM_PAYLOAD_VERSION = "geometry-form/v1"
GEOMETRY_VISIBILITY_VALUES = frozenset(
    {"visible_complete", "visible_partial", "not_visible", "unclear"}
)
GEOMETRY_POINT_STATUS_VALUES = frozenset(
    {
        "visible",
        "occluded_or_not_visible",
        "outside_crop",
        "not_applicable_contact_type",
        "unclear",
    }
)
POINT_MARKER_VISIBILITY_VALUES = frozenset({"visible", "not_visible", "unclear"})
GEOMETRY_ANNOTATION_PROFILES = frozenset({"visible_contact", "point_marker", "paired_point_marker"})


class ReviewSpecError(ValueError):
    """Raised when a review specification or a row violates its contract."""


class ReviewSpecLoadError(ReviewSpecError):
    """Raised when a specification file cannot be decoded."""


def _required(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ReviewSpecError(f"{context} is missing required field {key!r}")
    return mapping[key]


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReviewSpecError(f"{context} must be a non-empty string")
    return value


def _field(value: Any, context: str) -> str:
    value = _string(value, context)
    if not _FIELD_NAME.fullmatch(value):
        raise ReviewSpecError(f"{context} is not a valid row field name: {value!r}")
    return value


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReviewSpecError(f"{context} must be an object")
    return value


def _list(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ReviewSpecError(f"{context} must be a list")
    return value


def _uri(value: Any, context: str) -> str:
    """Validate a URI while rejecting absolute local paths.

    URI schemes are intentionally not restricted: deployments can use artifact,
    object-store, HTTPS, or another configured resolver without changing the
    canonical review contract.
    """

    value = _string(value, context)
    if value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", value):
        raise ReviewSpecError(f"{context} must be a URI, not an absolute host path")
    parsed = urlsplit(value)
    if not parsed.scheme or not _URI_SCHEME.fullmatch(parsed.scheme):
        raise ReviewSpecError(f"{context} must contain a URI scheme: {value!r}")
    return value


@dataclass(frozen=True)
class MediaField:
    key: str
    uri_field: str
    kind: str = "image"
    role: str = "primary"
    optional: bool = False
    sha256_field: str | None = None

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> MediaField:
        item = _mapping(value, f"media[{index}]")
        key = _string(_required(item, "key", f"media[{index}]"), f"media[{index}].key")
        uri_field = _field(
            _required(item, "uri_field", f"media[{index}]"),
            f"media[{index}].uri_field",
        )
        kind = _string(item.get("kind", "image"), f"media[{index}].kind")
        role = _string(item.get("role", "primary"), f"media[{index}].role")
        optional = item.get("optional", False)
        if not isinstance(optional, bool):
            raise ReviewSpecError(f"media[{index}].optional must be boolean")
        sha256_field = item.get("sha256_field")
        if sha256_field is not None:
            sha256_field = _field(sha256_field, f"media[{index}].sha256_field")
        return cls(key, uri_field, kind, role, optional, sha256_field)


@dataclass(frozen=True)
class LabelOption:
    value: str
    title: str
    hotkey: str | None = None

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> LabelOption:
        item = _mapping(value, f"labels[{index}]")
        label_value = _string(
            _required(item, "value", f"labels[{index}]"),
            f"labels[{index}].value",
        )
        title = _string(item.get("title", label_value), f"labels[{index}].title")
        hotkey = item.get("hotkey")
        if hotkey is not None:
            hotkey = _string(hotkey, f"labels[{index}].hotkey")
            if len(hotkey) != 1:
                raise ReviewSpecError(f"labels[{index}].hotkey must be one character")
        return cls(label_value, title, hotkey)


@dataclass(frozen=True)
class StructuredFormField:
    key: str
    title: str
    options: tuple[LabelOption, ...]
    required: bool = True

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> StructuredFormField:
        item = _mapping(value, f"form.fields[{index}]")
        unknown = set(item) - {"key", "title", "options", "required"}
        if unknown:
            raise ReviewSpecError(f"unknown form.fields[{index}] fields: {sorted(unknown)}")
        key = _field(_required(item, "key", f"form.fields[{index}]"), f"form.fields[{index}].key")
        title = _string(item.get("title", key), f"form.fields[{index}].title")
        values = _list(
            _required(item, "options", f"form.fields[{index}]"),
            f"form.fields[{index}].options",
        )
        options = tuple(
            LabelOption.from_mapping(option, position) for position, option in enumerate(values)
        )
        required = item.get("required", True)
        if not options or len({option.value for option in options}) != len(options):
            raise ReviewSpecError(f"form.fields[{index}].options must be nonempty and unique")
        if not isinstance(required, bool):
            raise ReviewSpecError(f"form.fields[{index}].required must be boolean")
        return cls(key, title, options, required)


@dataclass(frozen=True)
class GeometryPoint:
    key: str
    title: str
    status_field: str

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> GeometryPoint:
        item = _mapping(value, f"annotation.points[{index}]")
        if set(item) != {"key", "title", "status_field"}:
            raise ReviewSpecError(
                f"annotation.points[{index}] requires exactly key, title, and status_field"
            )
        return cls(
            key=_field(item["key"], f"annotation.points[{index}].key"),
            title=_string(item["title"], f"annotation.points[{index}].title"),
            status_field=_field(
                item["status_field"], f"annotation.points[{index}].status_field"
            ),
        )


@dataclass(frozen=True)
class GeometryAnnotation:
    profile: str
    image_media_key: str
    image_size_field: str
    reference_polygon_fields: tuple[str, ...]
    editable_polygon_set_key: str | None
    points: tuple[GeometryPoint, ...]
    status_field: str

    @classmethod
    def from_mapping(cls, value: Any) -> GeometryAnnotation:
        item = _mapping(value, "annotation")
        required = {
            "profile",
            "image_media_key",
            "image_size_field",
            "reference_polygon_fields",
            "points",
            "status_field",
        }
        allowed = required | {"editable_polygon_set_key"}
        if not required.issubset(item) or not set(item).issubset(allowed):
            raise ReviewSpecError(
                f"annotation requires {sorted(required)} and permits only {sorted(allowed)}"
            )
        profile = _string(item["profile"], "annotation.profile")
        if profile not in GEOMETRY_ANNOTATION_PROFILES:
            raise ReviewSpecError(
                f"annotation.profile must be one of {sorted(GEOMETRY_ANNOTATION_PROFILES)}"
            )
        reference_fields = tuple(
            _field(field, f"annotation.reference_polygon_fields[{index}]")
            for index, field in enumerate(
                _list(item["reference_polygon_fields"], "annotation.reference_polygon_fields")
            )
        )
        points = tuple(
            GeometryPoint.from_mapping(point, index)
            for index, point in enumerate(_list(item["points"], "annotation.points"))
        )
        if len(set(reference_fields)) != len(reference_fields):
            raise ReviewSpecError("annotation reference polygon fields must be unique")
        editable_value = item.get("editable_polygon_set_key")
        editable_key = (
            _field(editable_value, "annotation.editable_polygon_set_key")
            if editable_value is not None
            else None
        )
        if profile == "visible_contact" and (len(points) != 2 or editable_key is None):
            raise ReviewSpecError(
                "visible_contact requires exactly two titled points and an editable polygon-set key"
            )
        if profile == "point_marker" and (len(points) != 1 or editable_key is not None):
            raise ReviewSpecError("point_marker requires one titled point and no editable polygon set")
        if profile == "paired_point_marker" and (len(points) != 2 or editable_key is not None):
            raise ReviewSpecError("paired_point_marker requires two points and no editable polygon set")
        point_keys = [point.key for point in points]
        point_status_fields = [point.status_field for point in points]
        if (
            len(set(point_keys)) != len(point_keys)
            or len(set(point_status_fields)) != len(point_status_fields)
            or editable_key in point_keys
        ):
            raise ReviewSpecError(
                "annotation point keys, point status fields, and editable geometry key must be unique"
            )
        return cls(
            profile=profile,
            image_media_key=_string(item["image_media_key"], "annotation.image_media_key"),
            image_size_field=_field(item["image_size_field"], "annotation.image_size_field"),
            reference_polygon_fields=reference_fields,
            editable_polygon_set_key=editable_key,
            points=points,
            status_field=_field(item["status_field"], "annotation.status_field"),
        )


@dataclass(frozen=True)
class ReviewSpec:
    schema_version: str
    spec_id: str
    task_id: str
    task_title: str
    subject_type: str
    subject_id_field: str
    media: tuple[MediaField, ...]
    mode: str
    rank_field: str | None
    metadata_fields: tuple[str, ...]
    geometry_fields: Mapping[str, str]
    labels: tuple[LabelOption, ...]
    form_fields: tuple[StructuredFormField, ...]
    form_legend: tuple[tuple[str, str], ...]
    form_context: Mapping[str, str]
    annotation: GeometryAnnotation | None
    comment_enabled: bool
    comment_required: bool
    conflict_enabled: bool
    revision_required: bool
    keyboard: Mapping[str, str]
    sort_fields: tuple[tuple[str, str], ...]
    filter_presets: tuple[Mapping[str, Any], ...]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ReviewSpec:
        root = _mapping(raw, "review spec")
        allowed_root = {
            "schema_version",
            "spec_id",
            "task",
            "subject",
            "media",
            "layout",
            "geometry",
            "form",
            "annotation",
            "metadata",
            "labels",
            "decision",
            "keyboard",
            "ordering",
        }
        unknown_root = set(root) - allowed_root
        if unknown_root:
            raise ReviewSpecError(f"unknown review spec fields: {sorted(unknown_root)}")
        version = _string(_required(root, "schema_version", "review spec"), "schema_version")
        if version != SPEC_SCHEMA_VERSION:
            raise ReviewSpecError(
                f"unsupported review spec schema_version {version!r}; expected {SPEC_SCHEMA_VERSION!r}"
            )
        spec_id = _string(_required(root, "spec_id", "review spec"), "spec_id")
        task = _mapping(_required(root, "task", "review spec"), "task")
        task_id = _string(_required(task, "id", "task"), "task.id")
        task_title = _string(task.get("title", task_id), "task.title")
        subject_type = _string(_required(task, "subject_type", "task"), "task.subject_type")
        subject = _mapping(_required(root, "subject", "review spec"), "subject")
        subject_id_field = _field(_required(subject, "id_field", "subject"), "subject.id_field")

        media_values = _list(_required(root, "media", "review spec"), "media")
        media = tuple(MediaField.from_mapping(value, i) for i, value in enumerate(media_values))
        if not media:
            raise ReviewSpecError("media must contain at least one URI field")
        if len({item.key for item in media}) != len(media):
            raise ReviewSpecError("media keys must be unique")
        if len({item.uri_field for item in media}) != len(media):
            raise ReviewSpecError("media uri_field values must be unique")

        layout = _mapping(_required(root, "layout", "review spec"), "layout")
        mode = _string(_required(layout, "mode", "layout"), "layout.mode")
        if mode not in LAYOUT_MODES:
            raise ReviewSpecError(f"layout.mode must be one of {sorted(LAYOUT_MODES)}")
        required_media_count = (
            2 if mode in {"side_by_side", "overlay", "point_correspondence"} else 1
        )
        if len(media) < required_media_count:
            raise ReviewSpecError(
                f"layout.mode={mode!r} requires at least {required_media_count} media fields"
            )
        if mode == "ranked_gallery" and "rank_field" not in layout:
            raise ReviewSpecError("ranked_gallery requires layout.rank_field")
        rank_field = layout.get("rank_field")
        if rank_field is not None:
            rank_field = _field(rank_field, "layout.rank_field")
        if mode == "coco_component_overlay":
            geometry = _mapping(root.get("geometry", {}), "geometry")
            if not any(
                key in geometry for key in ("coco_annotations_field", "component_annotations_field")
            ):
                raise ReviewSpecError(
                    "coco_component_overlay requires COCO or component annotation metadata"
                )

        metadata_values = _list(root.get("metadata", []), "metadata")
        metadata_fields = tuple(
            _field(value, f"metadata[{i}]") for i, value in enumerate(metadata_values)
        )
        if len(set(metadata_fields)) != len(metadata_fields):
            raise ReviewSpecError("metadata fields must be unique")
        geometry = _mapping(root.get("geometry", {}), "geometry")
        geometry_fields: dict[str, str] = {}
        for key, value in geometry.items():
            if not isinstance(key, str) or not key.strip():
                raise ReviewSpecError("geometry keys must be non-empty strings")
            geometry_fields[key] = _field(value, f"geometry.{key}")

        label_values = _list(_required(root, "labels", "review spec"), "labels")
        labels = tuple(LabelOption.from_mapping(value, i) for i, value in enumerate(label_values))
        if not labels:
            raise ReviewSpecError("labels must contain at least one option")
        if len({item.value for item in labels}) != len(labels):
            raise ReviewSpecError("label values must be unique")
        hotkeys = [item.hotkey for item in labels if item.hotkey is not None]
        if len(set(hotkeys)) != len(hotkeys):
            raise ReviewSpecError("label hotkeys must be unique")

        form_fields: tuple[StructuredFormField, ...] = ()
        form_legend: tuple[tuple[str, str], ...] = ()
        form_context: dict[str, str] = {}
        if mode in {"structured_form", "geometry_form"}:
            form = _mapping(_required(root, "form", "review spec"), "form")
            unknown = set(form) - {"fields", "legend", "context"}
            if unknown:
                raise ReviewSpecError(f"unknown form fields: {sorted(unknown)}")
            form_fields = tuple(
                StructuredFormField.from_mapping(value, index)
                for index, value in enumerate(
                    _list(_required(form, "fields", "form"), "form.fields")
                )
            )
            if not form_fields or len({field.key for field in form_fields}) != len(form_fields):
                raise ReviewSpecError("form fields must be nonempty and unique")
            legend = []
            for index, value in enumerate(_list(form.get("legend", []), "form.legend")):
                entry = _mapping(value, f"form.legend[{index}]")
                if set(entry) != {"color", "label"}:
                    raise ReviewSpecError("form legend entries require exactly color and label")
                color = _string(entry["color"], f"form.legend[{index}].color")
                if not _COLOR.fullmatch(color):
                    raise ReviewSpecError(f"form.legend[{index}].color must be #RRGGBB")
                legend.append(
                    (color.lower(), _string(entry["label"], f"form.legend[{index}].label"))
                )
            form_legend = tuple(legend)
            context = _mapping(form.get("context", {}), "form.context")
            form_context = {
                _field(key, "form.context key"): _string(value, f"form.context.{key}")
                for key, value in context.items()
            }
            required_labels = {STRUCTURED_FORM_PARTIAL_LABEL, STRUCTURED_FORM_COMPLETE_LABEL}
            if {option.value for option in labels} != required_labels:
                raise ReviewSpecError(f"form labels must be exactly {sorted(required_labels)}")
        elif "form" in root:
            raise ReviewSpecError("form is valid only for structured_form or geometry_form")

        annotation = None
        if mode == "geometry_form":
            annotation = GeometryAnnotation.from_mapping(
                _required(root, "annotation", "review spec")
            )
            media_by_key = {item.key: item for item in media}
            image_media = media_by_key.get(annotation.image_media_key)
            if image_media is None or image_media.kind != "image":
                raise ReviewSpecError("annotation.image_media_key must name image media")
            definitions = {field.key: field for field in form_fields}
            status_definition = definitions.get(annotation.status_field)
            required_status_values = (
                GEOMETRY_VISIBILITY_VALUES
                if annotation.profile == "visible_contact"
                else POINT_MARKER_VISIBILITY_VALUES
            )
            if status_definition is None or {
                option.value for option in status_definition.options
            } != required_status_values:
                raise ReviewSpecError(
                    f"annotation.status_field must name a form field with the exact {annotation.profile} status options"
                )
            point_status_values = (
                GEOMETRY_POINT_STATUS_VALUES
                if annotation.profile == "visible_contact"
                else POINT_MARKER_VISIBILITY_VALUES
            )
            for point in annotation.points:
                point_definition = definitions.get(point.status_field)
                if point_definition is None or {
                    option.value for option in point_definition.options
                } != point_status_values:
                    raise ReviewSpecError(
                        f"annotation point {point.key!r} status_field must name a form field "
                        f"with the exact {annotation.profile} point status options"
                    )
        elif "annotation" in root:
            raise ReviewSpecError("annotation is valid only for layout.mode='geometry_form'")

        decision = _mapping(root.get("decision", {}), "decision")
        comment = _mapping(decision.get("comment", {}), "decision.comment")
        conflict = _mapping(decision.get("conflict", {}), "decision.conflict")
        comment_enabled = comment.get("enabled", True)
        comment_required = comment.get("required", False)
        conflict_enabled = conflict.get("enabled", True)
        revision_required = decision.get("revision_required", True)
        for name, value in (
            ("decision.comment.enabled", comment_enabled),
            ("decision.comment.required", comment_required),
            ("decision.conflict.enabled", conflict_enabled),
            ("decision.revision_required", revision_required),
        ):
            if not isinstance(value, bool):
                raise ReviewSpecError(f"{name} must be boolean")
        if comment_required and not comment_enabled:
            raise ReviewSpecError("a required comment must be enabled")
        if mode in {"structured_form", "geometry_form"} and not comment_enabled:
            raise ReviewSpecError("form modes require decision.comment.enabled")

        keyboard = _mapping(root.get("keyboard", {}), "keyboard")
        keyboard_values: dict[str, str] = {}
        for action, key in keyboard.items():
            keyboard_values[_string(action, "keyboard action")] = _string(key, f"keyboard.{action}")
        if len(set(keyboard_values.values())) != len(keyboard_values):
            raise ReviewSpecError("keyboard keys must map to only one action")

        ordering = _mapping(root.get("ordering", {}), "ordering")
        sort_values = _list(ordering.get("sort", []), "ordering.sort")
        sort_fields: list[tuple[str, str]] = []
        for i, value in enumerate(sort_values):
            item = _mapping(value, f"ordering.sort[{i}]")
            field = _field(
                _required(item, "field", f"ordering.sort[{i}]"), f"ordering.sort[{i}].field"
            )
            direction = _string(
                item.get("direction", "asc"), f"ordering.sort[{i}].direction"
            ).lower()
            if direction not in {"asc", "desc"}:
                raise ReviewSpecError(f"ordering.sort[{i}].direction must be asc or desc")
            sort_fields.append((field, direction))
        filter_values = _list(ordering.get("filters", []), "ordering.filters")
        filters = tuple(
            _mapping(value, f"ordering.filters[{i}]") for i, value in enumerate(filter_values)
        )

        return cls(
            version,
            spec_id,
            task_id,
            task_title,
            subject_type,
            subject_id_field,
            media,
            mode,
            rank_field,
            metadata_fields,
            dict(geometry_fields),
            labels,
            form_fields,
            form_legend,
            form_context,
            annotation,
            comment_enabled,
            comment_required,
            conflict_enabled,
            revision_required,
            dict(keyboard_values),
            tuple(sort_fields),
            filters,
        )

    def normalized_mapping(self) -> dict[str, Any]:
        """Return the complete normalized spec used for session content binding."""

        value: dict[str, Any] = {
            "schema_version": self.schema_version,
            "spec_id": self.spec_id,
            "task": {
                "id": self.task_id,
                "title": self.task_title,
                "subject_type": self.subject_type,
            },
            "subject": {"id_field": self.subject_id_field},
            "media": [
                {
                    "key": item.key,
                    "uri_field": item.uri_field,
                    "kind": item.kind,
                    "role": item.role,
                    "optional": item.optional,
                    "sha256_field": item.sha256_field,
                }
                for item in self.media
            ],
            "layout": {"mode": self.mode, "rank_field": self.rank_field},
            "metadata": list(self.metadata_fields),
            "geometry": dict(sorted(self.geometry_fields.items())),
            "labels": [
                {"value": item.value, "title": item.title, "hotkey": item.hotkey}
                for item in self.labels
            ],
            "decision": {
                "comment": {
                    "enabled": self.comment_enabled,
                    "required": self.comment_required,
                },
                "conflict": {"enabled": self.conflict_enabled},
                "revision_required": self.revision_required,
            },
            "keyboard": dict(sorted(self.keyboard.items())),
            "ordering": {
                "sort": [
                    {"field": field, "direction": direction}
                    for field, direction in self.sort_fields
                ],
                "filters": [dict(item) for item in self.filter_presets],
            },
        }
        if self.form_fields:
            value["form"] = {
                "fields": [
                    {
                        "key": field.key,
                        "title": field.title,
                        "required": field.required,
                        "options": [
                            {
                                "value": option.value,
                                "title": option.title,
                                "hotkey": option.hotkey,
                            }
                            for option in field.options
                        ],
                    }
                    for field in self.form_fields
                ],
                "legend": [{"color": color, "label": label} for color, label in self.form_legend],
                "context": dict(sorted(self.form_context.items())),
            }
        if self.annotation is not None:
            value["annotation"] = {
                "profile": self.annotation.profile,
                "image_media_key": self.annotation.image_media_key,
                "image_size_field": self.annotation.image_size_field,
                "reference_polygon_fields": list(self.annotation.reference_polygon_fields),
                "points": [
                    {
                        "key": point.key,
                        "title": point.title,
                        "status_field": point.status_field,
                    }
                    for point in self.annotation.points
                ],
                "status_field": self.annotation.status_field,
            }
            if self.annotation.editable_polygon_set_key is not None:
                value["annotation"][
                    "editable_polygon_set_key"
                ] = self.annotation.editable_polygon_set_key
        return value

    @classmethod
    def load(cls, path: str | Path) -> ReviewSpec:
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ReviewSpecLoadError(f"could not read review spec {path}: {exc}") from exc
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            try:
                import yaml  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ReviewSpecLoadError(
                    "YAML review specs require PyYAML; use JSON input or install the optional parser"
                ) from exc
            try:
                raw = yaml.safe_load(text)
            except Exception as exc:  # parser-specific exception types vary
                raise ReviewSpecLoadError(f"could not parse review spec {path}: {exc}") from exc
        return cls.from_mapping(raw)

    def validate_row(self, row: Mapping[str, Any]) -> None:
        """Validate the fields a client needs to render one review subject."""
        if not isinstance(row, Mapping):
            raise ReviewSpecError("review row must be an object")
        subject = row.get(self.subject_id_field)
        _string(subject, f"row.{self.subject_id_field}")
        for item in self.media:
            value = row.get(item.uri_field)
            if value is None and item.optional:
                continue
            _uri(value, f"row.{item.uri_field}")
            if item.sha256_field is not None:
                expected_sha256 = row.get(item.sha256_field)
                if not isinstance(expected_sha256, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", expected_sha256
                ):
                    raise ReviewSpecError(
                        f"row.{item.sha256_field} must be a lowercase SHA-256 digest"
                    )
        if self.mode == "ranked_gallery" and self.rank_field not in row:
            raise ReviewSpecError(f"row is missing ranked-gallery field {self.rank_field!r}")
        for field in self.metadata_fields:
            if field not in row:
                raise ReviewSpecError(f"row is missing metadata field {field!r}")
        for field in self.geometry_fields.values():
            if field not in row:
                raise ReviewSpecError(f"row is missing geometry field {field!r}")
        if self.annotation is not None:
            if self.annotation.image_size_field not in row:
                raise ReviewSpecError(
                    f"row is missing image-size field {self.annotation.image_size_field!r}"
                )
            for field in self.annotation.reference_polygon_fields:
                if field not in row:
                    raise ReviewSpecError(f"row is missing reference polygon field {field!r}")

    def label_values(self) -> tuple[str, ...]:
        return tuple(option.value for option in self.labels)


__all__ = [
    "LAYOUT_MODES",
    "GEOMETRY_FORM_PAYLOAD_VERSION",
    "GEOMETRY_ANNOTATION_PROFILES",
    "GEOMETRY_VISIBILITY_VALUES",
    "GEOMETRY_POINT_STATUS_VALUES",
    "POINT_MARKER_VISIBILITY_VALUES",
    "GeometryAnnotation",
    "GeometryPoint",
    "MediaField",
    "LabelOption",
    "StructuredFormField",
    "ReviewSpec",
    "ReviewSpecError",
    "ReviewSpecLoadError",
    "SPEC_SCHEMA_VERSION",
    "STRUCTURED_FORM_COMPLETE_LABEL",
    "STRUCTURED_FORM_PARTIAL_LABEL",
]
