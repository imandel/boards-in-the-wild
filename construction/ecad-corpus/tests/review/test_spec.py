import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from ecad_corpus.review import (  # noqa: E402
    LAYOUT_MODES,
    ReviewSpec,
    ReviewSpecError,
)


class ReviewSpecTest(unittest.TestCase):
    def base(self, mode="single_image"):
        media = [{"key": "photo", "uri_field": "photo_uri"}]
        layout = {"mode": mode}
        if mode in {"side_by_side", "overlay", "point_correspondence"}:
            media.append({"key": "render", "uri_field": "render_uri", "kind": "render"})
        if mode == "ranked_gallery":
            layout["rank_field"] = "rank"
        value = {
            "schema_version": "review-spec/v1",
            "spec_id": "fixture",
            "task": {"id": "photo", "subject_type": "board_instance"},
            "subject": {"id_field": "subject_id"},
            "media": media,
            "layout": layout,
            "labels": [{"value": "yes", "hotkey": "y"}, {"value": "no", "hotkey": "n"}],
            "metadata": ["source"],
            "decision": {"revision_required": True, "comment": {"enabled": True}},
        }
        if mode == "coco_component_overlay":
            value["media"].append({"key": "overlay", "uri_field": "overlay_uri", "optional": True})
            value["geometry"] = {"coco_annotations_field": "coco", "transform_field": "transform"}
        if mode in {"structured_form", "geometry_form"}:
            value["labels"] = [{"value": "in_progress"}, {"value": "complete"}]
            value["form"] = {
                "fields": [
                    {
                        "key": "occupancy",
                        "title": "Occupancy",
                        "required": True,
                        "options": [{"value": "yes"}, {"value": "unclear"}],
                    }
                ],
                "legend": [{"color": "#FF8C00", "label": "body extent"}],
                "context": {"artifact_success_sha256": "a" * 64},
            }
        if mode == "geometry_form":
            value["media"][0]["sha256_field"] = "photo_sha256"
            value["labels"] = [{"value": "in_progress"}, {"value": "complete"}]
            value["form"] = {
                "fields": [
                    {
                        "key": "visibility",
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
                            "options": [
                                {"value": "visible"},
                                {"value": "occluded_or_not_visible"},
                                {"value": "outside_crop"},
                                {"value": "not_applicable_contact_type"},
                                {"value": "unclear"},
                            ],
                        }
                        for key in ("start_status", "end_status")
                    ],
                ]
            }
            value["annotation"] = {
                "profile": "visible_contact",
                "image_media_key": "photo",
                "image_size_field": "image_size",
                "reference_polygon_fields": ["cad_land"],
                "editable_polygon_set_key": "visible_regions",
                "points": [
                    {"key": "start_xy", "title": "Root terminal", "status_field": "start_status"},
                    {"key": "end_xy", "title": "Tip terminal", "status_field": "end_status"},
                ],
                "status_field": "visibility",
            }
        return value

    def test_supported_modes_and_row_contract(self):
        for mode in LAYOUT_MODES:
            with self.subTest(mode=mode):
                spec = ReviewSpec.from_mapping(self.base(mode))
                row = {"subject_id": "s1", "photo_uri": "artifact://photo/1", "source": "fixture"}
                if mode in {"side_by_side", "overlay", "point_correspondence"}:
                    row["render_uri"] = "https://example.test/render.png"
                if mode == "ranked_gallery":
                    row["rank"] = 1
                if mode == "coco_component_overlay":
                    row.update({"coco": [], "transform": []})
                if mode == "geometry_form":
                    row.update(
                        {
                            "photo_sha256": "a" * 64,
                            "image_size": [10, 10],
                            "cad_land": [[[1, 1], [9, 1], [5, 9]]],
                        }
                    )
                spec.validate_row(row)

    def test_media_sha256_field_is_optional_but_strict_when_declared(self):
        value = self.base()
        value["media"][0]["sha256_field"] = "photo_sha256"
        spec = ReviewSpec.from_mapping(value)
        row = {
            "subject_id": "s1",
            "photo_uri": "artifact://photo/1",
            "photo_sha256": "a" * 64,
            "source": "fixture",
        }
        spec.validate_row(row)
        row["photo_sha256"] = "A" * 64
        with self.assertRaisesRegex(ReviewSpecError, "lowercase SHA-256"):
            spec.validate_row(row)

    def test_ranked_gallery_requires_rank_column(self):
        spec = ReviewSpec.from_mapping(self.base("ranked_gallery"))
        with self.assertRaises(ReviewSpecError):
            spec.validate_row(
                {"subject_id": "s1", "photo_uri": "artifact://photo/1", "source": "x"}
            )

    def test_host_path_is_not_a_media_reference(self):
        spec = ReviewSpec.from_mapping(self.base())
        with self.assertRaises(ReviewSpecError):
            spec.validate_row({"subject_id": "s1", "photo_uri": "/tmp/photo.png", "source": "x"})
        with self.assertRaises(ReviewSpecError):
            spec.validate_row({"subject_id": "s1", "photo_uri": "C:\\photo.png", "source": "x"})

    def test_schema_and_ontology_validation(self):
        value = self.base()
        value["labels"] = [{"value": "yes", "hotkey": "x"}, {"value": "no", "hotkey": "x"}]
        with self.assertRaises(ReviewSpecError):
            ReviewSpec.from_mapping(value)
        value = self.base()
        value["schema_version"] = "review-spec/v9"
        with self.assertRaises(ReviewSpecError):
            ReviewSpec.from_mapping(value)

    def test_structured_form_contract_is_normalized_and_required(self):
        value = self.base("structured_form")
        spec = ReviewSpec.from_mapping(value)
        self.assertEqual(spec.form_fields[0].key, "occupancy")
        self.assertEqual(spec.form_fields[0].options[0].value, "yes")
        self.assertEqual(spec.form_legend, (("#ff8c00", "body extent"),))
        self.assertEqual(spec.form_context["artifact_success_sha256"], "a" * 64)

        value["form"]["fields"][0]["options"] = [{"value": "yes"}, {"value": "yes"}]
        with self.assertRaisesRegex(ReviewSpecError, "nonempty and unique"):
            ReviewSpec.from_mapping(value)
        value = self.base("structured_form")
        value["labels"] = [{"value": "complete"}]
        with self.assertRaisesRegex(ReviewSpecError, "labels must be exactly"):
            ReviewSpec.from_mapping(value)

    def test_geometry_form_annotation_contract_is_declarative_and_bounded(self):
        value = self.base("geometry_form")
        spec = ReviewSpec.from_mapping(value)
        self.assertEqual(spec.annotation.image_media_key, "photo")
        self.assertEqual(spec.annotation.profile, "visible_contact")
        self.assertEqual(
            [(point.key, point.title, point.status_field) for point in spec.annotation.points],
            [
                ("start_xy", "Root terminal", "start_status"),
                ("end_xy", "Tip terminal", "end_status"),
            ],
        )
        self.assertEqual(spec.annotation.status_field, "visibility")
        normalized = spec.normalized_mapping()["annotation"]
        self.assertIn("points", normalized)
        self.assertNotIn("point_keys", normalized)

        value["annotation"]["points"].pop()
        with self.assertRaisesRegex(ReviewSpecError, "exactly two titled points"):
            ReviewSpec.from_mapping(value)
        value = self.base("geometry_form")
        value["form"]["fields"][0]["options"].pop()
        with self.assertRaisesRegex(ReviewSpecError, "exact visible_contact status"):
            ReviewSpec.from_mapping(value)
        value = self.base("geometry_form")
        value["form"]["fields"][1]["options"].pop()
        with self.assertRaisesRegex(ReviewSpecError, "point status options"):
            ReviewSpec.from_mapping(value)
        value = self.base("geometry_form")
        del value["media"][0]["sha256_field"]
        self.assertIsNone(ReviewSpec.from_mapping(value).media[0].sha256_field)

    def test_point_marker_profile_allows_reference_context_but_no_editable_polygons(self):
        value = self.base("geometry_form")
        value["form"]["fields"] = [
            {
                "key": "marker_visibility",
                "options": [
                    {"value": "visible"},
                    {"value": "not_visible"},
                    {"value": "unclear"},
                ],
            }
        ]
        value["annotation"] = {
            "profile": "point_marker",
            "image_media_key": "photo",
            "image_size_field": "image_size",
            "reference_polygon_fields": ["cad_land"],
            "points": [
                {
                    "key": "marker_xy",
                    "title": "Package marker",
                    "status_field": "marker_visibility",
                }
            ],
            "status_field": "marker_visibility",
        }
        spec = ReviewSpec.from_mapping(value)
        self.assertEqual(spec.annotation.profile, "point_marker")
        self.assertIsNone(spec.annotation.editable_polygon_set_key)
        self.assertEqual(spec.annotation.points[0].key, "marker_xy")
        self.assertEqual(spec.annotation.reference_polygon_fields, ("cad_land",))

        value["annotation"]["editable_polygon_set_key"] = "regions"
        with self.assertRaisesRegex(ReviewSpecError, "no editable polygon set"):
            ReviewSpec.from_mapping(value)


    def test_checked_in_example_loads(self):
        path = Path(__file__).parents[2] / "review_specs" / "minimal_review.yaml"
        spec = ReviewSpec.load(path)
        self.assertEqual(spec.mode, "coco_component_overlay")
        self.assertIn("good", spec.label_values())

    def test_checked_in_json_schema_covers_served_modes(self):
        path = Path(__file__).parents[2] / "review_specs" / "review_spec.schema.json"
        schema = json.loads(path.read_text())
        modes = schema["properties"]["layout"]["properties"]["mode"]["enum"]
        self.assertEqual(set(modes), set(LAYOUT_MODES))
        self.assertIn("sha256_field", schema["properties"]["media"]["items"]["properties"])
        self.assertIn("annotation", schema["properties"])

    def test_no_browser_storage_authority_in_contract_package(self):
        package = Path(__file__).parents[2] / "src" / "ecad_corpus" / "review"
        source = "\n".join(path.read_text(encoding="utf-8") for path in package.glob("*.py"))
        self.assertNotIn("localstorage", source.lower())


if __name__ == "__main__":
    unittest.main()
