from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CLIENT = Path(__file__).parents[2] / "src/ecad_corpus/review/client.html"


class GeometryClientContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = CLIENT.read_text(encoding="utf-8")

    def test_geometry_mode_has_declarative_drawing_contract(self) -> None:
        for fragment in (
            'S.layout_mode === "geometry_form"',
            "S.annotation.image_media_key",
            "S.annotation.image_size_field",
            "S.annotation.reference_polygon_fields",
            "S.annotation.editable_polygon_set_key",
            "S.annotation.points",
            "point.status_field",
            "annotationPoint.title",
            'strokeStyle="#20e6ff"',
            'fillStyle="rgba(65,196,106,.28)"',
            "function geometrySegmentsIntersect",
            "function geometryPointInPolygon",
            "complete.disabled=!geometryReady()",
        ):
            self.assertIn(fragment, self.client)

    def test_autosaves_only_semantic_edits_and_completed_gestures(self) -> None:
        self.assertIn("geometryPolygons().push(geometryDraft)", self.client)
        self.assertIn("saveGeometry(false,false)", self.client)
        self.assertIn("notes.onchange=()=>", self.client)
        vertex_handler = self.client.split("function attachGeometryInteraction", 1)[1].split(
            "function closeGeometryPolygon", 1
        )[0]
        self.assertIn("geometryDraft.push(point)", vertex_handler)
        self.assertNotIn("geometryDraft.push(point);saveGeometry", vertex_handler)
        wheel_handler = vertex_handler.split('addEventListener("wheel"', 1)[1].split(
            'addEventListener("pointerdown"', 1
        )[0]
        self.assertNotIn("saveGeometry", wheel_handler)

    def test_vertex_drag_updates_intrinsic_geometry_and_saves_only_on_pointer_up(self) -> None:
        handler = self.client.split("function attachGeometryInteraction", 1)[1].split(
            "function closeGeometryPolygon", 1
        )[0]
        drag = handler.split("if(vertex){", 1)[1].split(
            'canvas.addEventListener("pointermove",move)', 1
        )[0]
        move = drag.split("const move=", 1)[1].split("const cleanup=", 1)[0]
        up = drag.split("const up=", 1)[1].split("const cancel=", 1)[0]
        self.assertIn("geometryImagePoint(ev)", move)
        self.assertIn("polygon[vertex.vertexIndex]=point", move)
        self.assertNotIn("saveGeometry", move)
        self.assertIn("if(moved&&valid)saveGeometry(false,false)", up)
        self.assertIn("geometryVisiblePointsInsidePolygons()", up)
        self.assertIn("polygon[vertex.vertexIndex]=original", up)
        self.assertIn('removeEventListener("pointerup",up)', drag)

    def test_point_marker_profile_omits_polygon_controls_and_uses_marker_statuses(self) -> None:
        self.assertIn('S.annotation.profile==="point_marker"', self.client)
        self.assertIn("S.form.fields", self.client)
        self.assertIn("candidate.status_field===key", self.client)
        self.assertIn("geometryPayload.geometry[geometryPointPending]=point", self.client)
        self.assertIn('S.annotation.profile==="visible_contact"', self.client)
        self.assertIn('if (S.annotation.editable_polygon_set_key)', self.client)
        self.assertNotIn("setGeometryPointStatus", self.client)
        field_handler = self.client.split("function setGeometryField", 1)[1].split(
            "function renderGeometryControls", 1
        )[0]
        self.assertIn("geometryPayload.geometry[point.key]=null", field_handler)
        visible_branch = field_handler.split('if (value==="visible")', 1)[1].split(
            "return;", 1
        )[0]
        self.assertIn("saveGeometry(false,false)", visible_branch)
        self.assertIn("delete geometryPayload.fields[annotationPoint.status_field]", field_handler)
        self.assertNotIn("geometryPayload.fields[annotationPoint.status_field]=", field_handler)
        self.assertNotIn('{status:"visible",point}', self.client)

    def test_other_modes_and_server_authority_remain_present(self) -> None:
        for mode in ("point_correspondence", "structured_form", "single_image"):
            self.assertIn(mode, self.client)
        self.assertNotIn("localStorage", self.client)
        self.assertIn('fetch("/api/decision"', self.client)

    def test_embedded_javascript_parses_without_a_browser(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        script = self.client.split("<script>", 1)[1].split("</script>", 1)[0]
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as handle:
            handle.write(script)
            handle.flush()
            result = subprocess.run(
                [node, "--check", handle.name], capture_output=True, text=True, check=False
            )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
