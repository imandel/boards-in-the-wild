"""Stdlib-only checks for the synthetic Stage 0 fixture contract.

These checks intentionally stop at fixture semantics. They do not exercise future
scanner/schema APIs or claim that the synthetic CAD text is production-valid.
"""

import json
import math
import re
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "stage0"
MANIFEST_PATH = ROOT / "manifest.json"
ABSOLUTE_PATH_RE = re.compile(
    r"(?:file://|(?:^|[\s\"'=])/(?:home|share|tmp)/|(?:^|[\s\"'=])[A-Za-z]:[\\/])"
)
REQUIRED_CASES = {
    "native_kicad_front_back",
    "eagle_xml",
    "imported_altium_representative",
    "mixed_bare_populated_photo",
    "multi_board_photo",
    "normalization_failure",
    "render_failure",
    "projection_regression",
}


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


class Stage0FixtureContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_json(MANIFEST_PATH)
        cls.cases = {case["case_id"]: case for case in cls.manifest["cases"]}

    def test_manifest_identity_and_synthetic_provenance(self):
        self.assertEqual(self.manifest["fixture_id"], "stage0_synthetic_ecad_v1")
        provenance = self.manifest["provenance"]
        self.assertEqual(provenance["kind"], "synthetic_test_only")
        self.assertTrue(provenance["redistributable"])
        self.assertEqual(provenance["license_adjudication"], "deferred")
        self.assertFalse(provenance["production_asset_claim"])
        self.assertIsNone(self.manifest["determinism"]["generated_at"])
        self.assertIsNone(self.manifest["determinism"]["random_seed"])
        self.assertTrue(self.manifest["determinism"]["paths_are_relative"])

    def test_required_semantic_cases_are_present(self):
        self.assertEqual(set(self.cases), REQUIRED_CASES)
        roles = {role for case in self.cases.values() for role in case["semantic_roles"]}
        self.assertTrue(
            {"native_kicad", "eagle_xml", "imported_format", "altium_representative"} <= roles
        )
        self.assertTrue({"front_back", "mixed_bare_populated_photo", "multi_board_photo"} <= roles)
        self.assertTrue(
            {"normalization_failure", "render_failure", "projection_regression"} <= roles
        )

    def test_all_manifest_assets_resolve_and_use_relative_paths(self):
        declared = set()
        for asset in self.manifest["assets"]:
            relative = asset["path"]
            declared.add(relative)
            self.assertTrue(asset["synthetic"], relative)
            self.assertFalse(PurePosixPath(relative).is_absolute(), relative)
            self.assertFalse(PureWindowsPath(relative).is_absolute(), relative)
            path = ROOT / relative
            self.assertTrue(path.is_file(), relative)
            self.assertEqual(
                path.resolve().parent == ROOT.resolve() or ROOT.resolve() in path.resolve().parents,
                True,
            )
        self.assertIn("expected/projection_regression.json", declared)
        self.assertGreaterEqual(len(declared), 10)

    def test_case_asset_paths_are_declared_assets(self):
        declared = {asset["path"] for asset in self.manifest["assets"]}
        for case in self.cases.values():
            for key in ("cad_asset_paths", "photo_asset_paths"):
                for relative in case.get(key, []):
                    self.assertIn(relative, declared, (case["case_id"], relative))
                    self.assertTrue((ROOT / relative).is_file(), relative)
            expectation = case.get("projection_expectation_path")
            if expectation:
                self.assertIn(expectation, declared)
                self.assertTrue((ROOT / expectation).is_file())

    def test_front_back_and_photo_instance_metadata(self):
        self.assertEqual(self.cases["native_kicad_front_back"]["sides"], ["front", "back"])
        self.assertEqual(self.cases["imported_altium_representative"]["sides"], ["front", "back"])
        mixed = self.cases["mixed_bare_populated_photo"]["board_instances"]
        self.assertEqual({item["population"] for item in mixed}, {"bare", "populated"})
        multi = self.cases["multi_board_photo"]["board_instances"]
        self.assertEqual(len(multi), 3)
        self.assertEqual({item["population"] for item in multi}, {"bare", "populated"})
        for item in mixed + multi:
            self.assertTrue(item["instance_id"])
            polygon = item["polygon"]
            self.assertGreaterEqual(len(polygon), 4)
            self.assertTrue(all(len(point) == 2 for point in polygon))
            self.assertTrue(
                all(math.isfinite(float(value)) for point in polygon for value in point)
            )

    def test_failure_rows_are_explicit_and_distinct(self):
        normalization = self.cases["normalization_failure"]
        self.assertEqual(normalization["expected_normalization"], "failure")
        self.assertEqual(normalization["expected_reason_code"], "parse_error")
        render = self.cases["render_failure"]
        self.assertEqual(render["expected_normalization"], "success")
        self.assertEqual(render["expected_render"], "failure")
        self.assertEqual(render["expected_reason_code"], "missing_board_outline")
        self.assertNotEqual(normalization["cad_asset_paths"], render["cad_asset_paths"])

    def test_projection_oracle_is_self_consistent(self):
        oracle = load_json(ROOT / "expected" / "projection_regression.json")
        transform = oracle["transform"]
        expected_by_id = {
            item["component_id"]: item for item in oracle["expected_projected_components"]
        }
        self.assertEqual(len(expected_by_id), len(oracle["input_components"]))
        for component in oracle["input_components"]:
            x, y, width, height = component["bbox_cad"]
            projected = [
                x * transform["scale_x"] + transform["translate_x"],
                y * transform["scale_y"] + transform["translate_y"],
                width * transform["scale_x"],
                height * transform["scale_y"],
            ]
            self.assertEqual(projected, expected_by_id[component["component_id"]]["bbox_image"])
            self.assertTrue(all(math.isfinite(value) for value in projected))
            self.assertGreater(projected[2], 0)
            self.assertGreater(projected[3], 0)

    def test_fixture_contains_no_machine_specific_absolute_paths(self):
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(ABSOLUTE_PATH_RE.search(text), str(path.relative_to(ROOT)))


if __name__ == "__main__":
    unittest.main()
