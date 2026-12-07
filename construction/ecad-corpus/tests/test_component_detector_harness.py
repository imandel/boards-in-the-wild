"""Tests for the shared detector-evaluation harness.

The fixtures are deliberately off-grid. `docs/PITFALLS.md` records a geometric test whose
round-number fixture satisfied a property by symmetry that no real input has, so every
box here carries a fractional offset and no two boxes share an edge.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1] / "training" / "component_detector_harness"
sys.path.insert(0, str(HARNESS))

matching = pytest.importorskip("matching")
evalset = pytest.importorskip("evalset")
score_harness = pytest.importorskip("score_harness")


def truth(index: int, box):
    return {"id": index, "box": tuple(box)}


def prediction(box, score):
    return {"box": tuple(box), "score": score}


def test_rules_are_declared_and_labelled():
    assert matching.RULES == ("center_16", "center_32", "iou_50", "iou_30", "iou_70")
    assert matching.rule_label("center_16") == "centre <= 16 px"
    assert matching.rule_label("iou_30") == "IoU >= 0.30"
    with pytest.raises(ValueError):
        matching.match_rule([], [], "iou_75")


def test_centre_rule_is_the_promoted_matcher():
    # Imported, not re-implemented: the same function object the protocol scorer uses.
    from score import match as promoted

    assert matching.production_centre_match is promoted
    truths = [truth(0, (100.3, 100.7, 140.3, 124.7))]
    predictions = [prediction((104.3, 103.7, 144.3, 127.7), 0.5)]
    assert matching.match_rule(predictions, truths, "center_16") == promoted(
        predictions, truths, 16.0
    )


def test_large_part_correctly_boxed_fails_the_radius_and_passes_iou():
    """The defect this harness exists to expose, in one assertion.

    A 600x400 px connector whose proposal is offset by 30 px in x has IoU 0.90 and a
    centre distance of 30 px: a hit for any sane detector, a miss under centre-16.
    """
    truths = [truth(0, (1000.3, 800.7, 1600.3, 1200.7))]
    predictions = [prediction((1030.3, 800.7, 1630.3, 1200.7), 0.91)]
    assert matching.match_rule(predictions, truths, "center_16") == {}
    assert matching.match_rule(predictions, truths, "center_32") == {0: 0}
    assert matching.match_rule(predictions, truths, "iou_50") == {0: 0}
    assert matching.match_rule(predictions, truths, "iou_30") == {0: 0}


def test_small_part_label_jitter_fails_iou_50_and_passes_the_radius():
    """The converse, which is why IoU 0.50 is reported and never used alone.

    An 0402 truth of 11x6 px and a proposal shifted by two pixels have IoU 0.44 and a
    centre distance of 2 px. Under IoU 0.50 that is a miss; a human calls it the part.
    """
    truths = [truth(0, (500.4, 300.6, 511.4, 306.6))]
    predictions = [prediction((502.4, 302.6, 513.4, 308.6), 0.72)]
    assert matching.iou(predictions[0]["box"], truths[0]["box"]) < 0.50
    assert matching.match_rule(predictions, truths, "iou_50") == {}
    assert matching.match_rule(predictions, truths, "iou_30") == {0: 0}
    assert matching.match_rule(predictions, truths, "center_16") == {0: 0}


def test_matching_is_one_to_one_and_score_descending():
    truths = [truth(0, (100.1, 100.2, 140.1, 124.2)), truth(1, (144.7, 100.2, 184.7, 124.2))]
    # Two proposals both overlap truth 0; the higher-scoring one must own it and the
    # other must not steal truth 1 unless it genuinely satisfies the rule against it.
    predictions = [
        prediction((101.1, 101.2, 141.1, 125.2), 0.9),
        prediction((103.1, 99.2, 143.1, 123.2), 0.8),
    ]
    for rule in matching.RULES:
        assigned = matching.match_rule(predictions, truths, rule)
        assert len(set(assigned.values())) == len(assigned)
        assert assigned.get(0) == 0


def test_unmatched_categories_respect_precedence():
    truths = [truth(0, (10.5, 10.5, 30.5, 26.5))]
    negatives = [
        {"box": (200.0, 200.0, 260.0, 240.0), "reason": "bad_box"},
        {"box": (200.0, 200.0, 260.0, 240.0), "reason": "not_component"},
        {"box": (400.0, 400.0, 460.0, 440.0), "reason": "not_component"},
    ]
    predictions = [
        prediction((11.5, 11.5, 31.5, 27.5), 0.9),  # owns the truth
        prediction((12.5, 9.5, 32.5, 25.5), 0.8),  # duplicate on the same truth
        prediction((210.0, 210.0, 250.0, 234.0), 0.7),  # inside both regions -> neutral
        prediction((410.0, 410.0, 450.0, 434.0), 0.6),  # inside the rejection only
        prediction((3000.0, 2000.0, 3040.0, 2024.0), 0.5),  # nowhere near anything
    ]
    matches = matching.match_rule(predictions, truths, "iou_30")
    categories = matching.classify_unmatched(predictions, truths, negatives, matches, "iou_30")
    assert matches == {0: 0}
    assert categories[1] == "duplicate_ambiguous"
    assert categories[2] == "bad_box_neutral"
    assert categories[3] == "explicit_negative"
    assert categories[4] == "definite_background"


def test_evalset_refuses_the_sealed_split():
    with pytest.raises(ValueError, match="sealed"):
        evalset.load_phone_split(Path("/nonexistent.json"), "development_test")


def test_evalset_refuses_in_sample_train_without_the_flag():
    with pytest.raises(ValueError, match="training data"):
        evalset.load_phone_split(Path("/nonexistent.json"), "development_train")


def test_cohort_hook_is_empty_not_an_error(tmp_path):
    assert evalset.cohort_names(tmp_path) == []
    assert evalset.cohort_names(tmp_path / "absent") == []


def test_cohort_loads_by_name(tmp_path):
    directory = tmp_path / "phone-gold-2026-09-06"
    directory.mkdir()
    (directory / "success.json").write_text(json.dumps({"status": "complete"}))
    (directory / "images.jsonl").write_text(
        json.dumps({"image_sha256": "a" * 64, "path": "x.jpg", "width": 3840, "height": 2160}) + "\n"
    )
    (directory / "components.jsonl").write_text(
        json.dumps(
            {
                "image_sha256": "a" * 64,
                "bbox_xywh": [10.3, 20.7, 40.0, 24.0],
                "component_type": "connector",
                "box_authority": "cad_projection",
                "box_convention": "courtyard",
            }
        )
        + "\n"
    )
    assert evalset.cohort_names(tmp_path) == ["phone-gold-2026-09-06"]
    loaded = evalset.load_cohort(tmp_path, "phone-gold-2026-09-06")
    assert loaded.name == "phone-gold-2026-09-06"
    assert len(loaded.truths) == 1
    assert loaded.truths[0].component_type == "connector"
    assert loaded.accounting()["components"] == 1


def test_cohort_rejects_a_component_on_an_undeclared_image(tmp_path):
    directory = tmp_path / "phone-gold-bad"
    directory.mkdir()
    (directory / "success.json").write_text(json.dumps({"status": "complete"}))
    (directory / "images.jsonl").write_text(
        json.dumps({"image_sha256": "a" * 64, "path": "x.jpg", "width": 100, "height": 100}) + "\n"
    )
    (directory / "components.jsonl").write_text(
        json.dumps({"image_sha256": "b" * 64, "bbox_xywh": [1.5, 2.5, 3.0, 4.0]}) + "\n"
    )
    with pytest.raises(ValueError, match="does not declare"):
        evalset.load_cohort(tmp_path, "phone-gold-bad")


def _fake_evalset(tmp_path):
    return evalset.EvalSet(
        name="fixture",
        source="fixture",
        split="fixture",
        images=[
            {"image_sha256": "a" * 64, "device_name": "d", "path": "x", "width": 400, "height": 300},
            {"image_sha256": "b" * 64, "device_name": "d", "path": "y", "width": 400, "height": 300},
        ],
        truths=[
            evalset.Truth(
                id=0,
                image_sha256="a" * 64,
                box=(10.3, 10.7, 50.3, 34.7),
                component_type="resistor",
                box_authority="stored_weak",
                geometry_source="fixture",
                refdes="R1",
                provenance="p0",
                source="fixture",
                split="fixture",
            )
        ],
        negatives=[],
    )


def test_predictions_missing_an_image_is_an_error(tmp_path):
    """A silently short arm is the failure mode this harness exists to prevent."""
    fixture = _fake_evalset(tmp_path)
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps({"image_sha256": "a" * 64, "boxes_xyxy": [], "scores": []}) + "\n")
    with pytest.raises(ValueError, match="no prediction row"):
        score_harness.load_predictions(path, fixture)


def test_predictions_outside_the_frame_are_an_error(tmp_path):
    fixture = _fake_evalset(tmp_path)
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"image_sha256": "a" * 64, "boxes_xyxy": [[10.0, 10.0, 500.0, 40.0]], "scores": [0.9]},
                {"image_sha256": "b" * 64, "boxes_xyxy": [], "scores": []},
            )
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="outside"):
        score_harness.load_predictions(path, fixture)


def test_scoring_a_fixture_end_to_end(tmp_path):
    fixture = _fake_evalset(tmp_path)
    predictions = {
        "a" * 64: [{"box": (12.3, 11.7, 52.3, 35.7), "score": 0.8}],
        "b" * 64: [],
    }
    scored = score_harness.score_one(fixture, predictions, 0.4, "iou_30")
    assert scored["found"] == 1
    assert scored["truth"] == 1
    assert scored["per_class"]["resistor"]["text"] == "1/1"
    assert scored["phantom"]["text"] == "0/0"
    assert scored["per_truth"][0]["matched"] is True


def test_inventory_rule_versions_and_lattice_neutrality():
    assert matching.VERSION == "detector-harness/matching-v4"
    assert evalset.VERSION == "detector-harness/evalset/v5"
    assert score_harness.VERSION == "detector-harness/score/v5"
    boxes = [prediction((7.1, 8.2, 17.1, 18.2), 1.0)]
    regions = [{"box": (6.0, 7.0, 20.0, 21.0), "reason": "undecidable_lattice"}]
    assert matching.classify_unmatched(boxes, [], regions, {}, "iou_30") == {0: "bad_box_neutral"}
    truths = [truth(0, (7.1, 8.2, 17.1, 18.2))]
    assert matching.match_rule(boxes, truths, "iou_70") == {0: 0}
    boxes[0]["box"] = (9.1, 8.2, 19.1, 18.2)
    assert matching.match_rule(boxes, truths, "iou_50") == {0: 0}
    assert matching.match_rule(boxes, truths, "iou_70") == {}


@pytest.mark.parametrize("states, expected", [([False], False), ([True, False], True), ([None, False], None), ([], None)])
def test_split_usage_does_not_turn_unknown_into_unopened(states, expected):
    document = {"evaluation_sets": [{"accounting": {"provenance": {"test_split_opened": value}}} for value in states]}
    assert score_harness.test_split_usage(document) is expected


def _inventory_record(key="a", components=None):
    return {
        "image_sha256": key * 64, "image_id": "photo", "status": "complete", "errors": [],
        "device_detail": {
            "images": [{"id": "photo", "board_id": "board", "board_side": "top", "is_reference": True,
                        "width": 400, "height": 300}],
            "components": components if components is not None else [{
                "id": "part", "board_id": "board", "board_side": "top",
                "bbox_x": 10.3, "bbox_y": 10.7, "bbox_w": 40.0, "bbox_h": 24.0,
                "confidence": 0.02, "dinov3_confidence": None,
            }],
        },
    }


def test_final_inventory_keeps_low_confidence_rows_and_missing_photographs(tmp_path):
    import application_inventory as inventory
    fixture = _fake_evalset(tmp_path)
    record = _inventory_record()
    predictions, issues = inventory.final_prediction(record, 400, 300)
    assert not issues
    assert predictions[0]["score"] == 1.0
    assert predictions[0]["component_id"] == "part"
    for threshold in (0.4, 0.6):
        assert score_harness.score_one(fixture, {"a" * 64: predictions, "b" * 64: []}, threshold, "iou_30")["found"] == 1
    report = inventory.score_inventory(fixture, [record], exhaustive=True)
    assert report["planned_photographs"] == 2
    assert report["outcomes"][1]["status"] == "missing"
    assert report["rules"]["iou_30"]["precision"] is None
    assert report["rules"]["iou_30"]["truth"] == 1


def test_final_inventory_empty_precision_and_incomplete_truth(tmp_path):
    import application_inventory as inventory
    fixture = _fake_evalset(tmp_path)
    records = [_inventory_record("a", []), _inventory_record("b", [])]
    report = inventory.score_inventory(fixture, records, exhaustive=True)
    assert report["rules"]["iou_30"]["precision"] is None
    assert report["rules"]["iou_30"]["recall"] == 0
    report = inventory.score_inventory(fixture, [_inventory_record(), records[1]], exhaustive=False)
    assert report["rules"]["iou_30"]["precision"] is None
    assert "unmatched_diagnostic_only" in report["rules"]["iou_30"]


def test_final_inventory_records_bad_geometry_and_other_frames():
    import application_inventory as inventory
    record = _inventory_record()
    record["device_detail"]["components"][0]["bbox_x"] = float("nan")
    assert inventory.final_prediction(record, 400, 300)[1] == ["invalid_geometry:part"]
    record["device_detail"]["images"][0]["is_reference"] = False
    assert inventory.visible_components(record["device_detail"], "photo") == []
    assert inventory.final_prediction(record, 400, 300)[1] == ["other_frame:part"]


def test_upload_adapter_preserves_http_failure_and_partial_inventory(tmp_path):
    import asyncio
    import application_inventory as inventory
    photo = tmp_path / "fixture.png"
    photo.write_bytes(b"fixture-only-upload")

    class Response:
        def __init__(self, payload, failed=False):
            self.payload, self.failed = payload, failed

        def raise_for_status(self):
            if self.failed:
                raise RuntimeError("upload failed after persistence")

        def json(self):
            return self.payload

    class Client:
        async def post(self, path, **kwargs):
            if path == "/api/devices":
                return Response({"id": "device"})
            assert path == "/api/devices/device/images"
            assert "board_id" not in kwargs  # No truth is supplied as an inference hint.
            return Response({}, failed=True)

        async def get(self, path):
            assert path == "/api/devices/device"
            return Response(_inventory_record()["device_detail"])

    record = asyncio.run(inventory.capture_upload(Client(), photo, {}))
    assert record["status"] == "failed"
    assert record["image_id"] == "photo"
    assert record["device_detail"]["components"][0]["id"] == "part"
    assert "upload failed after persistence" in record["errors"][0]


def test_review_sheet_uses_photo_frame_and_padded_crops(tmp_path):
    from PIL import Image
    import application_inventory as inventory
    photo = tmp_path / "source.png"
    Image.new("RGB", (130, 190), "navy").save(photo)
    output = tmp_path / "review.png"
    inventory.render_review(photo, [("fixture", (13, 17, 46, 59))], output)
    with Image.open(output) as sheet:
        assert sheet.size == (1840, 960)
        assert sheet.getpixel((13, 30)) == (255, 0, 0)


def test_promoted_receipt_keeps_actual_split_use(tmp_path):
    import report_tables
    from unittest.mock import patch
    document = {
        "thresholds": [0.4], "scorer_sha256": "s", "matching_sha256": "m", "evalset_sha256": "e",
        "evaluation_sets": [{"accounting": {"name": "fixture", "provenance": {"test_split_opened": True}}, "arms": {"a": {}}}],
    }
    with patch.object(report_tables, "render", return_value="fixture"):
        score_harness.promote(tmp_path / "report", document, json.dumps(document))
    assert json.loads((tmp_path / "report" / "success.json").read_text())["test_split_opened"] is True


def test_bad_box_neutrality_does_not_cross_image_boundaries():
    bad = evalset.Negative("a", (5.1, 6.2, 20.1, 21.2), "bad_box", "human")
    other_photo = evalset.Negative("b", (5.1, 6.2, 20.1, 21.2), "not_component", "human")
    same_photo = evalset.Negative("a", (5.1, 6.2, 20.1, 21.2), "not_component", "human")
    assert evalset._drop_negatives_inside_bad_boxes([bad, other_photo, same_photo]) == [bad, other_photo]


def test_generic_scorer_withholds_incomplete_cohort_precision(tmp_path):
    fixture = _fake_evalset(tmp_path)
    predictions = {"a" * 64: [prediction((300.1, 200.2, 320.1, 220.2), 0.8)], "b" * 64: []}
    report = score_harness.score_one(fixture, predictions, 0.4, "iou_30")
    assert report["precision"] is None
    assert report["unmatched"] == {"unresolved_unlabelled": 1}
    fixture.completeness_authority = "human_audit_complete"
    report = score_harness.score_one(fixture, predictions, 0.4, "iou_30")
    assert report["precision"] == 0
    assert report["unmatched"] == {"definite_background": 1}


def test_missing_files_preserve_distinct_planned_identities(tmp_path):
    import asyncio
    import application_inventory as inventory
    records = []
    for key in ("a", "b"):
        record = {"image_sha256": key * 64, "image_id": None, "status": "failed", "errors": []}
        records.append(asyncio.run(inventory.capture_upload(None, tmp_path / key, {}, record)))
    report = inventory.score_inventory(_fake_evalset(tmp_path), records, exhaustive=False)
    assert [row["status"] for row in report["outcomes"]] == ["failed", "failed"]
    assert all("FileNotFoundError" in row["errors"][0] for row in report["outcomes"])


def test_cancelled_upload_can_export_already_persisted_rows(tmp_path):
    import asyncio
    import application_inventory as inventory
    photo = tmp_path / "fixture.png"
    photo.write_bytes(b"fixture")

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    class Client:
        async def post(self, path, **kwargs):
            if path == "/api/devices":
                return Response({"id": "device"})
            await asyncio.Event().wait()

        async def get(self, path):
            return Response(_inventory_record()["device_detail"])

    async def scenario():
        record = {"image_sha256": None, "image_id": None, "status": "failed", "errors": []}
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(inventory.capture_upload(Client(), photo, {}, record), timeout=0.01)
        assert record["device_id"] == "device"
        await inventory.export_detail(Client(), record)
        assert record["device_detail"]["components"][0]["id"] == "part"
        assert record["status"] == "failed"  # Export is not success of the cancelled upload.

    asyncio.run(scenario())
