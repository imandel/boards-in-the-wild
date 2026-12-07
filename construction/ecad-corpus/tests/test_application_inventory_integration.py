"""Optional cross-repository smoke: real Bombolini upload, replayed external models.

BOMBOLINI_REPO names a checkout with the opt-in trace hook. No live API/database,
GPU inference or network model calls. Run using Bombolini's existing environment.
"""
import asyncio
import importlib
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.mark.skipif(not os.environ.get("BOMBOLINI_REPO"), reason="set BOMBOLINI_REPO for isolated cross-repository smoke")
def test_corpus_capture_matches_real_api_and_trace(tmp_path, monkeypatch):
    import httpx
    import numpy as np
    from PIL import Image, ImageDraw

    repo = Path(os.environ["BOMBOLINI_REPO"])
    monkeypatch.syspath_prepend(str(repo / "backend" / "src"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "training" / "component_detector_harness"))
    for name in ("GPU", "WARMUP", "JOBS", "PART_ENRICHMENT"):
        monkeypatch.setenv(f"BOMBOLINI_SKIP_{name}", "1")
    monkeypatch.setenv("BOMBOLINI_DATA_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("BOMBOLINI_JLCSEARCH_ENABLED", "0")

    from bombolini import config, component_detector, warmup
    from bombolini.board_grouping import BoardMaskCandidate
    from bombolini.component_detector import Detection
    from bombolini.image_analyzer import ImageAnalysis, OCRExtraction
    from bombolini.masks import encode
    from bombolini.services import detection as service
    main = importlib.import_module("bombolini.main")
    inventory = importlib.import_module("application_inventory")
    monkeypatch.setattr(config, "PATHS", config.RuntimePaths.from_root(tmp_path / "runtime"))
    monkeypatch.setattr(main, "_runtime_identity", lambda: {"fixture": True})
    monkeypatch.setattr("bombolini.routers.images.analyze_image", AsyncMock(
        return_value=ImageAnalysis(image_type="pcb", board_side="top", extraction_method="gemini")
    ))
    monkeypatch.setattr("bombolini.image_analyzer.run_ocr_batch", lambda paths, *_: [OCRExtraction() for _ in paths])
    mask = encode(np.ones((100, 100), dtype=np.uint8))
    candidate = BoardMaskCandidate(mask_rle=mask, score=0.9,
                                  contour=np.array([[[0, 0]], [[99, 0]], [[99, 99]], [[0, 99]]], dtype=np.int32))
    monkeypatch.setattr("bombolini.board_grouping.get_distinct_board_mask_candidates", lambda *_args, **_kwargs: [candidate])

    def detect(_image, **kwargs):
        items = []
        for x, name, passive in ((12, "keep", True), (40, "delete", False)):
            pixels = np.zeros((100, 100), dtype=np.uint8)
            pixels[20:30, x:x + 10] = 1
            items.append(Detection(bbox_x=x, bbox_y=20, bbox_w=10, bbox_h=10,
                                   mask_rle=encode(pixels), component_type="capacitor" if passive else "other",
                                   dinov3_class="C" if passive else None, confidence=0.8,
                                   is_passive=passive, proposal_id=name, proposal_source="dinov3"))
        kwargs["trace"].capture("final", items)
        return items

    monkeypatch.setattr(component_detector, "detect_components", detect)
    monkeypatch.setattr(warmup, "get_classifier", lambda: MagicMock())
    monkeypatch.setattr(service, "enrich_component", AsyncMock(return_value=None))
    photo = tmp_path / "fixture.png"
    pixels = Image.new("RGB", (100, 100), "white")
    draw = ImageDraw.Draw(pixels)
    draw.rectangle((12, 20, 22, 30), fill="navy")
    draw.rectangle((40, 20, 50, 30), fill="gray")
    pixels.save(photo)

    async def scenario():
        async with main.app.router.lifespan_context(main.app):
            monkeypatch.delenv("BOMBOLINI_SKIP_GPU")  # Models below are replayed, not skipped stages.
            monkeypatch.setattr(main.app.state, "detection_traces", {}, raising=False)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://isolated") as client:
                record = await inventory.capture_upload(client, photo, main.app.state.detection_traces)
                assert record["status"] == "complete", record["errors"]
                json.dumps(record)
                detail = (await client.get(f"/api/devices/{record['device_id']}")).json()
                assert record["device_detail"] == detail
                assert len(detail["components"]) == 1
                trace = record["traces"][record["image_id"]]
                assert trace["metadata"]["final_component_ids"] == [detail["components"][0]["id"]]
                assert any(event["action"] == "delete" and event["proposal_id"] == "delete" for event in trace["events"])
                predictions, issues = inventory.final_prediction(record, 100, 100)
                assert not issues
                assert predictions[0]["box"] == (12.0, 20.0, 22.0, 30.0)
                if output := os.environ.get("INVENTORY_SMOKE_OUTPUT"):
                    destination = Path(output)
                    destination.mkdir(parents=True, exist_ok=False)
                    record["fixture_external_models"] = True
                    record["human_authority"] = False
                    (destination / "inventory.json").write_text(json.dumps(record, indent=2) + "\n")
                    inventory.render_review(photo, [("persisted keep", predictions[0]["box"])], destination / "review.png")

    asyncio.run(scenario())
