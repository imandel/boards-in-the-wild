#!/usr/bin/env python3
"""Run one arm checkpoint over a frozen evaluation set.

Inference is `infer()` imported unchanged from training/component_detector_v4/evaluate_stage8.py
(local 512/256 tiles, batch 2, floor >0.05, NMS 0.30, no global pass, fp32 matmul `highest`).
The evaluation set is a JSON file `{"set": name, "photos": [{photo_id, path, sha256, width,
height}, ...]}` written by `build_eval_sets.py`; truth is never read here.
Output: `<out>/<set>/predictions.jsonl`, `runtime.json`, `success.json` (immutable).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
V4_EVAL = REPO / "training" / "component_detector_v4" / "evaluate_stage8.py"
V4_EVAL_SHA256 = "03412ac42675a54013585ecb758ed628ad0243c5ad0f3c52354db0fb955e7f97"  # pinned repository copy of the inference script


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_v4():
    if sha256(V4_EVAL) != V4_EVAL_SHA256:
        raise RuntimeError("evaluate_stage8.py drift")
    spec = importlib.util.spec_from_file_location("evaluate_stage8_v4", V4_EVAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--eval-set", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o007)
    v4 = load_v4()
    if sha256(args.checkpoint) != args.checkpoint_sha256:
        raise RuntimeError("checkpoint checksum mismatch")
    sets = []
    for path in args.eval_set:
        spec = json.loads(path.read_text())
        target = args.out / spec["set"]
        if target.exists():
            raise FileExistsError(f"immutable prediction output exists: {target}")
        sets.append((path, spec, target))

    import lightly_train
    import torch

    torch.set_float32_matmul_precision("highest")
    model = lightly_train.load_model(str(args.checkpoint)).cuda().eval()
    model.deploy()
    for set_path, spec, target in sets:
        tmp = target.with_name(target.name + ".tmp")
        if tmp.exists():  # stale partial output from a preempted attempt; never promoted
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        rows, runtime = [], []
        for photo in spec["photos"]:
            path = Path(photo["path"])
            if sha256(path) != photo["sha256"]:
                raise RuntimeError(f"photo checksum drift {photo['photo_id']}")
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            if image.size != (int(photo["width"]), int(photo["height"])):
                raise RuntimeError(f"photo frame mismatch {photo['photo_id']}")
            torch.cuda.synchronize()
            started = time.perf_counter()
            boxes, scores, _pre_boxes, _pre_scores, tiles = v4.infer(
                model,
                image,
                tile_size=v4.TILE_SIZE,
                stride=v4.STRIDE,
                global_pass=False,
            )
            torch.cuda.synchronize()
            rows.append({"photo_id": photo["photo_id"], "boxes_xyxy": boxes, "scores": scores})
            runtime.append(
                {
                    "photo_id": photo["photo_id"],
                    "tiles": tiles,
                    "predictions": len(boxes),
                    "latency_seconds": time.perf_counter() - started,
                }
            )
        with (tmp / "predictions.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        (tmp / "runtime.json").write_text(json.dumps(runtime, indent=1) + "\n")
        success = {
            "schema_version": "paper-downstream-predictions/v1",
            "set": spec["set"],
            "eval_set_sha256": sha256(set_path),
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": args.checkpoint_sha256,
            "inference": {
                "tile_size": v4.TILE_SIZE,
                "stride": v4.STRIDE,
                "tile_batch_size": v4.TILE_BATCH_SIZE,
                "prediction_floor": v4.PREDICTION_FLOOR,
                "nms_iou": v4.NMS_IOU,
                "global_pass": False,
                "float32_matmul_precision": "highest",
                "evaluate_stage8_sha256": V4_EVAL_SHA256,
            },
            "gpu": torch.cuda.get_device_name(0),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "photos": len(rows),
            "outputs": {n: sha256(tmp / n) for n in ("predictions.jsonl", "runtime.json")},
        }
        (tmp / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, target)
        print(json.dumps({"set": spec["set"], "photos": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
