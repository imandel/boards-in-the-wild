#!/usr/bin/env python3
"""Train one paper-downstream arm with the detector-v3 ConvNeXt recipe.

Identical to training/component_detector_v3/train_v3.py except for the fixed steps/seed,
COCO-pretrained base only (no source checkpoint), a receipt-bound arm view, and resume on
Slurm requeue from the run's own last checkpoint (recorded in `resumes.jsonl`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
from datetime import UTC, datetime
from pathlib import Path

MODEL = "dinov3/convnext-small-ltdetr-coco"
STEPS = 12000
BATCH = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="materialized arm YOLO dir")
    parser.add_argument("--arm-success-sha256", required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=6)
    args = parser.parse_args()
    data = args.data.resolve()
    output = args.out.resolve()
    if (output / "success.json").exists():
        print("complete; no-op")
        return
    resume = (output / "request.json").exists()

    import lightly_train
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_float32_matmul_precision("medium")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    model_args = {
        "lr": 1e-4,
        "lr_warmup_steps": 300,
        "scheduler_start_factor": 0.1,
        "ema_warmup_steps": 500,
    }
    train_transform = {
        "image_size": [640, 640],
        "resize": {"height": 640, "width": 640},
        "scale_jitter": None,
        "random_zoom_out": None,
        "random_iou_crop": {
            "min_scale": 0.7,
            "max_scale": 1.0,
            "min_aspect_ratio": 0.75,
            "max_aspect_ratio": 1.3333333333,
            "sampler_options": None,
            "crop_trials": 40,
            "iou_trials": 1000,
            "prob": 0.3,
        },
        "random_flip": {"horizontal_prob": 0.5, "vertical_prob": 0.5},
        "random_rotate_90": {"prob": 0.5},
    }
    val_transform = {"image_size": [640, 640], "resize": {"height": 640, "width": 640}}
    runtime = {
        "at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "lightly_train": getattr(lightly_train, "__version__", None),
        "gpu": torch.cuda.get_device_name(0),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT"),
    }
    if resume:
        request = json.loads((output / "request.json").read_text())
        if request["arm_success_sha256"] != args.arm_success_sha256 or request["seed"] != args.seed:
            raise RuntimeError("resume request mismatch")
        with (output / "resumes.jsonl").open("a") as handle:
            handle.write(json.dumps(runtime) + "\n")
    else:
        request = {
            "schema_version": "paper-downstream-train/v1",
            "created_at": runtime["at"],
            "protocol": "experiments/paper_downstream/PROTOCOL.md v1",
            "arm": args.arm_name,
            "arm_success_sha256": args.arm_success_sha256,
            "train_entries": sum(1 for _ in (data / "images" / "train").iterdir()),
            "val_entries": sum(1 for _ in (data / "images" / "val").iterdir()),
            "model": MODEL,
            "checkpoint": None,
            "steps": STEPS,
            "batch_size": BATCH,
            "num_workers": args.num_workers,
            "seed": args.seed,
            "precision": "bf16-mixed",
            "model_args": model_args,
            "transform_args": {"train": train_transform, "val": val_transform},
            "fixed_external_evaluation_checkpoint": "checkpoints/last.ckpt",
            "runtime_first": runtime,
            "runner_sha256": sha256(Path(__file__)),
        }
        output.mkdir(parents=True)
        (output / "request.json").write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    lightly_train.train_object_detection(
        out=str(output),
        model=MODEL,
        data={
            "path": str(data),
            "train": "images/train",
            "val": "images/val",
            "names": {0: "component"},
        },
        batch_size=BATCH,
        num_workers=args.num_workers,
        steps=STEPS,
        precision="bf16-mixed",
        seed=args.seed,
        resume_interrupted=resume,
        overwrite=not resume,
        model_args=model_args,
        transform_args={**train_transform, "val": val_transform},
        logger_args={"log_every_num_steps": 100, "val_every_num_steps": 500},
        save_checkpoint_args={
            "save_every_num_steps": 500,
            "save_last": True,
            "save_best": True,
        },
    )
    last = output / "checkpoints" / "last.ckpt"
    success = {
        **request,
        "finished_at": datetime.now(UTC).isoformat(),
        "runtime_last": runtime,
        "status": "complete",
        "last_ckpt_sha256": sha256(last),
    }
    (output / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
