"""Content-addressed LoMa-R per-image feature cache for set-level matching."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import save_file

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.loma_registration_experiment import _load_model, _resize
from ecad_match_bench.real_registration_experiment import _preflight_photo, _sha256_stream, _tensor

MODEL_COMMIT = "9105854833f55d18194d0505d913f0a74b194ef0"
DEFAULT_KEYPOINTS = 4096


def _config_id(keypoints: int) -> str:
    return f"loma-r-k{keypoints}-max1400-render-native-photo-gray/v1"


def _asset_key(role: str, identity: str, config_id: str) -> str:
    return hashlib.sha256(f"{config_id}\0{role}\0{identity}".encode()).hexdigest()


def run(
    *,
    pair_paths: list[Path],
    cache_root: Path,
    output_dir: Path,
    device: str = "cuda",
    shard_index: int = 0,
    shard_count: int = 1,
    limit: int | None = None,
    keypoints: int = DEFAULT_KEYPOINTS,
) -> dict[str, Any]:
    keypoints = int(keypoints)
    config_id = _config_id(keypoints)
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    assets: dict[str, dict[str, Any]] = {}
    for pair_path in pair_paths:
        for row in pq.read_table(pair_path).to_pylist():
            photo_id = f"photo:{row['photo_file_location_id']}"
            assets.setdefault(
                photo_id,
                {
                    "asset_id": photo_id,
                    "role": "photo_gray",
                    "path": row["photo_path"],
                    "photo_path": row["photo_path"],
                    "identity_evidence": row["catalog_content_sha256"]
                    or row["photo_file_location_id"],
                    "photo_file_location_id": row["photo_file_location_id"],
                    "catalog_size_bytes": row["catalog_size_bytes"],
                    "catalog_mtime_ns": row["catalog_mtime_ns"],
                },
            )
            render_identity = (
                row["render_sha256"] or hashlib.sha256(row["render_path"].encode()).hexdigest()
            )
            render_id = f"render:{render_identity}"
            assets.setdefault(
                render_id,
                {
                    "asset_id": render_id,
                    "role": "render_native",
                    "path": row["render_path"],
                    "identity_evidence": render_identity,
                    "expected_sha256": row["render_sha256"],
                },
            )
    selected = [
        row
        for row in assets.values()
        if int(hashlib.sha256(row["asset_id"].encode()).hexdigest()[:8], 16) % shard_count
        == shard_index
    ]
    selected.sort(key=lambda row: row["asset_id"])
    if limit is not None:
        selected = selected[:limit]
    model, torch_module = _load_model(device)
    records: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, row in enumerate(selected, 1):
        before = time.monotonic()
        status = "succeeded"
        reason = "extracted"
        content_sha = ""
        feature_path = ""
        error = ""
        try:
            if row["role"] == "photo_gray":
                _preflight_photo(row)
            content_sha = _sha256_stream(Path(row["path"]))
            expected = row.get("expected_sha256") or ""
            if expected and content_sha != expected:
                raise ValueError("render content hash mismatch")
            cache_key = _asset_key(row["role"], content_sha, config_id)
            destination = cache_root / cache_key[:2] / f"{cache_key}.safetensors"
            feature_path = str(destination)
            if not destination.is_file():
                image = cv2.imread(row["path"], cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("image decode failed")
                if row["role"] == "photo_gray":
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                tensor = _resize(_tensor(image, device)[0])
                with torch_module.inference_mode():
                    detected, descriptors, _, _ = model.detect_and_describe(tensor[None], keypoints)
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(f".tmp.{os.getpid()}.safetensors")
                save_file(
                    {
                        "keypoints": detected[0].detach().float().cpu().contiguous(),
                        "descriptors": descriptors[0]
                        .detach()
                        .to(torch_module.bfloat16)
                        .cpu()
                        .contiguous(),
                        "shape": torch_module.tensor(
                            [image.shape[0], image.shape[1], tensor.shape[-2], tensor.shape[-1]],
                            dtype=torch_module.int64,
                        ),
                    },
                    temporary,
                    metadata={
                        "schema": "loma-feature/v1",
                        "model_commit": MODEL_COMMIT,
                        "config_id": config_id,
                        "content_sha256": content_sha,
                        "role": row["role"],
                    },
                )
                os.replace(temporary, destination)
        except Exception as exc:
            status = "failed"
            reason = "feature_extraction_failed"
            error = f"{exc.__class__.__name__}: {exc}"[:2000]
        records.append(
            {
                "asset_id": row["asset_id"],
                "role": row["role"],
                "content_sha256": content_sha,
                "feature_path": feature_path,
                "status": status,
                "reason_code": reason,
                "error_message": error,
                "runtime_seconds": time.monotonic() - before,
            }
        )
        if index % 25 == 0 or index == len(selected):
            print(
                f"[{index}/{len(selected)}] elapsed={time.monotonic() - started:.1f}s", flush=True
            )
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    records_path = stage / "records.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    summary = {
        "schema_version": "loma-feature-cache-shard/v1",
        "config_id": config_id,
        "model_commit": MODEL_COMMIT,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "planned": len(selected),
        "succeeded": sum(row["status"] == "succeeded" for row in records),
        "failed": sum(row["status"] != "succeeded" for row in records),
        "runtime_seconds": time.monotonic() - started,
        "pair_inputs_sha256": [sha256_file(path) for path in pair_paths],
        "cache_root": str(cache_root),
        "source_writes": False,
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "loma-feature-cache-shard-success/v1",
        "records_sha256": sha256_file(records_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, action="append", required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keypoints", type=int, default=DEFAULT_KEYPOINTS)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                pair_paths=args.pairs,
                cache_root=args.cache_root,
                output_dir=args.output_dir,
                device=args.device,
                keypoints=args.keypoints,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
                limit=args.limit,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
