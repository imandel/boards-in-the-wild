"""One corpus-wide board-area table (Fig. 4 area panel and Fig. 5), configs/board_area_v1.json.

For each normalized object: copy the exact manifested file to a job-local stage directory,
verify its SHA-256, upgrade legacy Pcbnew .brd boards with kicad-cli, derive populated regions
(board-region-derivation/v5), and apply the frozen area rule: the trusted loop's bounding box
unless an oversized-loop guard fires, else a robust component box. Resumable in chunks.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "board-area/v1"
_COORD_RE = re.compile(r"\((?:at|start|end|mid|center|xy)\s+([-+]?\d+(?:\.\d*)?)\s+([-+]?\d+(?:\.\d*)?)")


def _sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _load_region_derivation() -> Any:
    """Load board-region-derivation/v5 and restrict its loop search to Edge.Cuts graphics.

    Only Edge.Cuts loops can be trusted (no alternate-loop approval is ever supplied here), so
    the derived regions, status and reason are unchanged; only the untrusted candidate-loop
    evidence on other layers is skipped. On boards with heavy artwork the full search takes
    tens of minutes."""
    here = Path(__file__).resolve()
    path = here.parents[4] / "src" / "ecad_corpus" / "normalize" / "region_derivation.py"
    spec = importlib.util.spec_from_file_location("region_derivation_v5", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["region_derivation_v5"] = module
    spec.loader.exec_module(module)
    original = module._closed_loops

    def edge_cuts_only(text: str) -> Any:
        blocks = []
        for token in module._GRAPHIC_TOKENS:
            for block in module._blocks(text, token):
                match = module._LAYER_RE.search(block)
                if match and match.group(1) == "Edge.Cuts":
                    blocks.append(block)
        return original("\n".join(blocks))

    module._closed_loops = edge_cuts_only
    return module


def robust_box_area(points: list[tuple[float, float]], trim_low: float, trim_high: float, margin: float) -> float | None:
    """Area of the per-axis nearest-rank [trim_low, trim_high] percentile box, expanded by margin."""
    if not points:
        return None
    xs = sorted(x for x, _ in points)
    ys = sorted(y for _, y in points)
    n = len(points)
    lo = math.floor(trim_low * (n - 1))
    hi = math.ceil(trim_high * (n - 1))
    width = xs[hi] - xs[lo] + 2 * margin
    height = ys[hi] - ys[lo] + 2 * margin
    return width * height


def area_from_derivation(derivation: Any, population: list[tuple[float, float]], config: dict[str, Any]) -> dict[str, Any]:
    """Apply the frozen area rule to one derivation."""
    trim_low, trim_high, margin = config["trim_low"], config["trim_high"], config["margin_mm"]
    out: dict[str, Any] = {
        "derivation_status": derivation.status,
        "derivation_reason": derivation.reason_code,
        "region_count": len(derivation.regions),
        "dominant_outline_source": None,
        "loop_bbox_area_mm2": None,
        "loop_robust_component_area_mm2": None,
        "guard_fired": False,
        "area_mm2": None,
        "area_source": "no_populated_region",
    }
    if derivation.status != "derived" or not derivation.regions:
        return out
    region = derivation.regions[0]
    out["dominant_outline_source"] = region.outline_source
    component_area = robust_box_area(population, trim_low, trim_high, margin)
    if region.outline_source in ("auto_edge_cuts", "approved_alternate_loop"):
        box = region.bbox
        loop_area = box.area
        inside = [(x, y) for x, y in population if box.min_x <= x <= box.max_x and box.min_y <= y <= box.max_y]
        inside_area = robust_box_area(inside, trim_low, trim_high, margin)
        out["loop_bbox_area_mm2"] = loop_area
        out["loop_robust_component_area_mm2"] = inside_area
        if inside_area and loop_area > config["guard_factor"] * inside_area:
            out.update(guard_fired=True, area_mm2=component_area, area_source="component_box_guard")
        else:
            out.update(area_mm2=loop_area, area_source="trusted_loop")
    else:
        out.update(area_mm2=component_area, area_source="component_box")
    return out


def _clamped(text: str, limit: float) -> bool:
    return any(abs(float(a)) >= limit or abs(float(b)) >= limit for a, b in _COORD_RE.findall(text))


_RD: Any = None
OBJECT_TIMEOUT_SECONDS = 900


def _alarm(signum: int, frame: Any) -> None:
    raise TimeoutError(f"object exceeded {OBJECT_TIMEOUT_SECONDS} s")


def _one(item: dict[str, Any]) -> dict[str, Any]:
    global _RD
    if _RD is None:
        _RD = _load_region_derivation()
    import signal
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(OBJECT_TIMEOUT_SECONDS)
    try:
        return _one_inner(item)
    finally:
        signal.alarm(0)


def _one_inner(item: dict[str, Any]) -> dict[str, Any]:
    config, stage_root, kicad_cli = item["config"], Path(item["stage_root"]), item["kicad_cli"]
    record: dict[str, Any] = {"normalized_object_id": item["normalized_object_id"], "error": None}
    work = stage_root / item["normalized_object_id"]
    work.mkdir(parents=True, exist_ok=True)
    local = work / ("board" + item["suffix"])
    try:
        shutil.copyfile(item["path"], local)
        if _sha256_file(local) != item["sha256"]:
            raise ValueError("normalized input SHA-256 mismatch")
        record["legacy_upgraded"] = False
        if item["suffix"] == ".brd":
            subprocess.run([kicad_cli, "pcb", "upgrade", str(local)], check=True, timeout=600,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            record["legacy_upgraded"] = True
        text = local.read_text(encoding="utf-8", errors="replace")
        record["clamp"] = _clamped(text, config["clamp_mm"])
        derivation = _RD.derive_board_regions_from_text(text)
        footprints = _RD._footprint_evidence(text)
        population = [(p.x, p.y) for p in _RD._population_points(footprints)]
        record["population_points"] = len(population)
        record.update(area_from_derivation(derivation, population, config))
    except Exception as error:  # recorded, never silently dropped
        record["error"] = f"{type(error).__name__}: {error}"[:300]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return record


COLUMNS = ["normalized_object_id", "error", "legacy_upgraded", "clamp", "population_points", "derivation_status",
           "derivation_reason", "region_count", "dominant_outline_source", "loop_bbox_area_mm2",
           "loop_robust_component_area_mm2", "guard_fired", "area_mm2", "area_source"]


def build(*, objects_path: Path, config_path: Path, kicad_cli: str, output_dir: Path, stage_root: Path,
          workers: int, chunk_size: int, code_revision: str, limit: int | None = None) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    inputs = {"objects": _sha256_file(objects_path), "config": _sha256_file(config_path)}
    payload = {"implementation": VERSION, "inputs": inputs, "config": {"code_revision": code_revision, "kicad_cli": kicad_cli, "limit": limit}}
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if output_dir.exists():
        success = json.loads((output_dir / "success.json").read_text())
        if success["request_fingerprint"] != fingerprint:
            raise ValueError("completed board-area output has another fingerprint")
        return success
    objects = pq.read_table(objects_path).to_pylist()
    objects.sort(key=lambda row: row["normalized_object_id"])
    if limit:
        objects = objects[:limit]
    stage = output_dir.with_name(output_dir.name + ".partial")
    (stage / "chunks").mkdir(parents=True, exist_ok=True)
    (stage / "request.json").write_text(json.dumps({"schema_version": f"{VERSION}-request", **payload, "request_fingerprint": fingerprint}, indent=2, sort_keys=True))
    stage_root.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    for path in (stage / "chunks").glob("chunk_*.parquet"):
        done.update(pq.read_table(path, columns=["normalized_object_id"]).column(0).to_pylist())
    todo = [row for row in objects if row["normalized_object_id"] not in done]
    next_index = len(list((stage / "chunks").glob("chunk_*.parquet")))
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    buffer: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal next_index, buffer
        if not buffer:
            return
        target = stage / "chunks" / f"chunk_{next_index:04d}.parquet"
        table = pa.Table.from_pylist([{column: record.get(column) for column in COLUMNS} for record in buffer])
        pq.write_table(table, str(target) + ".tmp", compression="zstd")
        os.replace(str(target) + ".tmp", target)
        next_index += 1
        buffer = []
        print(f"chunk {next_index} written; {len(done)}/{len(objects)} objects", flush=True)

    from concurrent.futures import as_completed
    with ProcessPoolExecutor(workers) as executor:
        futures = [executor.submit(_one, {"normalized_object_id": row["normalized_object_id"], "path": row["normalized_path_runtime"],
                                          "sha256": row["normalized_sha256"], "suffix": row["normalized_input_suffix"], "config": config,
                                          "stage_root": str(stage_root), "kicad_cli": kicad_cli}) for row in todo]
        for future in as_completed(futures):
            record = future.result()
            buffer.append(record)
            done.add(record["normalized_object_id"])
            if len(buffer) >= chunk_size:
                flush()
    flush()
    rows = []
    for path in sorted((stage / "chunks").glob("chunk_*.parquet")):
        rows.extend(pq.read_table(path).to_pylist())
    pq.write_table(pa.Table.from_pylist(rows), stage / "board_area.parquet", compression="zstd")
    from collections import Counter
    summary = {
        "schema_version": VERSION, "request_fingerprint": fingerprint, "objects": len(rows),
        "errors": sum(1 for row in rows if row["error"]),
        "area_source_counts": dict(Counter(str(row["area_source"]) for row in rows)),
        "guard_fired": sum(1 for row in rows if row["guard_fired"]),
        "clamp": sum(1 for row in rows if row["clamp"]),
        "legacy_upgraded": sum(1 for row in rows if row["legacy_upgraded"]),
        "with_area": sum(1 for row in rows if row["area_mm2"] is not None),
        "config": config, "inputs": inputs,
    }
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    shutil.rmtree(stage / "chunks")
    outputs = {name: _sha256_file(stage / name) for name in ("board_area.parquet", "summary.json", "request.json")}
    success = {"schema_version": f"{VERSION}-success", "request_fingerprint": fingerprint, "outputs": outputs}
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True))
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--kicad-cli", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(build(objects_path=args.objects, config_path=args.config, kicad_cli=args.kicad_cli,
                           output_dir=args.output_dir, stage_root=args.stage_root, workers=args.workers,
                           chunk_size=args.chunk_size, code_revision=args.code_revision, limit=args.limit),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
