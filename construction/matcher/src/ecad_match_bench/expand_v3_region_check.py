"""v3 per-region population / photo-medium check with a Gemini Flash-Lite model.

Model output is an observation (``human_authority=false, training_authority=false``);
the acceptance rule that consumes it is calibrated only on development labels.

Each request shows (1) the whole photo with the registered board region outlined and (2) a
close-up crop of that region, both in the v3 photo frame, and asks for a structured JSON
verdict about the outlined region only. Requests are keyed by the SHA-256 of both images
plus the prompt version and model, so identical media are asked once.

Operational rules: ThreadPoolExecutor workers, deterministic output order,
cost cap under a lock as a soft ceiling, every attempt journalled before retrying, 429s
back off instead of adding retries. The API key is read from the project env file and is
never printed or written.

Runs in a light env: ``uv run --no-project --with google-genai --with pyarrow`` with
``PYTHONPATH`` pointing at this package's ``src``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "match-expand-v3-region-check/v1"
PROMPT_VERSION = "v3-region-medium-population/v2"
PROMPT_V1 = """You are checking one outlined region of a photograph for a dataset that pairs printed-circuit-board (PCB) design files with photographs of the built boards.

Image 1 is the whole picture; the region of interest is outlined in magenta.
Image 2 is a close-up of that outlined region.

Judge ONLY the board inside the magenta outline. Answer in JSON:
- "medium": "physical_photo" if the region is a camera photograph of a real, physical circuit board; "render_or_cad" if it is a computer rendering, 3D model, CAD/ECAD/layout screenshot, Gerber or silkscreen drawing, or other synthetic illustration of a board (even if photorealistic); "no_board" if no circuit board is visible in the region.
- "populated": for a physical board, "populated" if this physical board has electronic components mounted on it — on the visible face, or evidently on the hidden face (for example through-hole leads or solder joints, or parts visible past the board edge); "bare" if it is an unpopulated board (only pads, traces, silkscreen, holes, perhaps pin headers or connectors missing); "unclear" if you cannot tell. Use "not_applicable" when medium is not physical_photo.
- "board_fills_region": true if one circuit board occupies most of the outlined region, false if the outline mostly covers background, several different boards, or only a small part of a board.
- "confidence": your confidence in "medium" and "populated", from 0 to 1.
- "reason": at most 20 words.
"""
# v2 (development-label calibration, 2026-09-29): v1 called clean white-background studio
# product photographs "render_or_cad" and called the component-free BACK face of populated
# boards "bare". The population question is about the physical board instance, not the
# visible face (scope decision 2026-09-28).
PROMPT = """You are checking one outlined region of a picture for a dataset that pairs printed-circuit-board (PCB) design files with photographs of the built boards.

Image 1 is the whole picture; the region of interest is outlined in magenta.
Image 2 is a close-up of that outlined region.

Judge ONLY the board inside the magenta outline. Answer in JSON:
- "medium":
  * "physical_photo" if the region is a camera photograph of a real, physical circuit board. Professional studio product photos on white or plain backgrounds, retouched or cut-out photos, and close-up macro photos are all photographs.
  * "render_or_cad" only if the region is clearly synthetic: a CAD/ECAD/layout or Gerber view, a flat silkscreen or copper drawing, a 3D model render (uniform plastic-like materials, perfect geometry, no real-world lighting, dust, reflections or solder texture), a schematic, a diagram or a screenshot.
  * "no_board" if no circuit board is visible in the region.
- "populated": about the physical board INSTANCE, not only the face you see.
  * "populated" if any electronic component is mounted anywhere on this board: surface-mount parts, chips, modules, crystals, LEDs, buttons, soldered connectors (USB, SMA/antenna, JST, card slots, screw terminals), or, when only the back face is visible, evidence of parts on the other face such as soldered through-hole leads, solder joints, or parts protruding past the board edge.
  * "bare" only if the board clearly has no mounted parts at all: only pads, empty footprints, traces, holes and silkscreen (unsoldered or merely inserted pin headers do not count as parts).
  * "unclear" if you cannot tell.
  * "not_applicable" when medium is not physical_photo.
- "board_fills_region": true if one circuit board occupies most of the outlined region, false if the outline mostly covers background, several different boards, or only a small part of a board.
- "confidence": your confidence in "medium" and "populated", from 0 to 1.
- "reason": at most 20 words.
"""
SCHEMA = {
    "type": "object",
    "properties": {
        "medium": {"type": "string", "enum": ["physical_photo", "render_or_cad", "no_board"]},
        "populated": {"type": "string", "enum": ["populated", "bare", "unclear", "not_applicable"]},
        "board_fills_region": {"type": "boolean"},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["medium", "populated", "board_fills_region", "confidence", "reason"],
}
# USD per 1M tokens (input, output); conservative list prices, used only for the soft cap.
PRICES = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}


def _api_key() -> str:
    for line in Path("/opt/ecad-corpus/.env").read_text(encoding="utf-8").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise RuntimeError("GEMINI_API_KEY not found in the project env file")


def _prompt(version: str) -> tuple[str, str]:
    if version == "v1":
        return "v3-region-medium-population/v1", PROMPT_V1
    if version == "v2":
        return PROMPT_VERSION, PROMPT
    raise ValueError(f"unknown prompt version {version}")


def request_key(model: str, context_sha: str, crop_sha: str, prompt_version: str = PROMPT_VERSION) -> str:
    return hashlib.sha256(f"{VERSION}\0{prompt_version}\0{model}\0{context_sha}\0{crop_sha}".encode()).hexdigest()


def run(
    *,
    media_path: Path,
    output_dir: Path,
    model: str,
    workers: int = 12,
    cost_cap_usd: float = 10.0,
    limit_regions: set[str] | None = None,
    max_attempts: int = 4,
    prompt: str = "v2",
) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    prompt_version, prompt_text = _prompt(prompt)

    output_dir.mkdir(parents=True, exist_ok=True)
    journal_path = output_dir / "journal.jsonl"
    done: dict[str, dict[str, Any]] = {}
    spent = 0.0
    if journal_path.is_file():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            spent += float(row.get("cost_usd") or 0.0)
            if row["status"] == "succeeded":
                done[row["request_key"]] = row
    media = [
        row
        for row in pq.read_table(media_path).to_pylist()
        if row["media_status"] == "succeeded" and (limit_regions is None or row["photo_region_id"] in limit_regions)
    ]
    requests: dict[str, dict[str, Any]] = {}
    for row in media:
        key = request_key(model, row["context_sha256"], row["crop_sha256"], prompt_version)
        requests.setdefault(key, row)
    todo = [(key, row) for key, row in sorted(requests.items()) if key not in done]
    client = genai.Client(api_key=_api_key())
    lock = threading.Lock()
    price_in, price_out = PRICES[model]
    state = {"spent": spent, "stopped": False, "calls": 0}
    progress = (output_dir / "progress.log").open("a", encoding="utf-8")
    started = time.monotonic()

    def call(item: tuple[str, dict[str, Any]]) -> None:
        key, row = item
        for attempt in range(1, max_attempts + 1):
            with lock:
                if state["spent"] >= cost_cap_usd:
                    state["stopped"] = True
                    return
            record: dict[str, Any] = {
                "request_key": key,
                "photo_region_id": row["photo_region_id"],
                "model": model,
                "prompt_version": prompt_version,
                "attempt": attempt,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            try:
                parts = [
                    types.Part.from_bytes(data=Path(row["context_path"]).read_bytes(), mime_type="image/jpeg"),
                    types.Part.from_bytes(data=Path(row["crop_path"]).read_bytes(), mime_type="image/jpeg"),
                    prompt_text,
                ]
                response = client.models.generate_content(
                    model=model,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SCHEMA,
                        temperature=0.0,
                    ),
                )
                usage = response.usage_metadata
                tokens_in = int(getattr(usage, "prompt_token_count", 0) or 0)
                tokens_out = int(getattr(usage, "candidates_token_count", 0) or 0) + int(
                    getattr(usage, "thoughts_token_count", 0) or 0
                )
                parsed = json.loads(response.text)
                record.update(
                    status="succeeded",
                    verdict=parsed,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out,
                )
            except Exception as exc:
                message = f"{exc.__class__.__name__}: {exc}"[:500]
                record.update(status="failed", error=message, cost_usd=0.0)
            with lock:
                state["spent"] += record["cost_usd"]
                state["calls"] += 1
                progress_line = None
                if state["calls"] % 200 == 0:
                    elapsed = time.monotonic() - started
                    progress_line = (
                        f"{time.strftime('%Y-%m-%dT%H:%M:%S')} calls={state['calls']} todo={len(todo)} "
                        f"spent_usd={state['spent']:.3f} rate={state['calls'] / elapsed:.1f}/s\n"
                    )
                with journal_path.open("a", encoding="utf-8") as journal:
                    journal.write(json.dumps(record, sort_keys=True) + "\n")
                if progress_line:
                    progress.write(progress_line)
                    progress.flush()
            if record["status"] == "succeeded":
                return
            backoff = min(60.0, 2.0 ** attempt) * (1.5 if "429" in record.get("error", "") else 1.0)
            time.sleep(backoff + random.random())

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(call, todo))
    progress.close()
    final: dict[str, dict[str, Any]] = {}
    for line in journal_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["status"] == "succeeded":
            final[row["request_key"]] = row
    results = []
    for row in media:
        key = request_key(model, row["context_sha256"], row["crop_sha256"], prompt_version)
        answer = final.get(key)
        verdict = (answer or {}).get("verdict") or {}
        results.append(
            {
                "photo_region_id": row["photo_region_id"],
                "request_key": key,
                "model": model,
                "prompt_version": prompt_version,
                "status": "succeeded" if answer else "missing",
                "medium": verdict.get("medium"),
                "populated": verdict.get("populated"),
                "board_fills_region": verdict.get("board_fills_region"),
                "confidence": verdict.get("confidence"),
                "reason": verdict.get("reason"),
                "human_authority": False,
                "training_authority": False,
            }
        )
    results.sort(key=lambda row: row["photo_region_id"])
    table_path = output_dir / "region_checks.parquet"
    pq.write_table(pa.Table.from_pylist(results), table_path)
    total_spent = sum(float(json.loads(line).get("cost_usd") or 0) for line in journal_path.read_text().splitlines())
    summary = {
        "schema_version": VERSION,
        "model": model,
        "prompt_version": prompt_version,
        "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "regions": len(results),
        "unique_requests": len(requests),
        "succeeded_regions": sum(row["status"] == "succeeded" for row in results),
        "missing_regions": sum(row["status"] != "succeeded" for row in results),
        "spent_usd_estimate": round(total_spent, 4),
        "cost_cap_usd": cost_cap_usd,
        "stopped_by_cap": state["stopped"],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cost-cap-usd", type=float, default=10.0)
    parser.add_argument("--regions", type=Path)
    parser.add_argument("--prompt", choices=["v1", "v2"], default="v2")
    args = parser.parse_args()
    limit = None
    if args.regions:
        limit = set(pq.read_table(args.regions, columns=["photo_region_id"])["photo_region_id"].to_pylist())
    print(json.dumps(run(media_path=args.media, output_dir=args.output_dir, model=args.model, workers=args.workers, cost_cap_usd=args.cost_cap_usd, limit_regions=limit, prompt=args.prompt), indent=2))


if __name__ == "__main__":
    main()
