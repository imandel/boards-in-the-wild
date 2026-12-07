"""Build a metadata-only photo/VLM challenge set from existing review evidence.

The builder never opens source photos. It joins append-only review decisions, legacy
human overrides, and already-generated review thumbnails/overlays into deterministic
Parquet and quick-manifest outputs suitable for Stage 4A experiment planning.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

IMPLEMENTATION_VERSION = "stage4a-photo-challenges/v1"
_KEYWORDS = (
    "populat",
    "bare",
    "crop",
    "multiple",
    "several",
    "two board",
    "half",
    "left",
    "right",
    "other board",
    "unpop",
)


@dataclass(frozen=True)
class PhotoChallengeInputs:
    xfeat_decisions: Path
    xfeat_manifest: Path
    crop_requests: Path
    vlm_overrides: Path
    full_vlm_review_rows: Path
    full_vlm_review_root: Path
    focused_vlm_review_rows: Path
    focused_vlm_review_root: Path
    blocked_rows: Path
    blocked_review_root: Path
    stratified_audit_root: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_id(prefix: str, payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"{prefix}_{hashlib.sha256(encoded).hexdigest()[:24]}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _latest_decisions(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(path).to_pylist():
        subject = str(row["subject_id"])
        key = (int(row["revision"]), str(row["created_at"]), str(row["decision_id"]))
        current = latest.get(subject)
        if current is None:
            latest[subject] = row
            continue
        current_key = (
            int(current["revision"]),
            str(current["created_at"]),
            str(current["decision_id"]),
        )
        if key > current_key:
            latest[subject] = row
    return latest


def _generated_media_maps(inputs: PhotoChallengeInputs) -> tuple[dict[str, str], ...]:
    full_by_prefilter: dict[str, str] = {}
    for row in _read_csv(inputs.full_vlm_review_rows):
        review_id = row.get("review_id", "")
        thumb = row.get("thumb", "")
        if review_id and thumb:
            full_by_prefilter[review_id] = str(inputs.full_vlm_review_root / thumb)

    focused_by_file: dict[str, str] = {}
    for row in _read_csv(inputs.focused_vlm_review_rows):
        file_id = row.get("file_id", "")
        thumb = row.get("thumb", "")
        if file_id and thumb:
            focused_by_file[file_id] = str(inputs.focused_vlm_review_root / thumb)

    blocked_by_photo: dict[str, str] = {}
    for index, row in enumerate(_read_csv(inputs.blocked_rows)):
        source_photo = row.get("source_photo_path", "")
        if source_photo:
            blocked_by_photo[source_photo] = str(
                inputs.blocked_review_root / "thumbs" / f"{index:04d}.jpg"
            )
    return full_by_prefilter, focused_by_file, blocked_by_photo


def _media_is_generated(path: str, inputs: PhotoChallengeInputs) -> bool:
    if not path:
        return False
    candidate = Path(path)
    generated_roots = (
        inputs.xfeat_manifest.parent,
        inputs.full_vlm_review_root,
        inputs.focused_vlm_review_root,
        inputs.blocked_review_root,
        inputs.stratified_audit_root,
    )
    return any(candidate.is_relative_to(root) for root in generated_roots)


def build_examples(inputs: PhotoChallengeInputs) -> list[dict[str, object]]:
    manifest_items = {
        str(item["id"]): item
        for item in json.loads(inputs.xfeat_manifest.read_text(encoding="utf-8"))["items"]
    }
    examples: list[dict[str, object]] = []

    for subject, decision in sorted(_latest_decisions(inputs.xfeat_decisions).items()):
        comment = str(decision.get("comment") or "").strip()
        if not comment or not any(keyword in comment.casefold() for keyword in _KEYWORDS):
            continue
        item = manifest_items.get(subject, {})
        metadata = item.get("metadata", {})
        media = next(iter(item.get("media", {}).values()), "")
        examples.append(
            {
                "example_id": _stable_id("photo_challenge", {"source": "xfeat", "id": subject}),
                "category": "mixed_or_partial_scene_comment",
                "evidence_source": "xfeat_near_miss_human_comment",
                "subject_id": subject,
                "pair_id": str(metadata.get("pair_id") or ""),
                "design_id": str(metadata.get("design_id") or ""),
                "image_asset_id": "",
                "photo_prefilter_id": "",
                "human_decision": str(decision.get("label") or ""),
                "model_decision": "",
                "model_reject_type": "",
                "model_confidence": None,
                "comment": comment,
                "crop_instruction": "",
                "score": float(metadata["score"]) if metadata.get("score") is not None else None,
                "side": str(metadata.get("side") or ""),
                "source_photo_path": "",
                "generated_media_path": str(media),
                "media_available": bool(
                    media
                    and _media_is_generated(str(media), inputs)
                    and Path(media).is_file()
                ),
            }
        )

    for row in pq.read_table(inputs.crop_requests).to_pylist():
        card = int(row["qa_card"])
        media = inputs.stratified_audit_root / "assets" / f"{card:04d}_combo.jpg"
        examples.append(
            {
                "example_id": _stable_id(
                    "photo_challenge",
                    {
                        "source": "crop_request",
                        "match_candidate_id": str(row["match_candidate_id"]),
                    },
                ),
                "category": "explicit_populated_region_crop",
                "evidence_source": str(row.get("source_review") or "manual_photo_crop_requests_v0"),
                "subject_id": str(row.get("match_candidate_id") or ""),
                "pair_id": "",
                "design_id": str(row.get("source_design") or ""),
                "image_asset_id": "",
                "photo_prefilter_id": "",
                "human_decision": str(row.get("status") or ""),
                "model_decision": "",
                "model_reject_type": "",
                "model_confidence": None,
                "comment": " | ".join(
                    value
                    for value in (str(row.get("reason") or ""), str(row.get("note") or ""))
                    if value
                ),
                "crop_instruction": str(row.get("crop_instruction") or ""),
                "score": None,
                "side": str(row.get("side") or ""),
                "source_photo_path": str(row.get("source_photo_path") or ""),
                "generated_media_path": str(media),
                "media_available": media.is_file(),
            }
        )

    full_map, focused_map, blocked_map = _generated_media_maps(inputs)
    for row in pq.read_table(inputs.vlm_overrides).to_pylist():
        human = str(row.get("override_decision") or "")
        model = str(row.get("model_decision") or "")
        if model == "None":
            model = ""
        if model == "REJECT" and human == "MATCH_CANDIDATE":
            category = "vlm_false_reject"
        elif model == "MATCH_CANDIDATE" and human == "REJECT":
            category = "vlm_false_accept"
        elif model == "UNCERTAIN":
            category = (
                "vlm_uncertain_human_keep"
                if human == "MATCH_CANDIDATE"
                else "vlm_uncertain_human_reject"
            )
        elif not model:
            category = (
                "vlm_plan_missing_human_keep"
                if human == "MATCH_CANDIDATE"
                else "vlm_plan_missing_human_reject"
            )
        else:
            category = "human_policy_override"

        media = ""
        source = str(row.get("feedback_source") or "")
        if source == "focused_feedback_v1":
            media = focused_map.get(str(row.get("file_id") or ""), "")
        elif source == "full_balanced_v4_accept_feedback_v2":
            media = full_map.get(str(row.get("photo_prefilter_id") or ""), "")
        else:
            photo = str(row.get("source_photo_path") or row.get("image_path") or "")
            media = blocked_map.get(photo, "")
        examples.append(
            {
                "example_id": _stable_id(
                    "photo_challenge",
                    {"source": "vlm_override", "id": str(row["photo_prefilter_override_id"])},
                ),
                "category": category,
                "evidence_source": source,
                "subject_id": str(row.get("photo_prefilter_override_id") or ""),
                "pair_id": "",
                "design_id": str(row.get("design_id") or ""),
                "image_asset_id": str(row.get("image_asset_id") or ""),
                "photo_prefilter_id": str(row.get("photo_prefilter_id") or ""),
                "human_decision": human,
                "model_decision": model,
                "model_reject_type": str(row.get("model_reject_type") or ""),
                "model_confidence": (
                    float(row["model_confidence"])
                    if row.get("model_confidence") is not None
                    else None
                ),
                "comment": " | ".join(
                    value
                    for value in (
                        str(row.get("override_reason") or ""),
                        str(row.get("feedback_notes") or ""),
                    )
                    if value
                ),
                "crop_instruction": "",
                "score": None,
                "side": "",
                "source_photo_path": str(
                    row.get("source_photo_path") or row.get("image_path") or ""
                ),
                "generated_media_path": media,
                "media_available": bool(
                    media and _media_is_generated(media, inputs) and Path(media).is_file()
                ),
            }
        )
    return sorted(examples, key=lambda row: str(row["example_id"]))


def select_gallery(examples: list[dict[str, object]]) -> list[dict[str, object]]:
    """Select a deterministic, diverse gallery while retaining all explicit crop examples."""

    selected: list[dict[str, object]] = []
    explicit = {
        "mixed_or_partial_scene_comment",
        "explicit_populated_region_crop",
    }
    selected.extend(
        row for row in examples if row["category"] in explicit and row["media_available"]
    )

    limits = {
        ("vlm_false_reject", "BARE_UNPOPULATED_PCB"): 16,
        ("vlm_false_reject", "ECAD_RENDER_LAYOUT"): 8,
        ("vlm_false_reject", "*"): 6,
        ("vlm_false_accept", "*"): 12,
        ("vlm_uncertain_human_keep", "*"): 8,
        ("vlm_uncertain_human_reject", "*"): 6,
        ("vlm_plan_missing_human_keep", "*"): 8,
    }
    used_designs: Counter[tuple[str, str]] = Counter()
    for category, reject_type in limits:
        candidates = [
            row
            for row in examples
            if row["category"] == category
            and row["media_available"]
            and (reject_type == "*" or row["model_reject_type"] == reject_type)
        ]
        candidates.sort(key=lambda row: hashlib.sha256(str(row["example_id"]).encode()).hexdigest())
        count = 0
        for row in candidates:
            bucket = (category, reject_type)
            design = str(row["design_id"])
            if design and used_designs[(str(bucket), design)]:
                continue
            selected.append(row)
            used_designs[(str(bucket), design)] += 1
            count += 1
            if count >= limits[(category, reject_type)]:
                break
    unique = {str(row["example_id"]): row for row in selected}
    return [unique[key] for key in sorted(unique)]


def _parquet_table(rows: list[dict[str, object]]) -> pa.Table:
    return pa.Table.from_pylist(rows)


def _input_checksums(inputs: PhotoChallengeInputs) -> dict[str, str]:
    return {
        name: _sha256(path)
        for name, path in sorted(
            {
                "xfeat_decisions": inputs.xfeat_decisions,
                "xfeat_manifest": inputs.xfeat_manifest,
                "crop_requests": inputs.crop_requests,
                "vlm_overrides": inputs.vlm_overrides,
                "full_vlm_review_rows": inputs.full_vlm_review_rows,
                "focused_vlm_review_rows": inputs.focused_vlm_review_rows,
                "blocked_rows": inputs.blocked_rows,
            }.items()
        )
    }


def build_photo_challenge_run(inputs: PhotoChallengeInputs, output_dir: Path) -> dict[str, object]:
    """Build and atomically promote one immutable challenge-set run."""

    input_checksums = _input_checksums(inputs)
    input_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "implementation_version": IMPLEMENTATION_VERSION,
                "input_checksums": input_checksums,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            success = json.loads(success_path.read_text(encoding="utf-8"))
            if success.get("input_fingerprint") != input_fingerprint:
                raise ValueError("existing output input fingerprint does not match current inputs")
            return success
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        rows = build_examples(inputs)
        gallery = select_gallery(rows)
        pq.write_table(_parquet_table(rows), stage / "examples.parquet", compression="zstd")
        manifest = {
            "schema_version": "review-quick/v1",
            "task_id": "stage4a_photo_challenges_v1",
            "title": "Stage 4A mixed-scene and VLM disagreement examples",
            "labels": {"seen": {"name": "Seen", "hotkey": "g"}},
            "items": [
                {
                    "id": str(row["example_id"]),
                    "media": {"evidence": str(row["generated_media_path"])},
                    "metadata": {
                        key: row[key]
                        for key in (
                            "category",
                            "evidence_source",
                            "design_id",
                            "human_decision",
                            "model_decision",
                            "model_reject_type",
                            "model_confidence",
                            "comment",
                            "crop_instruction",
                            "score",
                            "side",
                        )
                    },
                }
                for row in gallery
            ],
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        categories = Counter(str(row["category"]) for row in rows)
        available = Counter(str(row["category"]) for row in rows if bool(row["media_available"]))
        summary = {
            "schema_version": "stage4a-photo-challenge-summary/v1",
            "implementation_version": IMPLEMENTATION_VERSION,
            "rows": len(rows),
            "gallery_rows": len(gallery),
            "counts_by_category": dict(sorted(categories.items())),
            "media_available_by_category": dict(sorted(available.items())),
            "input_checksums": input_checksums,
            "input_fingerprint": input_fingerprint,
            "safety": {
                "source_photos_opened": False,
                "legacy_roots_enumerated": False,
                "media_limited_to_existing_generated_review_artifacts": True,
            },
        }
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        success = {
            "schema_version": "stage4a-photo-challenge-success/v1",
            "implementation_version": IMPLEMENTATION_VERSION,
            "input_fingerprint": input_fingerprint,
            "examples_sha256": _sha256(stage / "examples.parquet"),
            "manifest_sha256": _sha256(stage / "manifest.json"),
            "summary_sha256": _sha256(stage / "summary.json"),
            "rows": len(rows),
            "gallery_rows": len(gallery),
        }
        (stage / "success.json").write_text(
            json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(stage, 0o770)
        for artifact in stage.iterdir():
            os.chmod(artifact, 0o660)
        os.replace(stage, output_dir)
        return success
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


__all__ = [
    "IMPLEMENTATION_VERSION",
    "PhotoChallengeInputs",
    "build_examples",
    "build_photo_challenge_run",
    "select_gallery",
]
