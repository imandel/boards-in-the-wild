"""Build task-preserving labeled evidence and a mixed-board SAM review seed."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pyarrow as pa
import pyarrow.parquet as pq

from photo_ranking.runtime_paths import parse_root_bindings, split_registered_path

VERSION = "ecad-photo-instance-benchmark/v1"


def read(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def stable_id(namespace: str, *parts: str) -> str:
    payload = "\0".join((namespace, *parts)).encode()
    return f"{namespace}_{hashlib.sha256(payload).hexdigest()[:24]}"


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, action="append", required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--actual-challenge", type=Path, required=True)
    parser.add_argument("--photo-labels", type=Path, required=True)
    parser.add_argument("--crop-examples", type=Path, required=True)
    parser.add_argument("--crop-verified-model", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--coco-labels", type=Path, required=True)
    parser.add_argument("--rescue-labels", type=Path, required=True)
    parser.add_argument("--crop-requests", type=Path, required=True)
    parser.add_argument("--hard-negatives", type=Path, required=True)
    parser.add_argument("--vlm-cheap", type=Path, required=True)
    parser.add_argument("--vlm-premium", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roots = parse_root_bindings(args.root)
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    args.out.mkdir(parents=True)

    full_rows = read(args.full_manifest)
    full_by_path = {row["source_photo_path"]: row for row in full_rows}
    full_by_prefilter = {
        identifier: row for row in full_rows for identifier in row.get("legacy_photo_prefilter_ids", [])
    }
    full_by_file = {row["legacy_file_id"]: row for row in full_rows if row.get("legacy_file_id")}
    catalog: dict[tuple[str, str], dict[str, Any]] = {}
    catalog_columns = [
        "file_location_id",
        "snapshot_id",
        "logical_root_id",
        "relative_path",
        "path_bytes_b64",
        "size_bytes",
        "mtime_ns",
        "entry_type",
        "stat_status",
    ]
    for path in args.catalog:
        for row in pq.read_table(path, columns=catalog_columns).to_pylist():
            if row["entry_type"] == "file" and row["stat_status"] == "ok":
                catalog[(row["logical_root_id"], row["relative_path"])] = row

    def lookup_photo(
        source_path: str, photo_prefilter_id: str = "", legacy_file_id: str = ""
    ) -> dict[str, Any] | None:
        if photo_prefilter_id and photo_prefilter_id in full_by_prefilter:
            return full_by_prefilter[photo_prefilter_id]
        if legacy_file_id and legacy_file_id in full_by_file:
            return full_by_file[legacy_file_id]
        if source_path in full_by_path:
            return full_by_path[source_path]
        try:
            logical_root, relative = split_registered_path(source_path, roots)
        except ValueError:
            return None
        item = catalog.get((logical_root, relative))
        for _ in range(2):
            if item is not None or "%" not in relative:
                break
            relative = unquote(relative)
            item = catalog.get((logical_root, relative))
        if item is None:
            return None
        example_id = "photo_assessment_" + hashlib.sha256(
            f"{logical_root}\0{relative}".encode()
        ).hexdigest()[:24]
        return {
            "example_id": example_id,
            "subject_id": example_id,
            "legacy_photo_prefilter_ids": [photo_prefilter_id] if photo_prefilter_id else [],
            "legacy_file_id": legacy_file_id,
            "legacy_design_ids": [],
            "source_dataset": "",
            "source_format": "",
            "source_photo_path": str(roots[logical_root].joinpath(*Path(relative).parts)),
            "snapshot_id": item["snapshot_id"],
            "file_location_id": item["file_location_id"],
            "logical_root_id": logical_root,
            "relative_path": relative,
            "path_bytes_b64": item["path_bytes_b64"],
            "catalog_size_bytes": item["size_bytes"],
            "catalog_mtime_ns": item["mtime_ns"],
            "purpose": "instance_benchmark_catalog_crosswalk",
            "output_namespace": str(args.out),
        }
    observations: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    def add(
        *,
        task: str,
        subject_type: str,
        subject_id: str,
        source_photo_path: str,
        media_path: str,
        label: str,
        label_source: str,
        label_strength: str,
        notes: str = "",
        region_json: str = "",
        homography_json: str = "",
        payload: dict[str, Any] | None = None,
        photo_prefilter_id: str = "",
        legacy_file_id: str = "",
    ) -> None:
        photo = lookup_photo(source_photo_path, photo_prefilter_id, legacy_file_id)
        if source_photo_path and photo is None:
            issues.append(
                {
                    "task": task,
                    "subject_id": subject_id,
                    "source_photo_path": source_photo_path,
                    "reason": "not_in_full_manifest",
                }
            )
        observations.append(
            {
                "observation_id": stable_id("instance_label", task, label_source, subject_id),
                "task": task,
                "subject_type": subject_type,
                "subject_id": subject_id,
                "photo_example_id": photo["example_id"] if photo else "",
                "file_location_id": photo["file_location_id"] if photo else "",
                "source_photo_path": source_photo_path,
                "media_path": media_path,
                "label": label,
                "label_source": label_source,
                "label_strength": label_strength,
                "notes": notes,
                "region_json": region_json,
                "homography_json": homography_json,
                "native_payload_json": json.dumps(payload or {}, sort_keys=True, default=str),
            }
        )

    actual = read(args.actual_challenge)
    for row in actual:
        add(
            task="whole_image_candidate_decision",
            subject_type="photo",
            subject_id=row["example_id"],
            source_photo_path=row["source_photo_path"],
            media_path=row["source_photo_path"],
            label=row["human_decision"],
            label_source=row["evidence_source"],
            label_strength="human_direct",
            notes=row["comment"],
            payload=row,
            photo_prefilter_id=row.get("photo_prefilter_id", ""),
        )

    photo_labels = json.loads(args.photo_labels.read_text())
    for path, label in sorted(photo_labels.items()):
        add(
            task="whole_image_usability",
            subject_type="photo",
            subject_id=stable_id("legacy_photo_label", path),
            source_photo_path=path,
            media_path=path,
            label=label,
            label_source="legacy_kicad_cli_photo_labels",
            label_strength="human_direct",
        )

    hard_negatives = read(args.hard_negatives)
    for row in hard_negatives:
        if row.get("benchmark_class") != "user_rejected_tiny_grounding_dino":
            continue
        add(
            task="whole_image_useful_board_presence",
            subject_type="photo",
            subject_id=row["example_id"],
            source_photo_path=row["source_photo_path"],
            media_path=row["source_photo_path"],
            label="no_useful_board",
            label_source="user_visual_review_2026-07-13",
            label_strength="human_direct_conversation",
        )

    crop_examples = {row["example_id"]: row for row in read(args.crop_examples)}
    verified = {row["example_id"]: row for row in jsonl(args.crop_verified_model) if row["status"] == "ok"}
    if set(crop_examples) != set(verified):
        raise RuntimeError("verified 19-crop predictions do not exactly cover crop examples")
    for example_id, row in crop_examples.items():
        prediction = verified[example_id]
        add(
            task="board_region_semantic_route",
            subject_type="derived_board_crop",
            subject_id=example_id,
            source_photo_path=row["source_photo_path"],
            media_path=row["generated_media_path"],
            label=prediction["routing_tier"],
            label_source="manual_crop_eval_v1_verified_gemini35_prediction",
            label_strength="human_verified_region_label",
            region_json=json.dumps(row["detector_bbox"]),
            payload={"example": row, "verified_prediction": prediction},
        )

    accepted = read(args.accepted)
    accepted_by_match = {row["match_candidate_id"]: row for row in accepted}
    for row in accepted:
        add(
            task="legacy_accepted_geometric_relation",
            subject_type="cad_photo_relation",
            subject_id=row["match_candidate_id"],
            source_photo_path=row["source_photo_path"],
            media_path=row["source_photo_path"],
            label="accepted",
            label_source="accepted_match_selection_v4",
            label_strength="weak_geometric_positive",
            notes=row.get("user_note", ""),
            homography_json=row.get("H_raw_json", ""),
            payload={key: row.get(key) for key in ("cad_asset_id", "side", "score", "accept_reason")},
            legacy_file_id=row.get("photo_file_id", ""),
        )

    for row in read(args.coco_labels):
        accepted_row = accepted_by_match.get(row["match_candidate_id"])
        source_path = accepted_row["source_photo_path"] if accepted_row else ""
        add(
            task="matched_region_projection_review",
            subject_type="cad_board_region_relation",
            subject_id=row["candidate_id"],
            source_photo_path=source_path,
            media_path=row["side_by_side"],
            label=row["label"],
            label_source="coco_overlay_side_by_side_labels_v0",
            label_strength="human_downstream_region_review",
            notes=row["notes"],
            homography_json=accepted_row.get("H_raw_json", "") if accepted_row else "",
            payload=row,
            legacy_file_id=accepted_row.get("photo_file_id", "") if accepted_row else "",
        )

    for row in read(args.rescue_labels):
        add(
            task="relation_rescue_decision",
            subject_type="cad_photo_relation",
            subject_id=row["reject_match_candidate_id"],
            source_photo_path=row["reject_photo_path"],
            media_path=row["reject_photo_path"],
            label=row["user_rescue_decision"],
            label_source="reject_rescue_labels_v0",
            label_strength="human_relation_review",
            notes=row["user_note"],
            payload=row,
        )

    for row in read(args.crop_requests):
        add(
            task="populated_region_crop_request",
            subject_type="photo",
            subject_id=row["match_candidate_id"],
            source_photo_path=row["source_photo_path"],
            media_path=row["source_photo_path"],
            label=row["status"],
            label_source="manual_photo_crop_requests_v0",
            label_strength="human_direct_region_instruction",
            notes=f"{row['crop_instruction']} | {row['note']}",
            payload=row,
        )

    challenge_rows = read(args.challenge)
    for row in challenge_rows:
        if row["category"] not in {"mixed_or_partial_scene_comment", "explicit_populated_region_crop"}:
            continue
        add(
            task="mixed_or_partial_scene_comment",
            subject_type="photo_or_generated_match_overlay",
            subject_id=row["example_id"],
            source_photo_path=row["source_photo_path"],
            media_path=row["generated_media_path"],
            label=row["human_decision"],
            label_source=row["evidence_source"],
            label_strength="human_direct_comment",
            notes=f"{row['comment']} | {row['crop_instruction']}",
            payload=row,
        )

    observations.sort(key=lambda row: row["observation_id"])
    pq.write_table(pa.Table.from_pylist(observations), args.out / "label_observations.parquet", compression="zstd")
    cheap = {row["example_id"]: row for row in jsonl(args.vlm_cheap)}
    premium = {row["example_id"]: row for row in jsonl(args.vlm_premium)}
    actual_by_id = {row["example_id"]: row for row in actual}
    seed_ids = {
        example_id
        for example_id in set(cheap) | set(premium)
        if cheap.get(example_id, {}).get("multiple_boards") == "yes"
        or premium.get(example_id, {}).get("multiple_boards") == "yes"
    }
    selected: list[tuple[str, str]] = [(example_id, "vlm_multiple_board_union") for example_id in sorted(seed_ids)]
    selected_paths = {actual_by_id[example_id]["source_photo_path"] for example_id in seed_ids}
    for row in challenge_rows:
        if row["category"] == "explicit_populated_region_crop" and row["source_photo_path"] not in selected_paths:
            selected.append((row["example_id"], "explicit_populated_region_crop"))
            selected_paths.add(row["source_photo_path"])
            actual_by_id[row["example_id"]] = row
    remaining = [row for row in actual if row["source_photo_path"] not in selected_paths]
    rejects = sorted(
        (row for row in remaining if row["human_decision"] == "REJECT"),
        key=lambda row: hashlib.sha256(("reject\0" + row["example_id"]).encode()).digest(),
    )[:8]
    selected.extend((row["example_id"], "human_reject_control") for row in rejects)
    selected_paths.update(row["source_photo_path"] for row in rejects)
    remaining = [row for row in actual if row["source_photo_path"] not in selected_paths]
    keeps_needed = max(0, 50 - len(selected))
    keeps = sorted(
        (row for row in remaining if row["human_decision"] == "MATCH_CANDIDATE"),
        key=lambda row: hashlib.sha256(("keep\0" + row["example_id"]).encode()).digest(),
    )[:keeps_needed]
    selected.extend((row["example_id"], "human_keep_control") for row in keeps)

    seed_rows = []
    seed_evidence = []
    for source_example_id, reason in selected:
        challenge = actual_by_id[source_example_id]
        photo = lookup_photo(
            challenge["source_photo_path"], challenge.get("photo_prefilter_id", "")
        )
        if photo is None:
            issues.append(
                {
                    "task": "mixed_instance_seed",
                    "subject_id": source_example_id,
                    "source_photo_path": challenge["source_photo_path"],
                    "reason": "not_in_full_manifest",
                }
            )
            continue
        seed = dict(photo)
        seed.update(
            {
                "benchmark_class": reason,
                "target_label": challenge.get("human_decision", ""),
                "label_source": challenge.get("evidence_source", ""),
                "purpose": "sam3_mixed_instance_review_seed",
                "output_namespace": str(args.out),
            }
        )
        seed_rows.append(seed)
        seed_evidence.append(
            {
                "example_id": photo["example_id"],
                "source_challenge_id": source_example_id,
                "seed_reason": reason,
                "human_decision": challenge.get("human_decision", ""),
                "human_comment": challenge.get("comment", ""),
                "cheap_vlm_json": json.dumps(cheap.get(source_example_id, {}), sort_keys=True),
                "premium_vlm_json": json.dumps(premium.get(source_example_id, {}), sort_keys=True),
            }
        )
    seed_rows.sort(key=lambda row: row["example_id"])
    seed_evidence.sort(key=lambda row: row["example_id"])
    pq.write_table(pa.Table.from_pylist(seed_rows), args.out / "mixed_seed_manifest.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(seed_evidence), args.out / "mixed_seed_evidence.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(issues), args.out / "crosswalk_issues.parquet", compression="zstd")

    summary = {
        "implementation_version": VERSION,
        "status": "experimental_unpromoted",
        "label_observations": len(observations),
        "task_counts": dict(sorted(Counter(row["task"] for row in observations).items())),
        "label_source_counts": dict(sorted(Counter(row["label_source"] for row in observations).items())),
        "crosswalk_issues": len(issues),
        "mixed_seed_images": len(seed_rows),
        "mixed_seed_reason_counts": dict(sorted(Counter(row["seed_reason"] for row in seed_evidence).items())),
        "source_roots_enumerated": False,
        "source_images_read": False,
        "source_images_copied": False,
        "source_images_modified": False,
        "source_content_hashed": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
