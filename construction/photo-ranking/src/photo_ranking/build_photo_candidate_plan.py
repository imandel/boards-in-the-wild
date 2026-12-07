"""Freeze the Stage 4A photo candidate plan consumed by the geometric matcher.

For each render/match subject (normalized_board_id, side) with a successful base render,
gather every manifested photo of the designs crosswalked to that board, order them by the
frozen ranking key, and assign deterministic matcher batches of eight. Every subject is
preserved, including CAD-only subjects with zero candidate photos. Nothing is deleted;
design-promiscuous gallery content is demoted, not removed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from photo_ranking.gemini_batch_smoke import sha256

VERSION = "ecad-photo-candidate-plan/v1"
BATCH_SIZE = 8
ROUTE_ORDER = {"PRIMARY": 0, "FALLBACK": 1, "DEFERRED": 2}
RANKING_KEY = "(route_order, design_promiscuous_3plus, -sam_max_score, file_location_id)"


def config_fingerprint() -> str:
    payload = json.dumps(
        {"version": VERSION, "batch_size": BATCH_SIZE, "ranking_key": RANKING_KEY, "route_order": ROUTE_ORDER},
        sort_keys=True,
    )
    return sha256_str(payload)


def sha256_str(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam", type=Path, required=True)
    parser.add_argument("--gemini", type=Path, required=True)
    parser.add_argument("--multiplicity", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")

    gemini = {
        row["file_location_id"]: row
        for row in pq.read_table(
            args.gemini, columns=["file_location_id", "predicted_route", "predicted_label", "status"]
        ).to_pylist()
    }
    multiplicity = {
        row["file_location_id"]: row
        for row in pq.read_table(
            args.multiplicity,
            columns=["file_location_id", "content_media_sha256_768", "content_design_count", "design_promiscuous_3plus"],
        ).to_pylist()
    }
    sam_rows = pq.read_table(args.sam).to_pylist()
    photos_by_design: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sam_rows:
        for design_id in dict.fromkeys(row["legacy_design_ids"]):
            photos_by_design[design_id].append(row)

    render_rows = pq.read_table(
        args.renders,
        columns=["normalized_board_id", "side", "design_id", "render_variant", "success", "render_path", "render_size_bytes", "render_sha256"],
    ).to_pylist()
    subjects: dict[tuple[str, str], dict[str, Any]] = {}
    for row in render_rows:
        if not (row["success"] and row["render_variant"] == "base"):
            continue
        key = (row["normalized_board_id"], row["side"])
        if key in subjects:
            raise RuntimeError(f"duplicate base render subject: {key}")
        subjects[key] = row

    candidate_rows: list[dict[str, Any]] = []
    subject_rows: list[dict[str, Any]] = []
    for (normalized_board_id, side), render in sorted(subjects.items()):
        design_id = render["design_id"]
        pool: dict[str, dict[str, Any]] = {}
        for photo in photos_by_design.get(design_id, []):
            pool.setdefault(photo["file_location_id"], photo)

        def sort_key(photo: dict[str, Any]) -> tuple:
            route = gemini[photo["file_location_id"]]["predicted_route"]
            promiscuous = multiplicity[photo["file_location_id"]]["design_promiscuous_3plus"]
            return (ROUTE_ORDER.get(route, 3), 1 if promiscuous else 0, -photo["max_score"], photo["file_location_id"])

        ranked = sorted(pool.values(), key=sort_key)
        route_counts: Counter[str] = Counter()
        for index, photo in enumerate(ranked, 1):
            gem = gemini[photo["file_location_id"]]
            mult = multiplicity[photo["file_location_id"]]
            route_counts[gem["predicted_route"]] += 1
            boxes = photo["boxes_xyxy_normalized"][:2]
            scores = photo["scores"][:2]
            candidate_rows.append(
                {
                    "normalized_board_id": normalized_board_id,
                    "side": side,
                    "design_id": design_id,
                    "candidate_rank": index,
                    "matcher_batch_index": (index - 1) // BATCH_SIZE + 1,
                    "example_id": photo["example_id"],
                    "file_location_id": photo["file_location_id"],
                    "predicted_route": gem["predicted_route"],
                    "predicted_label": gem["predicted_label"],
                    "sam_max_score": photo["max_score"],
                    "sam_instance_count": photo["instance_count"],
                    "top_boxes_xyxy_normalized": boxes,
                    "top_box_scores": scores,
                    "content_media_sha256_768": mult["content_media_sha256_768"],
                    "content_design_count": mult["content_design_count"],
                    "design_promiscuous_3plus": mult["design_promiscuous_3plus"],
                    "source_dataset": photo["source_dataset"],
                    "source_format": photo["source_format"],
                    "snapshot_id": photo["snapshot_id"],
                    "logical_root_id": photo["logical_root_id"],
                    "relative_path": photo["relative_path"],
                    "source_photo_path": photo["source_photo_path"],
                    "catalog_size_bytes": photo["catalog_size_bytes"],
                    "catalog_mtime_ns": photo["catalog_mtime_ns"],
                    "legacy_file_id": photo["legacy_file_id"],
                }
            )
        subject_rows.append(
            {
                "normalized_board_id": normalized_board_id,
                "side": side,
                "design_id": design_id,
                "candidate_count": len(ranked),
                "batch_count": (len(ranked) + BATCH_SIZE - 1) // BATCH_SIZE,
                "status": "has_candidates" if ranked else "no_candidates",
                "route_primary": route_counts["PRIMARY"],
                "route_fallback": route_counts["FALLBACK"],
                "route_deferred": route_counts["DEFERRED"],
                "has_primary_candidate": route_counts["PRIMARY"] > 0,
                "render_path": render["render_path"],
                "render_size_bytes": render["render_size_bytes"],
                "render_sha256": render["render_sha256"],
            }
        )

    candidate_rows.sort(key=lambda row: (row["normalized_board_id"], row["side"], row["candidate_rank"]))
    subject_rows.sort(key=lambda row: (row["normalized_board_id"], row["side"]))

    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    plan_path = temporary / "photo_candidate_plan.parquet"
    subject_path = temporary / "candidate_plan_subjects.parquet"
    pq.write_table(pa.Table.from_pylist(candidate_rows), plan_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(subject_rows), subject_path, compression="zstd")

    with_candidates = [row for row in subject_rows if row["status"] == "has_candidates"]
    summary = {
        "implementation_version": VERSION,
        "status": "complete",
        "config_fingerprint": config_fingerprint(),
        "batch_size": BATCH_SIZE,
        "ranking_key": RANKING_KEY,
        "subjects": len(subject_rows),
        "subjects_with_candidates": len(with_candidates),
        "subjects_no_candidates": sum(row["status"] == "no_candidates" for row in subject_rows),
        "subjects_with_primary": sum(row["has_primary_candidate"] for row in subject_rows),
        "candidate_rows": len(candidate_rows),
        "candidates_in_batch_1": sum(row["matcher_batch_index"] == 1 for row in candidate_rows),
        "subjects_needing_batch_2plus": sum(row["batch_count"] > 1 for row in with_candidates),
        "subjects_needing_batch_3plus": sum(row["batch_count"] > 2 for row in with_candidates),
        "route_counts": dict(sorted(Counter(row["predicted_route"] for row in candidate_rows).items())),
        "promiscuous_candidate_rows": sum(row["design_promiscuous_3plus"] for row in candidate_rows),
        "max_candidates_per_subject": max((row["candidate_count"] for row in subject_rows), default=0),
    }
    summary_path = temporary / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-photo-candidate-plan-artifacts/v1",
        "inputs": {
            "sam_sha256": sha256(args.sam),
            "gemini_sha256": sha256(args.gemini),
            "multiplicity_sha256": sha256(args.multiplicity),
            "renders_sha256": sha256(args.renders),
        },
        "config_fingerprint": config_fingerprint(),
        "outputs": {
            "photo_candidate_plan.parquet": {"sha256": sha256(plan_path), "rows": len(candidate_rows)},
            "candidate_plan_subjects.parquet": {"sha256": sha256(subject_path), "rows": len(subject_rows)},
            "summary.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (temporary / "success.json").write_text(
        json.dumps(
            {"status": "complete", "artifact_manifest_sha256": sha256(artifact_path)},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
