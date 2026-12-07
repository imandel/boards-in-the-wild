"""Build a small manifest-bound adversarial pre-match ranking benchmark."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "photo-ranking-adversarial-benchmark/v1"


def read(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-manifest", type=Path, required=True)
    parser.add_argument("--full-groups", type=Path, required=True)
    parser.add_argument("--full-scores", type=Path, required=True)
    parser.add_argument("--human-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-bucket", type=int, default=60)
    parser.add_argument("--initial-cap", type=int, default=8)
    args = parser.parse_args()
    manifest = {row["example_id"]: row for row in read(args.full_manifest)}
    scores = {row["example_id"]: row for row in read(args.full_scores) if row["status"] == "ok"}
    human_by_path = {row["source_photo_path"]: row for row in read(args.human_evidence)}
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read(args.full_groups):
        if row["example_id"] in scores:
            by_group[row["group_id"]].append(row)

    buckets: dict[str, list[tuple[str, list[dict[str, Any]], int]]] = defaultdict(list)
    for group_id, rows in by_group.items():
        if not any(row["is_accepted_reference"] for row in rows):
            continue
        ranked = sorted(
            rows,
            key=lambda row: (-float(scores[row["example_id"]]["legacy_siglip_keep_score"]), row["example_id"]),
        )
        rank = min(index + 1 for index, row in enumerate(ranked) if row["is_accepted_reference"])
        bucket = "siglip_rank_1" if rank == 1 else "siglip_rank_2_to_5" if rank <= 5 else "siglip_rank_gt_5"
        buckets[bucket].append((group_id, ranked, rank))

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for bucket, candidates in sorted(buckets.items()):
        # Stable and source/diversity-friendly: one group per source design first.
        seen_designs: set[str] = set()
        chosen = []
        for group_id, ranked, rank in sorted(candidates, key=lambda item: (item[1][0]["design_id"], item[0])):
            design = ranked[0]["design_id"]
            if design in seen_designs:
                continue
            seen_designs.add(design)
            chosen.append((group_id, ranked, rank))
            if len(chosen) == args.per_bucket:
                break
        for group_id, ranked, rank in chosen:
            keep = ranked if args.initial_cap == 0 else ranked[: args.initial_cap]
            keep += [row for row in ranked if row["is_accepted_reference"] and row not in keep]
            for row in keep:
                item = dict(row)
                item["siglip_rank_of_first_accepted"] = rank
                item["benchmark_bucket"] = bucket
                selected.append(item)
                selected_ids.add(item["example_id"])

    image_rows = []
    for identifier in sorted(selected_ids):
        row = dict(manifest[identifier])
        human = human_by_path.get(row["source_photo_path"], {})
        row["human_decision"] = human.get("human_decision", "")
        row["human_reject_type"] = human.get("model_reject_type", "")
        image_rows.append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(selected), args.out / "candidate_groups.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(image_rows), args.out / "input_manifest.parquet", compression="zstd")
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_unpromoted",
        "groups": len({row["group_id"] for row in selected}),
        "images": len(image_rows),
        "rows": len(selected),
        "buckets": {bucket: len({row["group_id"] for row in selected if row["benchmark_bucket"] == bucket}) for bucket in sorted(buckets)},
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
