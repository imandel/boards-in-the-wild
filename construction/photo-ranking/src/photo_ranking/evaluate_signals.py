"""Evaluate full-image and board-crop priors on frozen candidate groups."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def read(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def summary(groups: dict[str, list[dict[str, Any]]], score: dict[str, float], caps: list[int]) -> list[dict[str, Any]]:
    result = []
    for cap in caps:
        successes = 0
        selected = 0
        by_bucket: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for rows in groups.values():
            ranked = sorted(rows, key=lambda row: (-score.get(row["example_id"], float("-inf")), row["example_id"]))
            keep = ranked[:cap]
            won = any(row["is_accepted_reference"] for row in keep)
            successes += won
            selected += len(keep)
            bucket = rows[0]["benchmark_bucket"]
            by_bucket[bucket][0] += won
            by_bucket[bucket][1] += 1
        result.append({
            "cap": cap,
            "groups": len(groups),
            "accepted_reference_recall": successes / len(groups),
            "selected": selected,
            "by_bucket": {name: {"wins": wins, "groups": total, "recall": wins / total} for name, (wins, total) in sorted(by_bucket.items())},
        })
    return result


def diverse_selection(
    rows: list[dict[str, Any]], scores: dict[str, dict[str, float]], cap: int
) -> list[dict[str, Any]]:
    """Take top candidates from complementary signals before rank-sum fill."""
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for name in ("full_siglip", "component_evidence", "detector_board_score", "crop_populated"):
        candidate = max(
            (row for row in rows if row["example_id"] not in selected_ids),
            key=lambda row: (scores[name].get(row["example_id"], float("-inf")), row["example_id"]),
            default=None,
        )
        if candidate is not None and len(selected) < cap:
            selected.append(candidate)
            selected_ids.add(candidate["example_id"])
    if len(selected) == cap:
        return selected
    ranks: dict[str, dict[str, int]] = {}
    for name, values in scores.items():
        ranks[name] = {
            row["example_id"]: index
            for index, row in enumerate(
                sorted(rows, key=lambda row: (-values.get(row["example_id"], float("-inf")), row["example_id"]))
            )
        }
    fill = sorted(
        (row for row in rows if row["example_id"] not in selected_ids),
        key=lambda row: (sum(rank[row["example_id"]] for rank in ranks.values()), row["example_id"]),
    )
    return [*selected, *fill[: cap - len(selected)]]


def diverse_summary(
    groups: dict[str, list[dict[str, Any]]], scores: dict[str, dict[str, float]], caps: list[int]
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    result = []
    selections: dict[str, list[str]] = {}
    for cap in caps:
        wins = 0
        per_bucket: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for group_id, rows in groups.items():
            selected = diverse_selection(rows, scores, cap)
            selections[f"{group_id}:k{cap}"] = [row["example_id"] for row in selected]
            won = any(row["is_accepted_reference"] for row in selected)
            wins += won
            per_bucket[rows[0]["benchmark_bucket"]][0] += won
            per_bucket[rows[0]["benchmark_bucket"]][1] += 1
        result.append({
            "cap": cap,
            "groups": len(groups),
            "accepted_reference_recall": wins / len(groups),
            "selected": sum(len(diverse_selection(rows, scores, cap)) for rows in groups.values()),
            "by_bucket": {name: {"wins": win, "groups": total, "recall": win / total} for name, (win, total) in sorted(per_bucket.items())},
        })
    return result, selections


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--full-scores", type=Path, required=True)
    parser.add_argument("--crop-scores", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--component-predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read(args.groups):
        groups[row["group_id"]].append(row)
    full = {row["example_id"]: float(row["legacy_siglip_keep_score"]) for row in read(args.full_scores) if row["status"] == "ok"}
    crop = {row["example_id"]: row for row in read(args.crop_scores)}
    detector = {row["id"]: row["predictions"][0]["score"] if row["predictions"] else 0.0 for row in json.loads(args.predictions.read_text())}
    components = {
        row["id"]: sum(prediction["score"] for prediction in row["predictions"])
        for row in json.loads(args.component_predictions.read_text())
    }
    scores = {
        "full_siglip": full,
        "crop_populated": {identifier: float(row["fully_populated_score"]) for identifier, row in crop.items()},
        "crop_populated_or_partial": {identifier: float(row["fully_populated_score"] + 0.5 * row["partial_score"]) for identifier, row in crop.items()},
        "detector_board_score": detector,
        "component_evidence": components,
        "full_siglip_plus_crop": {identifier: 0.5 * full[identifier] + 0.5 * crop[identifier]["fully_populated_score"] for identifier in crop if identifier in full},
    }
    caps = [1, 2, 3, 4, 5]
    diverse, selections = diverse_summary(groups, scores, caps)
    report = {
        "methods": {name: summary(groups, values, caps) for name, values in scores.items()},
        "diverse_first_batch": diverse,
        "diverse_signal_order": ["full_siglip", "component_evidence", "detector_board_score", "crop_populated"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "signal_evaluation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.out / "diverse_selections.json").write_text(json.dumps(selections, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
