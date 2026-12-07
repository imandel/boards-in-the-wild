"""Freeze complete F/B × VLM-retained photo groups for set-level matching benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.registration_manifest import _load_catalog_locations, _root_relative


def _order(namespace: str, value: str) -> str:
    return hashlib.sha256(f"{namespace}:{value}".encode()).hexdigest()


def _tier(score: float) -> str:
    if score < 25:
        return "accepted_below_25"
    if score < 75:
        return "accepted_25_75"
    if score < 150:
        return "accepted_75_150"
    return "accepted_150_plus"


def build(
    *,
    candidate_plan_path: Path,
    accepted_path: Path,
    reviewed_benchmark_path: Path,
    renders_path: Path,
    catalog_paths: dict[str, Path],
    roots: dict[str, Path],
    output_dir: Path,
    accepted_per_tier: int = 75,
    reviewed_boards: int = 100,
    unlabeled_boards: int = 200,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    accepted_rows = pq.read_table(accepted_path).to_pylist()
    accepted: dict[tuple[str, str, str], dict[str, Any]] = {}
    board_tiers: defaultdict[str, set[str]] = defaultdict(set)
    for row in accepted_rows:
        key = (row["normalized_board_id"], row["side"], row["image_path"])
        value = {"score": float(row["score"]), "tier": _tier(float(row["score"]))}
        accepted[key] = value
        board_tiers[row["normalized_board_id"]].add(value["tier"])
    reviewed_rows = [
        row
        for row in pq.read_table(reviewed_benchmark_path).to_pylist()
        if row["row_kind"] == "reviewed_near_miss"
    ]
    reviewed = {
        (row["normalized_board_id"], row["side"], row["photo_path"]): row for row in reviewed_rows
    }
    reviewed_board_ids = {row["normalized_board_id"] for row in reviewed_rows}

    render_sha = {
        (row["normalized_board_id"], row["side"], row["render_variant"]): row["render_sha256"]
        for row in pq.read_table(
            renders_path,
            columns=["normalized_board_id", "side", "render_variant", "render_sha256", "success"],
        ).to_pylist()
        if row["success"]
    }
    columns = [
        "candidate_edge_id",
        "photo_file_id",
        "image_path",
        "design_id",
        "cad_asset_id",
        "normalized_board_id",
        "normalized_board_path",
        "canonical_format",
        "side",
        "render_variant",
        "render_path",
        "include_for_matching",
        "effective_decision",
        "prefilter_policy_reason",
        "provenance_strength",
        "edge_family",
    ]
    preference = {"v3_base": 0, "base": 1, "v3_clip_bold": 2, "clip_bold": 3}
    pairs: dict[tuple[str, str, str], dict[str, Any]] = {}
    available_columns = set(pq.read_schema(candidate_plan_path).names)
    for row in pq.read_table(
        candidate_plan_path, columns=[column for column in columns if column in available_columns]
    ).to_pylist():
        if not row["include_for_matching"] or row["effective_decision"] != "MATCH_CANDIDATE":
            continue
        key = (row["normalized_board_id"], row["side"], row["image_path"])
        existing = pairs.get(key)
        if existing is None or preference.get(row["render_variant"], 99) < preference.get(
            existing["render_variant"], 99
        ):
            pairs[key] = row
    board_photo_counts: defaultdict[str, set[str]] = defaultdict(set)
    board_sides: defaultdict[str, set[str]] = defaultdict(set)
    for normalized_board_id, side, image_path in pairs:
        board_photo_counts[normalized_board_id].add(image_path)
        board_sides[normalized_board_id].add(side)
    eligible_boards = {
        board
        for board, photos in board_photo_counts.items()
        if len(photos) >= 2 and len(board_sides[board]) >= 1
    }

    selected_boards: set[str] = set()
    for tier in ("accepted_150_plus", "accepted_75_150", "accepted_25_75", "accepted_below_25"):
        candidates = sorted(
            [board for board in eligible_boards if tier in board_tiers.get(board, set())],
            key=lambda value: _order(f"set-level-{tier}/v1", value),
        )
        selected_boards.update(candidates[:accepted_per_tier])
    challenge = sorted(
        eligible_boards & reviewed_board_ids,
        key=lambda value: _order("set-level-reviewed/v1", value),
    )
    selected_boards.update(challenge[:reviewed_boards])
    unlabeled = sorted(
        eligible_boards - set(board_tiers) - reviewed_board_ids,
        key=lambda value: _order("set-level-unlabeled/v1", value),
    )
    selected_boards.update(unlabeled[:unlabeled_boards])

    planned: list[dict[str, Any]] = []
    skipped_outside_registered_roots = 0
    for key, row in pairs.items():
        normalized_board_id, side, image_path = key
        if normalized_board_id not in selected_boards:
            continue
        if _root_relative(image_path, roots) is None:
            skipped_outside_registered_roots += 1
            continue
        accepted_evidence = accepted.get(key)
        review = reviewed.get(key)
        planned.append(
            {
                "pair_id": "set_pair_" + hashlib.sha256("\0".join(key).encode()).hexdigest()[:24],
                "board_group_id": normalized_board_id,
                "board_side_group_id": f"{normalized_board_id}:{side}",
                "normalized_board_id": normalized_board_id,
                "normalized_board_path": row["normalized_board_path"],
                "design_id": row["design_id"],
                "cad_asset_id": row["cad_asset_id"],
                "canonical_format": row["canonical_format"],
                "side": side,
                "render_variant": row["render_variant"],
                "render_path": row["render_path"],
                "render_sha256": render_sha.get(
                    (normalized_board_id, side, row["render_variant"]), ""
                ),
                "photo_file_id_legacy": row["photo_file_id"],
                "photo_path": image_path,
                "prefilter_policy_reason": row.get("prefilter_policy_reason", ""),
                "edge_family": row.get("edge_family", "legacy_match_plan_v0"),
                "provenance_strength": float(row.get("provenance_strength", 1.0)),
                "legacy_accepted_target": accepted_evidence is not None,
                "legacy_score": accepted_evidence["score"] if accepted_evidence else None,
                "legacy_score_tier": accepted_evidence["tier"]
                if accepted_evidence
                else "unlabeled",
                "reviewed_task": review["derived_task"] if review else "",
                "review_label": review["review_label"] if review else "",
                "selection_strata": ",".join(
                    sorted(
                        ({"reviewed"} if normalized_board_id in reviewed_board_ids else set())
                        | board_tiers.get(normalized_board_id, set())
                        | ({"unlabeled_board"} if normalized_board_id not in board_tiers else set())
                    )
                ),
            }
        )
    planned.sort(key=lambda row: row["pair_id"])

    needed = {logical_root: set() for logical_root in roots}
    for row in planned:
        resolved = _root_relative(row["photo_path"], roots)
        if resolved is None:
            raise ValueError(f"photo outside registered roots: {row['photo_path']}")
        needed[resolved[0]].add(resolved[1])
    catalog = _load_catalog_locations(catalog_paths, needed)
    validated_planned: list[dict[str, Any]] = []
    skipped_absent_from_catalog = 0
    for row in planned:
        logical_root, relative = _root_relative(row["photo_path"], roots) or ("", "")
        location = catalog.get((logical_root, relative))
        if location is None or location["entry_type"] != "file" or location["stat_status"] != "ok":
            skipped_absent_from_catalog += 1
            continue
        row.update(
            {
                "source_snapshot_id": location["snapshot_id"],
                "photo_file_location_id": location["file_location_id"],
                "logical_root_id": logical_root,
                "relative_path": relative,
                "path_bytes_b64": location["path_bytes_b64"] or "",
                "catalog_size_bytes": int(location["size_bytes"]),
                "catalog_mtime_ns": int(location["mtime_ns"]),
                "catalog_content_sha256": location["content_sha256"] or "",
            }
        )
        validated_planned.append(row)
    planned = validated_planned

    files: dict[str, dict[str, Any]] = {}
    for row in planned:
        files.setdefault(
            row["photo_file_location_id"],
            {
                "file_location_id": row["photo_file_location_id"],
                "source_snapshot_id": row["source_snapshot_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row["path_bytes_b64"],
                "absolute_path_runtime": row["photo_path"],
                "catalog_size_bytes": row["catalog_size_bytes"],
                "catalog_mtime_ns": row["catalog_mtime_ns"],
                "catalog_content_sha256": row["catalog_content_sha256"],
                "purpose": "set_level_matching_photo",
            },
        )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pairs_path = stage / "pairs.parquet"
    files_path = stage / "input_files.parquet"
    pq.write_table(pa.Table.from_pylist(planned), pairs_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(list(files.values())), files_path, compression="zstd")
    board_counts = Counter(
        "reviewed"
        if board in reviewed_board_ids
        else "accepted"
        if board in board_tiers
        else "unlabeled"
        for board in selected_boards
    )
    summary = {
        "schema_version": "set-level-vlm-retained-benchmark/v1",
        "boards": len(selected_boards),
        "board_sides": len({row["board_side_group_id"] for row in planned}),
        "candidate_pairs": len(planned),
        "unique_photos": len(files),
        "unique_renders": len({row["render_sha256"] or row["render_path"] for row in planned}),
        "legacy_targets": sum(row["legacy_accepted_target"] for row in planned),
        "reviewed_candidates": sum(bool(row["reviewed_task"]) for row in planned),
        "skipped_pairs_outside_registered_roots": skipped_outside_registered_roots,
        "skipped_pairs_absent_from_catalog": skipped_absent_from_catalog,
        "board_strata_primary": dict(sorted(board_counts.items())),
        "pairs_by_legacy_tier": dict(
            sorted(Counter(row["legacy_score_tier"] for row in planned).items())
        ),
        "inputs": {
            "candidate_plan_sha256": sha256_file(candidate_plan_path),
            "accepted_sha256": sha256_file(accepted_path),
            "reviewed_benchmark_sha256": sha256_file(reviewed_benchmark_path),
            "renders_sha256": sha256_file(renders_path),
            "catalog_sha256": {
                key: sha256_file(path) for key, path in sorted(catalog_paths.items())
            },
        },
        "labels_requested": False,
        "legacy_scores_are_strata_not_truth": True,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "set-level-vlm-retained-benchmark-success/v1",
        "pairs_sha256": sha256_file(pairs_path),
        "input_files_sha256": sha256_file(files_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-plan", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--reviewed-benchmark", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--catalog", action="append", required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--accepted-per-tier", type=int, default=75)
    parser.add_argument("--reviewed-boards", type=int, default=100)
    parser.add_argument("--unlabeled-boards", type=int, default=200)
    args = parser.parse_args()

    def parse_pairs(values: list[str]) -> dict[str, Path]:
        return {key: Path(path) for key, path in (value.split("=", 1) for value in values)}

    print(
        json.dumps(
            build(
                candidate_plan_path=args.candidate_plan,
                accepted_path=args.accepted,
                reviewed_benchmark_path=args.reviewed_benchmark,
                renders_path=args.renders,
                catalog_paths=parse_pairs(args.catalog),
                roots=parse_pairs(args.root),
                output_dir=args.output_dir,
                accepted_per_tier=args.accepted_per_tier,
                reviewed_boards=args.reviewed_boards,
                unlabeled_boards=args.unlabeled_boards,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
