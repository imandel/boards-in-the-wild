#!/usr/bin/env python3
"""Stage 8 relation/component funnel with denominators, for one merged namespace.

Reads only the merged product, its plan, the protection table and the accepted table.
Every count is stated against the accepted-mapping denominator it came from, and broken
down by protected role, source format, side and source group.

Usage: funnel.py --merge DIR --plan DIR --protection PARQUET --accepted PARQUET --output DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

VERSION = "stage8-paper-funnel/v1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def route(row: dict) -> str:
    if row["status"] != "succeeded":
        return "failed"
    details = json.loads(row["transform_details_json"] or "{}")
    if row["reason_code"] == "validated_marker_derived_boardfit_transform":
        return "marker:" + str(details.get("marker_fallback_trigger", "unknown"))
    if row["reason_code"] == "validated_board_graphics_svg_extent_fallback":
        return "ordinary:board_graphics_extent"
    return "ordinary:edge_extrema"


def build(args: argparse.Namespace) -> dict:
    merge, plan = Path(args.merge), Path(args.plan)
    accepted = {
        row["relation_id"]: row
        for row in pq.read_table(
            args.accepted, columns=["relation_id", "source_format", "side", "source_group"]
        ).to_pylist()
    }
    roles = {
        row["relation_id"]: row["protected_role"]
        for row in pq.read_table(args.protection, columns=["relation_id", "protected_role"]).to_pylist()
    }
    abstentions = {
        row["relation_id"]: row["reason_code"]
        for row in pq.read_table(plan / "planning_abstentions.parquet").to_pylist()
    }
    work = {
        row["relation_id"]: row
        for row in pq.read_table(plan / "work_items.parquet", columns=["relation_id", "render_policy"]).to_pylist()
    }
    transforms = {
        row["relation_id"]: row
        for row in pq.read_table(merge / "transforms.parquet").to_pylist()
    }
    projections = pq.read_table(
        merge / "projection_attempts.parquet",
        columns=["relation_id", "component_id", "geometry_source", "status", "reason_code"],
    ).to_pylist()
    occupancy = pq.read_table(
        merge / "occupancy_states.parquet", columns=["relation_id", "component_id", "cad_expected_population"]
    ).to_pylist()
    failures = pq.read_table(merge / "failures.parquet", columns=["stage", "reason_code"]).to_pylist()

    side_components: dict[str, int] = Counter(row["relation_id"] for row in occupancy)
    dnp: dict[str, int] = Counter(
        row["relation_id"] for row in occupancy if row["cad_expected_population"] == "expected_absent_dnp"
    )
    candidates: dict[str, int] = Counter()
    candidate_components: dict[str, set] = defaultdict(set)
    candidate_by_source: Counter = Counter()
    projection_failures: Counter = Counter()
    for row in projections:
        if row["status"] == "candidate":
            candidates[row["relation_id"]] += 1
            candidate_components[row["relation_id"]].add(row["component_id"])
            candidate_by_source[row["geometry_source"]] += 1
        else:
            projection_failures[(row["geometry_source"], row["reason_code"])] += 1

    per_relation = []
    for relation_id, meta in sorted(accepted.items()):
        transform = transforms.get(relation_id)
        if relation_id in abstentions:
            outcome, detail = "planning_abstention", abstentions[relation_id]
        elif transform is None:
            outcome, detail = "missing_from_merge", "missing"
        elif transform["status"] == "succeeded":
            outcome, detail = "transform_succeeded", route(transform)
        else:
            outcome, detail = "transform_failed", transform["reason_code"]
        per_relation.append(
            {
                "relation_id": relation_id,
                "protected_role": roles.get(relation_id, "not_assessed"),
                "source_format": meta["source_format"],
                "side": meta["side"],
                "source_group": meta["source_group"],
                "render_policy": (work.get(relation_id) or {}).get("render_policy"),
                "outcome": outcome,
                "detail": detail,
                "side_components": side_components.get(relation_id, 0),
                "dnp_components": dnp.get(relation_id, 0),
                "components_with_candidate": len(candidate_components.get(relation_id, ())),
                "projected_candidates": candidates.get(relation_id, 0),
            }
        )

    def summarize(rows: list[dict]) -> dict:
        n = len(rows)
        succeeded = [row for row in rows if row["outcome"] == "transform_succeeded"]
        return {
            "accepted": n,
            "planning_abstentions": dict(Counter(r["detail"] for r in rows if r["outcome"] == "planning_abstention")),
            "work_items": sum(r["outcome"] in {"transform_succeeded", "transform_failed", "missing_from_merge"} for r in rows),
            "transform_succeeded": len(succeeded),
            "transform_succeeded_by_route": dict(Counter(r["detail"] for r in succeeded)),
            "transform_failed_by_reason": dict(
                Counter(r["detail"] for r in rows if r["outcome"] == "transform_failed").most_common()
            ),
            "missing_from_merge": sum(r["outcome"] == "missing_from_merge" for r in rows),
            "relations_with_ge1_projected_component": sum(r["components_with_candidate"] > 0 for r in rows),
            "parsed_side_components_on_transformed_relations": sum(r["side_components"] for r in succeeded),
            "dnp_side_components_on_transformed_relations": sum(r["dnp_components"] for r in succeeded),
            "components_with_ge1_candidate": sum(r["components_with_candidate"] for r in rows),
            "projected_candidate_primitives": sum(r["projected_candidates"] for r in rows),
        }

    breakdowns = {}
    for key in ("protected_role", "source_format", "side", "source_group", "render_policy"):
        groups: dict[str, list] = defaultdict(list)
        for row in per_relation:
            groups[str(row[key])].append(row)
        breakdowns[key] = {name: summarize(rows) for name, rows in sorted(groups.items())}
    unsealed = [row for row in per_relation if row["protected_role"] != "sealed"]
    exif = None
    if args.inputs:
        inputs = {
            row["relation_id"]: row
            for row in pq.read_table(Path(args.inputs) / "explicit_inputs.parquet").to_pylist()
        }
        exif = {
            "orientation_counts": dict(
                Counter(str(row.get("photo_exif_orientation")) for row in inputs.values())
            ),
            "frame_transposed": sum(bool(row.get("photo_frame_transposed")) for row in inputs.values()),
            "frame_differs_from_raw_decode": sum(
                (row.get("photo_exif_orientation") or 1) not in (0, 1) for row in inputs.values()
            ),
        }
        if args.exif_census:
            census = {
                row["relation_id"]: row
                for row in pq.read_table(args.exif_census).to_pylist()
            }
            disagreements = []
            for relation_id, row in inputs.items():
                other = census.get(relation_id)
                if other is None:
                    disagreements.append((relation_id, "missing_from_census"))
                    continue
                mine = (row.get("photo_exif_orientation") or 1) not in (0, 1)
                if bool(other["frames_differ"]) != mine:
                    disagreements.append((relation_id, "frames_differ"))
                theirs = other["exif_orientation"] if other["exif_orientation"] is not None else 1
                if theirs != row.get("photo_exif_orientation"):
                    disagreements.append((relation_id, f"orientation {row.get('photo_exif_orientation')} vs {theirs}"))
            exif["census_relations_compared"] = len(inputs)
            exif["census_frames_differ"] = sum(bool(r["frames_differ"]) for r in census.values())
            exif["census_disagreements"] = disagreements
    return {
        "exif": exif,
        "schema_version": VERSION,
        "inputs": {
            "merge_success_sha256": sha(merge / "success.json"),
            "plan_success_sha256": sha(plan / "success.json"),
            "protection_sha256": sha(Path(args.protection)),
            "accepted_sha256": sha(Path(args.accepted)),
        },
        "all": summarize(per_relation),
        "unsealed": summarize(unsealed),
        "candidate_primitives_by_geometry_source": dict(candidate_by_source),
        "projection_failures_by_source_reason": {
            f"{source}:{reason}": count for (source, reason), count in projection_failures.most_common()
        },
        "failures_by_stage_reason": {
            f"{stage}:{reason}": count
            for (stage, reason), count in Counter((r["stage"], r["reason_code"]) for r in failures).most_common()
        },
        "breakdowns": breakdowns,
    }, per_relation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merge", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--protection", required=True)
    parser.add_argument("--accepted", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--inputs", help="explicit-inputs directory (v2) for EXIF accounting")
    parser.add_argument("--exif-census", help="match-expand v2_mapping_orientation.parquet")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    summary, per_relation = build(args)
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist(per_relation), output / "relations.parquet")
    (output / "funnel.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"all": summary["all"], "unsealed": summary["unsealed"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
