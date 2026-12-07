"""Freeze ``paper-accepted-mappings/v3`` with a receipt binding every input, and report counts.

Table contract = ``stage7-accepted-mappings/v2`` (success schema ``stage7-accepted-mappings/
v3-success``; rows ``accepted_mapping=true`` with the v2 columns; paths are the canonical
frozen-manifest paths, node-local staged copies are extra ``*_staged_local`` columns;
``stage7_instance_cluster_id`` holds the v3 photo region id; ``q75_homography_json`` is in the
v3 photo frame, cv2 IMREAD_COLOR with EXIF orientation applied).

The v3 set is the L2 policy output (``expand_v3_accept``) — one mapping per (board side,
visual-identity group, photo region), aliases kept — over every executable plan pair (frozen
production attempts + the exhaustive completion). ``paper-accepted-mappings/v2`` is never
modified; the v2 -> v3 delta is reported member by member with the L2 disposition.

GPU provenance per attempt: new attempts carry the RoMa/LoMa shard GPU model, driver and
CUDA (execution receipts) and the feature-shard GPU of their photo and render; frozen
attempts carry the frozen RoMa shard GPU (frozen shard summaries).
"""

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

from ecad_match_bench.expand_v3_exif import PHOTO_FRAME
from ecad_match_bench.expand_v3_inputs import sha256_file

VERSION = "match-expand-v3-freeze/v1"
POLICY_ID = "paper-accepted-mappings/v3"


def _shard(key: str, count: int) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % count


def _receipts(directory: Path) -> dict[str, dict[str, Any]]:
    return {path.stem: json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))} if directory.is_dir() else {}


def build(
    *,
    accept_dir: Path,
    run_dir: Path,
    frozen_inputs: Path,
    census_dir: Path,
    extra_receipts: dict[str, Path],
    output_dir: Path,
    code_revision: str,
) -> dict[str, Any]:
    if output_dir.exists():
        return json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    pipe = frozen_inputs / "unified_match_pipeline_v1"
    mappings = pq.read_table(accept_dir / "accepted_mappings.parquet").to_pylist()
    dispositions = pq.read_table(accept_dir / "registration_dispositions.parquet").to_pylist()
    receipts = {step: _receipts(run_dir / "main/execution_receipts" / step) for step in ("features", "loma", "roma")}
    counts = {step: next(iter(values.values()))["shard_count"] if values else None for step, values in receipts.items()}
    frozen_gpu: dict[str, str] = {}
    for batch in range(1, 6):
        shard_gpu = {
            shard: json.loads((pipe / f"roma_attempts_batch{batch}_v1/shard_{shard:04d}/summary.json").read_text())["gpu"]
            for shard in range(8)
        }
        for row in pq.read_table(pipe / f"loma_attempts_batch{batch}_v1_merged/attempts.parquet", columns=["pair_id"]).to_pylist():
            frozen_gpu[row["pair_id"]] = shard_gpu[_shard(row["pair_id"], 8)]

    def provenance(row: dict[str, Any]) -> dict[str, Any]:
        pair_id = str(row["pair_id"])
        if pair_id in frozen_gpu:
            return {"attempt_origin": "frozen_production", "roma_gpu_model": frozen_gpu[pair_id], "loma_gpu_model": None,
                    "roma_driver_version": None, "roma_cuda_driver_version": None}
        roma = receipts["roma"].get(f"shard_{_shard(pair_id, counts['roma']):04d}", {}) if counts["roma"] else {}
        loma = receipts["loma"].get(f"shard_{_shard(pair_id, counts['loma']):04d}", {}) if counts["loma"] else {}
        photo = receipts["features"].get(f"shard_{_shard('photo:' + str(row['photo_file_location_id']), counts['features']):04d}", {}) if counts["features"] else {}
        render = receipts["features"].get(f"shard_{_shard('render:' + str(row['render_sha256']), counts['features']):04d}", {}) if counts["features"] else {}
        return {
            "attempt_origin": "match_expand_v3_completion",
            "roma_gpu_model": roma.get("gpu_model"),
            "roma_driver_version": roma.get("driver_version"),
            "roma_cuda_driver_version": roma.get("cuda_driver_version"),
            "loma_gpu_model": loma.get("gpu_model"),
            "photo_feature_gpu_model": photo.get("gpu_model"),
            "render_feature_gpu_model": render.get("gpu_model"),
        }

    # v2 table contract (Stage 8 reruns unchanged on it): canonical frozen-manifest paths,
    # object-level identity lists from the subject snapshot, relation ids as in v2.
    objects = {
        str(row["normalized_object_id"]): row
        for row in pq.read_table(pipe / "subject_snapshot_v2/objects.parquet").to_pylist()
    }
    canonical = {
        str(row["pair_id"]): row
        for row in pq.read_table(
            pipe / "pair_manifest_v1/pairs.parquet",
            columns=["pair_id", "photo_path", "render_path", "render_meta_path", "path_bytes_b64"],
        ).to_pylist()
    }
    frozen_rows = []
    for row in mappings:
        pair_id = str(row["pair_id"])
        obj = objects[str(row["normalized_object_id"])]
        paths = canonical[pair_id]
        frozen_rows.append(
            {
                **row,
                "relation_id": "stage7_relation_" + hashlib.sha256(f"stage7-candidate-v1\0{pair_id}".encode()).hexdigest()[:24],
                "relation_status": "accepted_registration",
                "normalization_version_id": str(obj["normalization_version_id"]),
                "normalized_sha256": str(obj["normalized_sha256"]),
                "normalized_path_runtime": str(obj["normalized_path_runtime"]),
                "raw_content_sha256s": obj["raw_content_sha256s"],
                "cad_file_location_ids": obj["file_location_ids"],
                "source_record_ids": obj["source_record_ids"],
                "project_group_ids": obj["project_group_ids"],
                "photo_path_staged_local": row["photo_path"],
                "render_path_staged_local": row["render_path"],
                "render_meta_path_staged_local": row["render_meta_path"],
                "photo_path": str(paths["photo_path"]),
                "render_path": str(paths["render_path"]),
                "render_meta_path": str(paths["render_meta_path"]),
                "path_bytes_b64": paths["path_bytes_b64"],
                "stage7_instance_cluster_id": str(row["photo_region_id"]),
                "source_format_raw": str(row["source_format"]),
                "source_format": str(row["format_group"]),
                "accepted_mapping": True,
                "acceptance_cohort": "l2_policy_v3",
                **provenance(row),
                "accepted_set_policy_id": POLICY_ID,
                "acceptance_policy_id": row.get("accepted_set_policy_id"),
                # v3-full = every L2 mapping; v3-safe = the subset whose representative photo's
                # frozen whole-photo route is PRIMARY (published set selected before release).
                "in_v3_full": True,
                "in_v3_safe": str(row["predicted_route"]) == "PRIMARY",
                "photo_frame": PHOTO_FRAME,
                "protected_role": row.get("protected_role", "none"),
                "training_authority_note": "former protected role recorded; Bombolini must exclude protected_role != none from training",
            }
        )
    frozen_rows.sort(key=lambda row: str(row["mapping_id"]))

    # v2 -> v3 delta, member by member.
    v2 = pq.read_table(pipe / "stage7_accepted_mappings_v2/accepted_mappings.parquet").to_pylist()
    disposition_by_pair = {str(row["pair_id"]): row for row in dispositions}
    alias_rows = pq.read_table(accept_dir / "mapping_aliases.parquet").to_pylist()
    mapping_by_pair = {str(row["pair_id"]): str(row["mapping_id"]) for row in alias_rows}
    delta_rows = []
    for member in v2:
        pair_id = str(member["pair_id"])
        disposition = disposition_by_pair.get(pair_id)
        delta_rows.append(
            {
                "v2_relation_id": member["relation_id"],
                "pair_id": pair_id,
                "acceptance_cohort": member["acceptance_cohort"],
                "source_format": member["source_format"],
                "side": member["side"],
                "in_v3": pair_id in mapping_by_pair,
                "v3_mapping_id": mapping_by_pair.get(pair_id),
                "v3_disposition": disposition["disposition"] if disposition else "not_registered_at_002",
                "v3_disposition_reason": disposition["disposition_reason"] if disposition else "delta_or_gate_fails_at_002",
            }
        )
    # Fate of the frozen Stage 7 PRIMARY candidates that failed the v2 base policy.
    candidates = pq.read_table(pipe / "downstream_analysis_v1/stage7_candidates.parquet").to_pylist()
    crosswalk = {str(r["pair_id"]): str(r["stage7_instance_cluster_id"]) for r in pq.read_table(pipe / "stage7_pre_coco_freeze_plan_v1/relation_cluster_crosswalk.parquet").to_pylist()}
    cluster_size = {str(r["stage7_instance_cluster_id"]): int(r["relation_count"]) for r in pq.read_table(pipe / "stage7_pre_coco_freeze_plan_v1/candidate_instance_clusters.parquet", columns=["stage7_instance_cluster_id", "relation_count"]).to_pylist()}
    fate: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in candidates:
        pair_id = str(row["pair_id"])
        if float(row["loma_roma_corner_delta"]) > 0.02:
            bucket = "v2_delta_failures_229"
        elif cluster_size[crosswalk[pair_id]] != 1:
            bucket = "v2_singleton_failures_1446"
        else:
            continue
        disposition = disposition_by_pair.get(pair_id)
        fate[bucket]["in_v3_mapping" if pair_id in mapping_by_pair else (disposition["disposition_reason"] if disposition else "not_registered_at_002")] += 1
    # The 4,739 frozen <=2% FALLBACK registrations.
    census = {str(r["pair_id"]): r for r in pq.read_table(census_dir / "pair_census.parquet", columns=["pair_id", "attempted", "predicted_route", "predicted_label"]).to_pylist()}
    for row in dispositions:
        meta = census[str(row["pair_id"])]
        if meta["attempted"] and meta["predicted_route"] == "FALLBACK":
            key = f"frozen_fallback_{meta['predicted_label']}"
            fate[key]["in_v3_mapping" if str(row["pair_id"]) in mapping_by_pair else str(row["disposition_reason"])] += 1

    def by(rows: list[dict[str, Any]], *keys: str) -> dict[str, int]:
        return dict(sorted(Counter(" | ".join(str(row.get(key)) for key in keys) for row in rows).items()))

    registrations = len(dispositions)
    v2_objects = {str(row["normalized_object_id"]) for row in v2}
    route_of_pair = {str(r["pair_id"]): str(r["predicted_route"]) for r in dispositions}
    alias_routes: defaultdict[str, set[str]] = defaultdict(set)
    for row in alias_rows:
        alias_routes[str(row["mapping_id"])].add(route_of_pair.get(str(row["pair_id"]), ""))

    def set_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
        def per(key_fn: Any) -> dict[str, Any]:
            groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                groups[key_fn(row)].append(row)
            return {
                key: {
                    "mappings": len(members),
                    "boards_normalized_objects": len({m["normalized_object_id"] for m in members}),
                    "photo_visual_identity_groups": len({m["content_media_sha256_768"] or m["photo_file_location_id"] for m in members}),
                    "new_boards_not_in_v2": len({m["normalized_object_id"] for m in members} - v2_objects),
                }
                for key, members in sorted(groups.items())
            }

        return {
            "total": per(lambda row: "all")["all"] if rows else {},
            "by_format_side": per(lambda row: f"{row['format_group']}|{row['side']}"),
            "by_format": per(lambda row: str(row["format_group"])),
            "by_side": per(lambda row: str(row["side"])),
        }

    summary_sets = {
        "v3_full": set_counts(frozen_rows),
        "v3_safe": set_counts([row for row in frozen_rows if row["in_v3_safe"]]),
        "mappings_with_mixed_member_routes": sum(len(routes - {""}) > 1 for routes in alias_routes.values()),
    }
    summary = {
        "sets": summary_sets,
        "schema_version": VERSION,
        "accepted_set_policy_id": POLICY_ID,
        "photo_frame": PHOTO_FRAME,
        "counts": {
            "mappings_deduplicated": len(frozen_rows),
            "mappings_raw_registrations_accepted": sum(1 + int(row["alias_count"]) for row in frozen_rows),
            "normalized_objects": len({row["normalized_object_id"] for row in frozen_rows}),
            "board_sides": len({row["normalized_subject_id"] for row in frozen_rows}),
            "photo_locations": len({row["photo_file_location_id"] for row in frozen_rows}),
            "photo_locations_including_aliases": len({row["photo_file_location_id"] for row in alias_rows}),
            "photo_regions": len({row["photo_region_id"] for row in frozen_rows}),
            "source_groups": len({row["source_group"] for row in frozen_rows}),
            "by_format_side": by(frozen_rows, "format_group", "side"),
            "by_format": by(frozen_rows, "format_group"),
            "by_route": by(frozen_rows, "predicted_route"),
            "by_route_label": by(frozen_rows, "predicted_route", "predicted_label"),
            "by_attempt_origin": by(frozen_rows, "attempt_origin"),
            "by_roma_gpu_model": by(frozen_rows, "roma_gpu_model"),
            "by_protected_role": by(frozen_rows, "protected_role"),
        },
        "pipeline_macros": {
            "plan_rows": 580572,
            "executable_pairs": 562362,
            "attempted_pairs_total": 562362,
            "registrations_at_002": registrations,
            "registration_dispositions": by(dispositions, "disposition"),
            "registration_disposition_reasons": by(dispositions, "disposition_reason"),
            "photo_regions": len({row["photo_region_id"] for row in dispositions if row.get("photo_region_id")}),
        },
        "accept_rates_by_gpu_model": {
            model: {
                "registrations": sum(1 for row in dispositions if provenance(row).get("roma_gpu_model") == model),
                "accepted": sum(1 for row in dispositions if row["disposition"] == "accepted" and provenance(row).get("roma_gpu_model") == model),
            }
            for model in sorted({str(provenance(row).get("roma_gpu_model")) for row in dispositions})
        },
        "v2_delta": {
            "v2_members": len(delta_rows),
            "v2_members_in_v3": sum(row["in_v3"] for row in delta_rows),
            "v2_members_not_in_v3_by_reason": by([row for row in delta_rows if not row["in_v3"]], "v3_disposition_reason"),
            "v3_mappings_not_from_v2_members": len(frozen_rows) - len({row["v3_mapping_id"] for row in delta_rows if row["in_v3"]}),
        },
        "fates": {key: dict(sorted(value.items())) for key, value in sorted(fate.items())},
        "code_revision": code_revision,
    }
    inputs = {
        "accepted_mappings": sha256_file(accept_dir / "accepted_mappings.parquet"),
        "mapping_aliases": sha256_file(accept_dir / "mapping_aliases.parquet"),
        "registration_dispositions": sha256_file(accept_dir / "registration_dispositions.parquet"),
        "accept_summary": sha256_file(accept_dir / "summary.json"),
        "v2_accepted_mappings": sha256_file(pipe / "stage7_accepted_mappings_v2/accepted_mappings.parquet"),
        "v2_success": sha256_file(pipe / "stage7_accepted_mappings_v2/success.json"),
        "frozen_inputs_success": sha256_file(frozen_inputs / "success.json"),
        "census_success": sha256_file(census_dir / "success.json"),
        "run_plan_success": sha256_file(run_dir / "plan/success.json"),
        **{f"launch:{path.name}": sha256_file(path) for path in sorted(run_dir.glob("launch*.json"))},
        **{name: sha256_file(path) for name, path in sorted(extra_receipts.items())},
    }
    summary["inputs"] = inputs
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(frozen_rows), stage / "accepted_mappings.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(alias_rows), stage / "mapping_aliases.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(delta_rows), stage / "v2_delta.parquet", compression="zstd")
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    fingerprint = hashlib.sha256(json.dumps({"inputs": inputs, "version": VERSION, "code_revision": code_revision}, sort_keys=True).encode()).hexdigest()
    names = ["accepted_mappings.parquet", "mapping_aliases.parquet", "v2_delta.parquet", "summary.json"]
    success = {
        # Same contract as stage7-accepted-mappings/v2 (consumed by Stage 8).
        "schema_version": "stage7-accepted-mappings/v3-success",
        "producer": VERSION,
        "accepted_set_policy_id": POLICY_ID,
        "request_fingerprint": fingerprint,
        "accepted_mappings": len(frozen_rows),
        "photo_frame": PHOTO_FRAME,
        "outputs": {name: sha256_file(stage / name) for name in names},
    }
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accept-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--frozen-inputs", type=Path, required=True)
    parser.add_argument("--census-dir", type=Path, required=True)
    parser.add_argument("--receipt", action="append", default=[], help="name=path of an extra receipt to bind")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    extra = {item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in args.receipt}
    print(json.dumps(build(accept_dir=args.accept_dir, run_dir=args.run_dir, frozen_inputs=args.frozen_inputs, census_dir=args.census_dir, extra_receipts=extra, output_dir=args.output_dir, code_revision=args.code_revision), indent=2))


if __name__ == "__main__":
    main()
