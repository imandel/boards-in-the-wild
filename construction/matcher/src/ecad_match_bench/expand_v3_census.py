"""Phase 1 census for match-expand-v3: what the frozen early stop and cap left unexecuted.

Metadata only. Reads the receipt-verified mirror written by ``expand_v3_inputs`` plus the
protected-identity manifests on project storage. No photo, render, or CAD file is opened.

Outputs (atomic, fingerprinted, rerun is a verified no-op):

* ``pair_census.parquet`` — one row per executable matcher pair (the frozen
  ``pair_manifest_v1`` universe) with route, rank/window, format/source group, attempt
  state, final window status of its side, v2 membership of its side, the observed
  consensus outcome when attempted, protected-identity tier, and visual-group duplication.
* ``plan_rows_not_executable.parquet`` — plan edges whose subject has no registration
  render (they cannot be matched by any scope).
* ``observed_rates.parquet`` — per attempted pair consensus rates by route x window x side
  class (the frozen run's own evidence).
* ``summary.json`` / ``report.md`` — counts, breakdowns, route-excluded registrations,
  duplicate exposure, protected removals, and unit-cost scope estimates.

Definitions (frozen production semantics):

* attempted = has a LoMa attempt in batches 1..5 (every LoMa attempt was shortlisted and
  RoMa-verified: all production groups were ``complete_small_group``);
* ``acc3`` = production consensus (LoMa/RoMa corner delta <= 0.03 and RoMa q75 geometry
  gate) — the early-stop and selection criterion;
* ``acc2`` = ``acc3`` and delta <= 0.02 — the final paper-policy registration criterion.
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

from ecad_match_bench.expand_v3_inputs import sha256_file

VERSION = "match-expand-v3-census/v1"
PIPE = "unified_match_pipeline_v1"
EARLY_STOP_THRESHOLD = 0.03
FINAL_THRESHOLD = 0.02
BATCH_SIZE = 8


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _window_bucket(batch: int) -> str:
    if batch <= 5:
        return f"w{batch}"
    if batch <= 10:
        return "w6-10"
    if batch <= 20:
        return "w11-20"
    if batch <= 50:
        return "w21-50"
    if batch <= 100:
        return "w51-100"
    return "w101+"


def _counter(rows: list[dict[str, Any]], *keys: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts[" | ".join(str(row[key]) for key in keys)] += 1
    return dict(sorted(counts.items()))


def _protected_tokens(protected: dict[str, Path]) -> dict[str, dict[str, set[str]]]:
    """Token -> reasons for sealed and held identities (seg-scale-pool census rules)."""
    sealed: defaultdict[str, set[str]] = defaultdict(set)
    held: defaultdict[str, set[str]] = defaultdict(set)
    families = json.loads(protected["stage8_families"].read_text(encoding="utf-8"))["rows"]
    for row in families:
        if row["original_proposed_split"] != "development_test":
            continue
        for token in list(row["relation_evidence_tokens"]) + list(row["family_evidence_tokens"]):
            sealed[token].add("sealed:stage8_test")
    export = pq.read_table(
        protected["export_v7"], columns=["split", "normalized_sha256", "photo_sha256"]
    ).to_pylist()
    for row in export:
        if row["split"] == "test":
            sealed["normalized_cad_sha256:" + str(row["normalized_sha256"])].add(
                "sealed:export_v7_test"
            )
            if row["photo_sha256"]:
                sealed["photo:" + str(row["photo_sha256"])].add("sealed:export_v7_test")
    for sample in json.loads(protected["hq250"].read_text(encoding="utf-8"))["samples"]:
        source = sample.get("source") or {}
        cohort = str(sample.get("cohort"))
        target = sealed if cohort in {"gate-c-50", "final-50"} else held
        kind = "sealed" if target is sealed else "held"
        tokens = [
            "object:" + str(value)
            for value in (source.get("normalized_object_id"), sample.get("family_id"))
            if value
        ]
        if source.get("source_ecad_sha256"):
            tokens.append("raw_cad_sha256:" + str(source["source_ecad_sha256"]))
            tokens.append("normalized_cad_sha256:" + str(source["source_ecad_sha256"]))
        if source.get("photo_file_location_id"):
            tokens.append("exact_photo_location:" + str(source["photo_file_location_id"]))
        for key in ("image_sha256",):
            if sample.get(key):
                tokens.append("photo:" + str(sample[key]))
        if source.get("source_image_sha256"):
            tokens.append("photo:" + str(source["source_image_sha256"]))
        for token in tokens:
            target[token].add(f"{kind}:hq250_{cohort}")
    for row in pq.read_table(
        protected["paper600"], columns=["normalized_object_id", "photo_file_location_id"]
    ).to_pylist():
        held["exact_photo_location:" + str(row["photo_file_location_id"])].add(
            "held:paper_600_blinded"
        )
    return {"sealed": sealed, "held": held}


def build(
    *,
    inputs_dir: Path,
    protected: dict[str, Path],
    output_dir: Path,
    code_revision: str,
) -> dict[str, Any]:
    pipe = inputs_dir / PIPE
    paths = {
        "inputs_success": inputs_dir / "success.json",
        "pairs": pipe / "pair_manifest_v1/pairs.parquet",
        "pair_subjects": pipe / "pair_manifest_v1/subjects.parquet",
        "plan": pipe / "photo_candidate_plan_v3/photo_candidate_plan.parquet",
        "rankings": pipe / "joint_selection_batch5_v1/rankings.parquet",
        "selections": pipe / "joint_selection_batch5_v1/selections.parquet",
        "window": pipe / "window_state_batch5_v1/subject_window_status.parquet",
        "stage7_candidates": pipe / "downstream_analysis_v1/stage7_candidates.parquet",
        "cluster_crosswalk": pipe / "stage7_pre_coco_freeze_plan_v1/relation_cluster_crosswalk.parquet",
        "clusters": pipe / "stage7_pre_coco_freeze_plan_v1/candidate_instance_clusters.parquet",
        "v2_accepted": pipe / "stage7_accepted_mappings_v2/accepted_mappings.parquet",
        "multiboard": pipe / "stage7_multiboard_candidate_evaluation_v1/evaluation_candidates.parquet",
        "design_metrics": inputs_dir
        / "paper_figures_v1/corpus_characterization_accepted_relations_v2/design_metrics.parquet",
        **{f"protected_{key}": value for key, value in protected.items()},
    }
    for batch in range(1, 6):
        paths[f"loma_attempts_b{batch}"] = pipe / f"loma_attempts_batch{batch}_v1_merged/attempts.parquet"
        paths[f"roma_input_hashes_b{batch}"] = (
            pipe / f"roma_attempts_batch{batch}_v1_merged/input_hashes.parquet"
        )
    inputs = {name: sha256_file(path) for name, path in sorted(paths.items())}
    config = {
        "implementation": VERSION,
        "early_stop_threshold": EARLY_STOP_THRESHOLD,
        "final_threshold": FINAL_THRESHOLD,
        "batch_size": BATCH_SIZE,
        "code_revision": code_revision,
    }
    fingerprint = hashlib.sha256(
        json.dumps({"inputs": inputs, "config": config}, sort_keys=True).encode()
    ).hexdigest()
    if output_dir.exists():
        success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
        if success.get("request_fingerprint") != fingerprint:
            raise ValueError("existing census has another request fingerprint")
        for name, digest in success["outputs"].items():
            if sha256_file(output_dir / name) != digest:
                raise ValueError(f"census checksum mismatch: {name}")
        return success

    pair_columns = [
        "pair_id",
        "normalized_subject_id",
        "normalized_object_id",
        "normalized_sha256",
        "side",
        "source_format",
        "predicted_route",
        "predicted_label",
        "candidate_rank",
        "matcher_batch_index",
        "photo_file_location_id",
        "content_media_sha256_768",
        "logical_root_id",
        "catalog_size_bytes",
        "render_sha256",
        "design_promiscuous_3plus",
        "candidate_edge_source",
    ]
    pairs = pq.read_table(paths["pairs"], columns=pair_columns).to_pylist()
    subjects = {
        str(row["normalized_subject_id"]): row
        for row in pq.read_table(paths["pair_subjects"]).to_pylist()
    }
    metrics = {
        str(row["normalized_object_id"]): row
        for row in pq.read_table(
            paths["design_metrics"],
            columns=["normalized_object_id", "source_format", "source_group"],
        ).to_pylist()
    }
    attempted_wave: dict[str, int] = {}
    for batch in range(1, 6):
        for row in pq.read_table(paths[f"loma_attempts_b{batch}"], columns=["pair_id"]).to_pylist():
            if row["pair_id"] in attempted_wave:
                raise ValueError("pair attempted in two production waves")
            attempted_wave[str(row["pair_id"])] = batch
    raw_photo_sha: dict[str, str] = {}
    for batch in range(1, 6):
        for row in pq.read_table(paths[f"roma_input_hashes_b{batch}"]).to_pylist():
            raw_photo_sha[str(row["file_location_id"])] = str(row["content_sha256"])
    rankings = {
        str(row["pair_id"]): row
        for row in pq.read_table(
            paths["rankings"],
            columns=[
                "pair_id",
                "consensus_accepted",
                "geometry_gate",
                "loma_roma_corner_delta",
                "cross_side_suppressed",
            ],
        ).to_pylist()
    }
    if set(rankings) != set(attempted_wave):
        raise ValueError("final rankings do not close over production LoMa attempts")
    selections = {
        str(row["board_side_group_id"]): row
        for row in pq.read_table(
            paths["selections"],
            columns=[
                "board_side_group_id",
                "pair_id",
                "predicted_route",
                "predicted_label",
                "selection_status",
                "loma_roma_corner_delta",
            ],
        ).to_pylist()
    }
    window = {
        str(row["normalized_subject_id"]): row
        for row in pq.read_table(paths["window"]).to_pylist()
    }
    v2 = pq.read_table(paths["v2_accepted"]).to_pylist()
    v2_by_subject = {str(row["normalized_subject_id"]): row for row in v2}
    if len(v2_by_subject) != len(v2):
        raise ValueError("v2 has more than one mapping on a board side")
    pair_visual = {str(row["pair_id"]): str(row["content_media_sha256_768"] or "") for row in pairs}
    v2_side_visual = {
        (str(row["normalized_subject_id"]), pair_visual[str(row["pair_id"])]) for row in v2
    }
    v2_photo_objects: defaultdict[str, set[str]] = defaultdict(set)
    v2_photo_subjects: defaultdict[str, set[str]] = defaultdict(set)
    for row in v2:
        v2_photo_objects[str(row["photo_file_location_id"])].add(str(row["normalized_object_id"]))
        v2_photo_subjects[str(row["photo_file_location_id"])].add(str(row["normalized_subject_id"]))

    tokens = _protected_tokens(protected)
    sealed, held = tokens["sealed"], tokens["held"]

    acc2_side_visual: set[tuple[str, str]] = set()
    for pair in pairs:
        ranking = rankings.get(str(pair["pair_id"]))
        if ranking is None:
            continue
        delta = ranking["loma_roma_corner_delta"]
        if bool(ranking["consensus_accepted"]) and bool(ranking["geometry_gate"]) and delta is not None and float(delta) <= FINAL_THRESHOLD:
            acc2_side_visual.add((str(pair["normalized_subject_id"]), str(pair["content_media_sha256_768"] or "")))

    side_visual_count: Counter[tuple[str, str]] = Counter(
        (str(row["normalized_subject_id"]), str(row["content_media_sha256_768"] or "")) for row in pairs
    )

    rows: list[dict[str, Any]] = []
    for pair in sorted(pairs, key=lambda row: str(row["pair_id"])):
        pair_id = str(pair["pair_id"])
        subject_id = str(pair["normalized_subject_id"])
        object_id = str(pair["normalized_object_id"])
        subject = subjects[subject_id]
        state = window[subject_id]
        metric = metrics[object_id]
        ranking = rankings.get(pair_id)
        attempted = ranking is not None
        delta = None if ranking is None else ranking["loma_roma_corner_delta"]
        acc3 = bool(
            attempted
            and ranking["consensus_accepted"]
            and ranking["geometry_gate"]
        )
        acc2 = bool(acc3 and delta is not None and float(delta) <= FINAL_THRESHOLD)
        window_status = str(state["window_status"])
        v2_side = subject_id in v2_by_subject
        if window_status == "exhausted_at_batch_cap":
            side_class = "capped"
        elif window_status == "primary_accepted":
            side_class = "primary_stopped_v2" if v2_side else "primary_stopped_non_v2"
        else:
            side_class = window_status
        route = str(pair["predicted_route"])
        location = str(pair["photo_file_location_id"])
        visual = str(pair["content_media_sha256_768"] or "")
        photo_tokens = [
            "exact_photo_location:" + location,
            "frozen_visual_hash:" + visual,
        ]
        if location in raw_photo_sha:
            photo_tokens.append("photo:" + raw_photo_sha[location])
        design_tokens = [
            "object:" + object_id,
            "normalized_cad_sha256:" + str(pair["normalized_sha256"]),
        ] + ["raw_cad_sha256:" + str(value) for value in (subject["raw_content_sha256s"] or [])]
        group_tokens = ["project_group:" + str(value) for value in (subject["project_group_ids"] or [])]
        reasons_sealed = sorted(
            set().union(*(sealed.get(token, set()) for token in photo_tokens + design_tokens + group_tokens))
        )
        if any(token in sealed for token in photo_tokens):
            protected_tier = "sealed_photo"
        elif any(token in sealed for token in design_tokens):
            protected_tier = "sealed_design"
        elif any(token in sealed for token in group_tokens):
            protected_tier = "sealed_project_group"
        elif any(token in held for token in photo_tokens):
            protected_tier = "held_photo"
        elif any(token in held for token in design_tokens):
            protected_tier = "held_design"
        else:
            protected_tier = "none"
        reasons_held = sorted(
            set().union(*(held.get(token, set()) for token in photo_tokens + design_tokens))
        )
        other_v2_objects = v2_photo_objects.get(location, set()) - {object_id}
        opposite_v2 = any(
            other != subject_id and other.startswith(object_id + ":")
            for other in v2_photo_subjects.get(location, set())
        )
        rows.append(
            {
                "pair_id": pair_id,
                "normalized_subject_id": subject_id,
                "normalized_object_id": object_id,
                "side": str(pair["side"]),
                "source_format_raw": str(pair["source_format"]),
                "format_group": str(metric["source_format"]),
                "source_group": str(metric["source_group"]),
                "logical_root_id": str(pair["logical_root_id"]),
                "predicted_route": route,
                "predicted_label": str(pair["predicted_label"]),
                "candidate_rank": int(pair["candidate_rank"]),
                "matcher_batch_index": int(pair["matcher_batch_index"]),
                "window_bucket": _window_bucket(int(pair["matcher_batch_index"])),
                "design_promiscuous_3plus": bool(pair["design_promiscuous_3plus"]),
                "candidate_edge_source": str(pair["candidate_edge_source"]),
                "photo_file_location_id": location,
                "content_media_sha256_768": visual,
                "catalog_size_bytes": int(pair["catalog_size_bytes"]),
                "attempted": attempted,
                "attempted_wave": attempted_wave.get(pair_id),
                "executable_frozen_route": route != "DEFERRED",
                "window_status": window_status,
                "side_class": side_class,
                "v2_side": v2_side,
                "acc3": acc3,
                "acc2": acc2,
                "loma_roma_corner_delta": None if delta is None else float(delta),
                "cross_side_suppressed": bool(attempted and ranking["cross_side_suppressed"]),
                "protected_tier": protected_tier,
                "protected_reasons": reasons_sealed + reasons_held,
                "side_visual_has_v2_mapping": (subject_id, visual) in v2_side_visual,
                "side_visual_has_acc2_registration": (subject_id, visual) in acc2_side_visual,
                "side_visual_candidate_count": side_visual_count[(subject_id, visual)],
                "photo_hosts_other_board_v2_mapping": bool(other_v2_objects),
                "photo_hosts_opposite_side_v2_mapping": opposite_v2,
            }
        )

    # Plan edges without a registration render are outside every scope.
    plan = pq.read_table(
        paths["plan"],
        columns=["normalized_subject_id", "predicted_route", "predicted_label", "file_location_id"],
    ).to_pylist()
    executable_subjects = {str(row["normalized_subject_id"]) for row in pairs}
    not_executable = [
        {
            "normalized_subject_id": str(row["normalized_subject_id"]),
            "predicted_route": str(row["predicted_route"]),
            "predicted_label": str(row["predicted_label"]),
            "photo_file_location_id": str(row["file_location_id"]),
            "render_status": str(subjects.get(str(row["normalized_subject_id"]), {}).get("render_status", "")),
        }
        for row in plan
        if str(row["normalized_subject_id"]) not in executable_subjects
    ]
    if len(plan) - len(not_executable) != len(pairs):
        raise ValueError("plan/pair universe does not reconcile")

    # Observed consensus rates on the frozen run's own attempts.
    rate_groups: defaultdict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["attempted"]:
            rate_groups[(row["predicted_route"], row["window_bucket"], row["side_class"])].append(row)
            rate_groups[(row["predicted_route"], row["window_bucket"], "all")].append(row)
    rate_rows = []
    for (route, bucket, side_class), members in sorted(rate_groups.items()):
        rate_rows.append(
            {
                "predicted_route": route,
                "window_bucket": bucket,
                "side_class": side_class,
                "attempted_pairs": len(members),
                "acc3_pairs": sum(row["acc3"] for row in members),
                "acc2_pairs": sum(row["acc2"] for row in members),
                "acc3_rate": sum(row["acc3"] for row in members) / len(members),
                "acc2_rate": sum(row["acc2"] for row in members) / len(members),
            }
        )

    remaining = [row for row in rows if not row["attempted"]]
    remaining_frozen = [row for row in remaining if row["executable_frozen_route"]]
    excluded_tiers = {"sealed_photo", "sealed_design", "sealed_project_group"}

    # Stage 7 policy funnel of the frozen 6,404 PRIMARY selections.
    candidates = pq.read_table(paths["stage7_candidates"]).to_pylist()
    crosswalk = {
        str(row["pair_id"]): str(row["stage7_instance_cluster_id"])
        for row in pq.read_table(paths["cluster_crosswalk"]).to_pylist()
    }
    clusters = {
        str(row["stage7_instance_cluster_id"]): int(row["relation_count"])
        for row in pq.read_table(
            paths["clusters"], columns=["stage7_instance_cluster_id", "relation_count"]
        ).to_pylist()
    }
    funnel: Counter[str] = Counter()
    funnel_by_window: defaultdict[int, Counter[str]] = defaultdict(Counter)
    for row in candidates:
        delta_ok = float(row["loma_roma_corner_delta"]) <= FINAL_THRESHOLD
        singleton = clusters[crosswalk[str(row["pair_id"])]] == 1
        label = str(row["predicted_label"])
        if delta_ok and singleton and label == "single_populated_matchable":
            outcome = "base_policy_member"
        elif delta_ok and singleton and label in {
            "multiple_populated_matchable",
            "mixed_populated_and_nonprimary",
        }:
            outcome = "multiboard_review_cohort"
        elif not delta_ok:
            outcome = "fails_delta_002"
        elif not singleton:
            outcome = "fails_singleton_cluster"
        else:
            outcome = "fails_label"
        funnel[outcome] += 1
        funnel_by_window[int(row["matcher_batch_index"])][outcome] += 1

    # Route-excluded geometric registrations (addendum item 2).
    attempted_rows = [row for row in rows if row["attempted"]]
    route_excluded_pairs = _counter(
        [row for row in attempted_rows if row["acc2"] and row["predicted_route"] != "PRIMARY"],
        "predicted_route",
        "predicted_label",
    )
    selection_rows = list(selections.values())
    accepted_selections = [row for row in selection_rows if row["selection_status"] == "accepted"]
    selected_route_label_acc2 = _counter(
        [
            row
            for row in accepted_selections
            if row["loma_roma_corner_delta"] is not None
            and float(row["loma_roma_corner_delta"]) <= FINAL_THRESHOLD
        ],
        "predicted_route",
        "predicted_label",
    )
    fallback_selected = {
        str(row["board_side_group_id"])
        for row in accepted_selections
        if str(row["predicted_route"]) == "FALLBACK"
    }
    primary_lost = [
        row
        for row in attempted_rows
        if row["predicted_route"] == "PRIMARY"
        and row["acc2"]
        and not row["cross_side_suppressed"]
        and row["normalized_subject_id"] in fallback_selected
    ]
    selected_pairs = {str(row["pair_id"]) for row in accepted_selections}
    nonselected_primary_acc2 = [
        row
        for row in attempted_rows
        if row["predicted_route"] == "PRIMARY" and row["acc2"] and row["pair_id"] not in selected_pairs
    ]

    # Unit costs from the frozen run's own shard summaries.
    unit: dict[str, dict[str, float]] = {}
    for kind, key in (("loma_features", "planned"), ("loma_attempts", "planned"), ("roma_attempts", "planned_pairs")):
        units = seconds = 0.0
        shards = 0
        for batch in range(1, 6):
            for shard in range(8):
                summary_path = pipe / f"{kind}_batch{batch}_v1/shard_{shard:04d}/summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                units += float(summary[key])
                seconds += float(summary.get("runtime_seconds") or 0)
                shards += 1
        unit[kind] = {"units": units, "seconds": seconds, "per_unit": seconds / units, "shards": shards}
    batch1_features = sum(
        json.loads((pipe / f"loma_features_batch1_v1/shard_{shard:04d}/summary.json").read_text())["runtime_seconds"]
        for shard in range(8)
    ) / sum(
        json.loads((pipe / f"loma_features_batch1_v1/shard_{shard:04d}/summary.json").read_text())["planned"]
        for shard in range(8)
    )
    feature_seconds = max(unit["loma_features"]["per_unit"], batch1_features)

    def scope_cost(scope_rows: list[dict[str, Any]]) -> dict[str, Any]:
        photos = {row["photo_file_location_id"] for row in scope_rows}
        renders = {row["normalized_subject_id"] for row in scope_rows}
        pairs_n = len(scope_rows)
        feature_h = (len(photos) + len(renders)) * feature_seconds / 3600
        loma_h = pairs_n * unit["loma_attempts"]["per_unit"] / 3600
        roma_h = pairs_n * unit["roma_attempts"]["per_unit"] / 3600
        model_h = feature_h + loma_h + roma_h
        return {
            "pairs": pairs_n,
            "sides": len(renders),
            "photos": len(photos),
            "photo_bytes": sum(
                {row["photo_file_location_id"]: row["catalog_size_bytes"] for row in scope_rows}.values()
            ),
            "gpu_hours_features": round(feature_h, 2),
            "gpu_hours_loma": round(loma_h, 2),
            "gpu_hours_roma": round(roma_h, 2),
            "gpu_hours_model_total": round(model_h, 2),
            "gpu_hours_with_20pct_overhead": round(model_h * 1.2, 2),
            "wall_hours_8_gpus_no_queue": round(model_h * 1.2 / 8, 2),
        }

    def not_protected(scope_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [row for row in scope_rows if row["protected_tier"] not in excluded_tiers]

    capped_or_primary = lambda row: row["side_class"] == "capped" or row["predicted_route"] == "PRIMARY"  # noqa: E731
    scopes = {
        "S0_primary_everywhere_plus_capped_fallback": [
            row for row in remaining_frozen if capped_or_primary(row)
        ],
        "S1_frozen_routes_complete_queue": remaining_frozen,
        "S2_all_routes_exhaustive": remaining,
        "S2_deferred_only": [row for row in remaining if not row["executable_frozen_route"]],
    }
    scope_summary = {
        name: {
            "before_protected_exclusion": scope_cost(scope_rows),
            "after_protected_exclusion": scope_cost(not_protected(scope_rows)),
            "protected_removed_pairs": _counter(
                [row for row in scope_rows if row["protected_tier"] in excluded_tiers],
                "protected_tier",
            ),
        }
        for name, scope_rows in scopes.items()
    }

    remaining_frozen_sides = {row["normalized_subject_id"] for row in remaining_frozen}
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "universe": {
            "plan_rows": len(plan),
            "plan_routes": _counter(plan, "predicted_route"),
            "plan_rows_not_executable_no_render": len(not_executable),
            "not_executable_routes": _counter(not_executable, "predicted_route"),
            "executable_pairs": len(rows),
            "executable_routes": _counter(rows, "predicted_route"),
            "attempted_pairs": len(attempted_rows),
            "attempted_routes": _counter(attempted_rows, "predicted_route"),
            "unattempted_pairs_all_routes": len(remaining),
            "unattempted_frozen_route_pairs": len(remaining_frozen),
            "unattempted_frozen_route_sides": len(remaining_frozen_sides),
            "queue_exhausted_sides_with_unattempted_frozen_route_pairs": len(
                {
                    row["normalized_subject_id"]
                    for row in remaining_frozen
                    if row["window_status"] == "queue_exhausted"
                }
            ),
        },
        "final_window_status_sides": _counter(list(window.values()), "window_status"),
        "unattempted_frozen_route": {
            "by_side_class_route": _counter(remaining_frozen, "side_class", "predicted_route"),
            "sides_by_side_class": {
                key: len({row["normalized_subject_id"] for row in remaining_frozen if row["side_class"] == key})
                for key in sorted({row["side_class"] for row in remaining_frozen})
            },
            "by_route_window": _counter(remaining_frozen, "predicted_route", "window_bucket"),
            "by_route_label": _counter(remaining_frozen, "predicted_route", "predicted_label"),
            "by_format_side": _counter(remaining_frozen, "format_group", "side"),
            "by_raw_format_side": _counter(remaining_frozen, "source_format_raw", "side"),
            "by_source_group": _counter(remaining_frozen, "source_group"),
            "by_protected_tier": _counter(remaining_frozen, "protected_tier"),
            "photos": len({row["photo_file_location_id"] for row in remaining_frozen}),
            "photos_never_attempted": len(
                {row["photo_file_location_id"] for row in remaining_frozen}
                - {row["photo_file_location_id"] for row in attempted_rows}
            ),
            "promiscuous_pairs": sum(row["design_promiscuous_3plus"] for row in remaining_frozen),
        },
        "unattempted_deferred": {
            "pairs": len(remaining) - len(remaining_frozen),
            "by_label": _counter(
                [row for row in remaining if not row["executable_frozen_route"]], "predicted_label"
            ),
            "by_side_class": _counter(
                [row for row in remaining if not row["executable_frozen_route"]], "side_class"
            ),
            "by_format_side": _counter(
                [row for row in remaining if not row["executable_frozen_route"]], "format_group", "side"
            ),
            "photos": len(
                {row["photo_file_location_id"] for row in remaining if not row["executable_frozen_route"]}
            ),
        },
        "stage7_policy_funnel_of_frozen_primary_selections": dict(sorted(funnel.items())),
        "stage7_policy_funnel_by_window": {
            str(key): dict(sorted(value.items())) for key, value in sorted(funnel_by_window.items())
        },
        "route_excluded_registrations": {
            "attempted_pairs_acc2_non_primary_by_route_label": route_excluded_pairs,
            "deferred_pairs_attempted": sum(
                1 for row in attempted_rows if row["predicted_route"] == "DEFERRED"
            ),
            "accepted_selections_acc2_by_route_label": selected_route_label_acc2,
            "fallback_selected_sides_with_unsuppressed_primary_acc2": len(
                {row["normalized_subject_id"] for row in primary_lost}
            ),
            "fallback_selected_sides_with_unsuppressed_single_populated_acc2": len(
                {
                    row["normalized_subject_id"]
                    for row in primary_lost
                    if row["predicted_label"] == "single_populated_matchable"
                }
            ),
            "primary_acc2_pairs_not_selected_for_their_side": len(nonselected_primary_acc2),
            "primary_acc2_pairs_not_selected_by_label": _counter(nonselected_primary_acc2, "predicted_label"),
            "primary_acc2_pairs_not_selected_sides": len(
                {row["normalized_subject_id"] for row in nonselected_primary_acc2}
            ),
        },
        "duplicate_exposure": {
            "visual_group_definition": "content_media_sha256_768 (decision 0023 visual-identity hint; exact request-JPEG identity, so a lower bound on perceptual near-duplicates)",
            "unattempted_frozen_route_pairs_side_visual_has_v2_mapping": sum(
                row["side_visual_has_v2_mapping"] for row in remaining_frozen
            ),
            "unattempted_frozen_route_pairs_side_visual_has_acc2_registration": sum(
                row["side_visual_has_acc2_registration"] for row in remaining_frozen
            ),
            "unattempted_deferred_pairs_side_visual_has_acc2_registration": sum(
                row["side_visual_has_acc2_registration"]
                for row in remaining
                if not row["executable_frozen_route"]
            ),
            "unattempted_pairs_in_repeated_side_visual_groups": sum(
                row["side_visual_candidate_count"] > 1 for row in remaining
            ),
            "unattempted_distinct_side_visual_groups": len(
                {(row["normalized_subject_id"], row["content_media_sha256_768"]) for row in remaining}
            ),
            "unattempted_frozen_route_distinct_side_visual_groups": len(
                {(row["normalized_subject_id"], row["content_media_sha256_768"]) for row in remaining_frozen}
            ),
        },
        "v2_conflict_exposure": {
            "unattempted_pairs_on_photo_with_opposite_side_v2_mapping": sum(
                row["photo_hosts_opposite_side_v2_mapping"] for row in remaining
            ),
            "unattempted_pairs_on_photo_with_other_board_v2_mapping": sum(
                row["photo_hosts_other_board_v2_mapping"] for row in remaining
            ),
            "v2_sides_with_unattempted_frozen_route_pairs": len(
                {row["normalized_subject_id"] for row in remaining_frozen if row["v2_side"]}
            ),
        },
        "unit_costs_from_frozen_shard_summaries": {
            **unit,
            "feature_seconds_per_asset_used": feature_seconds,
            "feature_seconds_per_asset_batch1_cold_cache": batch1_features,
        },
        "scope_costs": scope_summary,
        "config": config,
    }

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), stage / "pair_census.parquet", compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(not_executable), stage / "plan_rows_not_executable.parquet", compression="zstd"
    )
    pq.write_table(pa.Table.from_pylist(rate_rows), stage / "observed_rates.parquet", compression="zstd")
    _write_json(stage / "summary.json", summary)
    _write_json(
        stage / "request.json",
        {"schema_version": f"{VERSION}-request", "inputs": inputs, "input_paths": {k: str(v) for k, v in paths.items()}, "config": config, "request_fingerprint": fingerprint},
    )
    names = [
        "pair_census.parquet",
        "plan_rows_not_executable.parquet",
        "observed_rates.parquet",
        "summary.json",
        "request.json",
    ]
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "outputs": {name: sha256_file(stage / name) for name in names},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--stage8-families", type=Path, required=True)
    parser.add_argument("--export-v7", type=Path, required=True)
    parser.add_argument("--hq250", type=Path, required=True)
    parser.add_argument("--paper600", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                inputs_dir=args.inputs_dir,
                protected={
                    "stage8_families": args.stage8_families,
                    "export_v7": args.export_v7,
                    "hq250": args.hq250,
                    "paper600": args.paper600,
                },
                output_dir=args.output_dir,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
