"""Camera-ready v3 counts: accepted set, exhaustive-matching funnel, v2 -> v3 delta, EXIF.

Reads the frozen match-expand v3 receipts (``paper-accepted-mappings/v3``) and writes one
``paper-cr-v3-counts-*`` namespace with ``success.json``:

- ``v3_counts.json`` with every count and the closure checks;
- ``numbers_v3.tex`` with the paper macros (v3-safe as the primary set, v3-full as ``...Full``);
- ``accepted_mappings_v3_safe.parquet``: the accepted table filtered to ``in_v3_safe``, the
  input for the sources table, representativeness and coverage figure.

    python -m ecad_paper_figures.v3_counts --config configs/camera_ready_v3.json \
        --output /data/ecad-corpus-runs/paper-cr-v3-counts-v1
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .cr_common import code_revision, promote, tex_number, verify_inputs, write_json, write_macros

VERSION = "paper-cr-v3-counts/v1"
FORMATS = ["Altium", "Eagle", "KiCad", "Allegro"]


def _json(inputs: dict[str, dict[str, str]], name: str) -> dict[str, Any]:
    return json.loads(Path(inputs[name]["path"]).read_text())


def _eq(label: str, left: int, right: int) -> None:
    if left != right:
        raise ValueError(f"closure failed: {label}: {left} != {right}")


def _set_counts(rows: list[dict[str, Any]], aliases: dict[str, list[str]], sha: dict[str, str], exif: dict[str, dict[str, Any]]) -> dict[str, Any]:
    locations = {r["photo_file_location_id"] for r in rows}
    alias_locations = set(locations)
    for r in rows:
        alias_locations.update(aliases.get(r["mapping_id"], []))
    missing = [x for x in alias_locations if x not in sha]
    if missing:
        raise ValueError(f"{len(missing)} photo locations have no SHA-256 in the photo table")
    differ = {x for x in locations if exif.get(x, {}).get("frames_differ")}
    return {
        "mappings": len(rows),
        "normalized_objects": len({r["normalized_object_id"] for r in rows}),
        "board_sides": len({(r["normalized_object_id"], r["side"]) for r in rows}),
        "visual_groups": len({r["content_media_sha256_768"] for r in rows}),  # 768-px visual-identity hints
        "photo_locations": len(locations),
        "photo_locations_with_aliases": len(alias_locations),
        "distinct_photos_sha256": len({sha[x] for x in locations}),
        "distinct_photos_sha256_with_aliases": len({sha[x] for x in alias_locations}),
        "by_format": dict(Counter(r["source_format"] for r in rows)),
        "by_side": dict(Counter(r["side"] for r in rows)),
        "by_format_side": {f"{k[0]}|{k[1]}": v for k, v in sorted(Counter((r["source_format"], r["side"]) for r in rows).items())},
        "by_route": dict(Counter(r["predicted_route"] for r in rows)),
        "by_route_label": dict(Counter(f"{r['predicted_route']}|{r['predicted_label']}" for r in rows)),
        "exif_frames_differ_photo_locations": len(differ),
        "exif_frames_differ_mappings": sum(1 for r in rows if r["photo_file_location_id"] in differ),
        "source_groups": len({r["source_group"] for r in rows}),
    }


def compute(inputs: dict[str, dict[str, str]]) -> tuple[dict[str, Any], pa.Table]:
    summary = _json(inputs, "v3_summary")
    regions = _json(inputs, "l2_regions_summary")
    accept = _json(inputs, "l2_accept_summary")
    checks = {k: _json(inputs, k) for k in ("check_F_v1_summary", "check_B_v2_summary", "check_Bnp_v1_summary")}
    exif_summary = _json(inputs, "exif_census_summary")
    prisma_v2 = _json(inputs, "prisma_v2_counts")

    table = pq.read_table(inputs["v3_accepted"]["path"])
    rows = table.to_pylist()
    safe_rows = [r for r in rows if r["in_v3_safe"]]
    full_rows = [r for r in rows if r["in_v3_full"]]
    alias_rows = pq.read_table(inputs["v3_aliases"]["path"]).to_pylist()
    aliases: dict[str, list[str]] = {}
    for a in alias_rows:
        aliases.setdefault(a["mapping_id"], []).append(a["photo_file_location_id"])
    photo = pq.read_table(inputs["photo_table"]["path"], columns=["photo_id", "sha256"]).to_pydict()
    sha = dict(zip(photo["photo_id"], photo["sha256"]))
    orient = pq.read_table(inputs["exif_photo_orientation"]["path"], columns=["photo_file_location_id", "exif_orientation", "frames_differ"]).to_pylist()
    exif = {r["photo_file_location_id"]: r for r in orient}
    delta = pq.read_table(inputs["v3_v2_delta"]["path"]).to_pylist()
    safe_ids = {r["mapping_id"] for r in safe_rows}

    c: dict[str, Any] = {}
    c["safe"] = _set_counts(safe_rows, aliases, sha, exif)
    c["full"] = _set_counts(full_rows, aliases, sha, exif)
    counts = summary["counts"]
    _eq("full mappings", c["full"]["mappings"], counts["mappings_deduplicated"])
    _eq("full objects", c["full"]["normalized_objects"], counts["normalized_objects"])
    _eq("full sides", c["full"]["board_sides"], counts["board_sides"])
    _eq("full photo locations", c["full"]["photo_locations"], counts["photo_locations"])
    _eq("full photo locations with aliases", c["full"]["photo_locations_with_aliases"], counts["photo_locations_including_aliases"])
    sets = summary["sets"]
    for name in ("safe", "full"):
        total = sets[f"v3_{name}"]["total"]
        _eq(f"{name} mappings (summary)", c[name]["mappings"], total["mappings"])
        _eq(f"{name} objects (summary)", c[name]["normalized_objects"], total["boards_normalized_objects"])
        _eq(f"{name} visual groups (summary)", c[name]["visual_groups"], total["photo_visual_identity_groups"])
        c[name]["new_boards_not_in_v2"] = total["new_boards_not_in_v2"]
    _eq("safe = PRIMARY", c["safe"]["mappings"], counts["by_route"]["PRIMARY"])

    # Exhaustive-matching funnel, in registrations until the region check, then mappings.
    pm = summary["pipeline_macros"]
    reasons = pm["registration_disposition_reasons"]
    f: dict[str, int] = {}
    f["plan_rows"] = pm["plan_rows"]
    f["executable_pairs"] = pm["executable_pairs"]
    f["attempted_pairs"] = pm["attempted_pairs_total"]
    _eq("every executable pair attempted", f["attempted_pairs"], f["executable_pairs"])
    _eq("plan rows vs v2 PRISMA", f["plan_rows"], prisma_v2["candidate_edges"])
    _eq("executable vs v2 PRISMA", f["executable_pairs"], prisma_v2["executable_pairs"])
    f["attempted_frozen"] = prisma_v2["attempted_pairs"]
    f["attempted_completion"] = f["attempted_pairs"] - f["attempted_frozen"]
    f["registrations"] = pm["registrations_at_002"]
    _eq("registrations (regions)", regions["registrations"], f["registrations"])
    for route in ("PRIMARY", "FALLBACK", "DEFERRED"):
        f[f"registrations_{route.lower()}"] = regions["registrations_by_route"][route]
    f["suppressed_opposite_side"] = reasons["rejected_opposite_side_suppressed"]
    f["region_assigned"] = regions["region_stage"]["region_assigned"]
    _eq("region assigned", f["registrations"] - f["suppressed_opposite_side"], f["region_assigned"])
    f["photo_regions"] = regions["regions"]
    f["region_photos"] = regions["photo_locations"]
    f["multi_object_regions"] = regions["multi_object_regions"]
    f["conflict_abstain"] = reasons["rejected_region_conflict_abstain"]
    f["conflict_dominated"] = reasons["rejected_region_conflict_dominated"]
    f["cad_alias_accepted"] = reasons["alias_render_identical_cad"]
    f["cad_alias_rejected"] = reasons["cad_alias_of_rejected_region"]
    f["cad_aliases"] = f["cad_alias_accepted"] + f["cad_alias_rejected"]
    f["region_winners"] = f["region_assigned"] - f["conflict_abstain"] - f["conflict_dominated"] - f["cad_aliases"]
    f["check_not_physical"] = reasons["rejected_region_not_physical"] + reasons["rejected_region_not_physical_strict_arm"]
    f["check_not_populated"] = reasons["rejected_region_not_populated"] + reasons["rejected_region_not_populated_strict_arm"]
    f["check_strict_arm"] = reasons["rejected_region_not_physical_strict_arm"] + reasons["rejected_region_not_populated_strict_arm"]
    f["accepted_registrations"] = reasons["accepted"]
    _eq("accepted registrations", accept["accepted_registrations_raw"], f["accepted_registrations"])
    _eq("region check", f["region_winners"] - f["check_not_physical"] - f["check_not_populated"], f["accepted_registrations"])
    _eq("dispositions total", sum(reasons.values()), f["registrations"])
    f["region_groups_checked_front"] = checks["check_F_v1_summary"]["regions"]
    f["region_groups_checked_back"] = checks["check_B_v2_summary"]["regions"]
    f["region_groups_checked"] = f["region_groups_checked_front"] + f["region_groups_checked_back"]
    f["region_groups_strict_back_nonprimary"] = checks["check_Bnp_v1_summary"]["regions"]
    f["mappings_full"] = c["full"]["mappings"]
    f["mappings_safe"] = c["safe"]["mappings"]
    f["mappings_nonprimary"] = f["mappings_full"] - f["mappings_safe"]
    f["near_duplicate_collapsed"] = f["accepted_registrations"] - f["mappings_full"]
    c["funnel"] = f
    c["rule"] = dict(accept["config"], region_overlap_iom=regions["config"]["region_overlap_iom"], final_threshold=regions["config"]["final_threshold"], rule=accept["rule"])
    c["region_check"] = {
        k: {"model": v["model"], "prompt_version": v["prompt_version"], "prompt_sha256": v["prompt_sha256"], "regions": v["regions"], "spent_usd_estimate": v["spent_usd_estimate"]}
        for k, v in checks.items()
    }
    c["region_check_cost_usd"] = round(sum(v["spent_usd_estimate"] for v in checks.values()), 4)

    # v2 -> v3.
    d = summary["v2_delta"]
    in_safe = sum(1 for r in delta if r["in_v3"] and r["v3_mapping_id"] in safe_ids)
    c["v2_delta"] = {
        "v2_members": d["v2_members"],
        "in_v3_full": d["v2_members_in_v3"],
        "in_v3_safe": in_safe,
        "dropped": d["v2_members"] - d["v2_members_in_v3"],
        "dropped_by_reason": d["v2_members_not_in_v3_by_reason"],
        "v3_full_mappings_not_from_v2": d["v3_mappings_not_from_v2_members"],
        "v3_safe_mappings_not_from_v2": c["safe"]["mappings"] - in_safe,
    }
    _eq("v2 dropped by reason", sum(d["v2_members_not_in_v3_by_reason"].values()), c["v2_delta"]["dropped"])
    _eq("v2 delta rows", len(delta), d["v2_members"])
    c["exif"] = {
        "candidate_photos": exif_summary["candidate_photos"],
        "candidate_photos_frames_differ": exif_summary["candidate_photos_frames_differ"],
    }
    safe_table = table.filter(pc.equal(table["in_v3_safe"], True))
    return c, safe_table


def macros(c: dict[str, Any]) -> dict[str, str]:
    s, full, f, d = c["safe"], c["full"], c["funnel"], c["v2_delta"]
    m: dict[str, str] = {}

    def put(name: str, value: Any) -> None:
        m[name] = tex_number(value) if isinstance(value, int) else str(value)

    for suffix, data in (("", s), ("Full", full)):
        put(f"nMappingsAccepted{suffix}", data["mappings"])
        put(f"nAcceptedNormalizedObjects{suffix}", data["normalized_objects"])
        put(f"nAcceptedPhotoLocations{suffix}", data["photo_locations"])
        put(f"nAcceptedPhotoLocationsWithAliases{suffix}", data["photo_locations_with_aliases"])
        put(f"nAcceptedPhotoImages{suffix}", data["distinct_photos_sha256"])
        put(f"nAcceptedBoardSides{suffix}", data["board_sides"])
        put(f"nAcceptedVisualGroups{suffix}", data["visual_groups"])
        put(f"nAcceptedNewBoards{suffix}", data["new_boards_not_in_v2"])
        put(f"nExifRotatedAcceptedPhotos{suffix}", data["exif_frames_differ_photo_locations"])
        for fmt in FORMATS:
            put(f"nMap{fmt}{suffix}", data["by_format"].get(fmt, 0))
            for side, word in (("F", "Front"), ("B", "Back")):
                put(f"nMap{fmt}{word}{suffix}", data["by_format_side"].get(f"{fmt}|{side}", 0))
        put(f"nMapFront{suffix}", data["by_side"].get("F", 0))
        put(f"nMapBack{suffix}", data["by_side"].get("B", 0))
    put("nMappingsFallbackRoute", full["by_route"].get("FALLBACK", 0))
    put("nMappingsDeferredRoute", full["by_route"].get("DEFERRED", 0))
    put("nMappingsNonPrimaryRoute", f["mappings_nonprimary"])
    for key, name in (
        ("attempted_pairs", "nMatcherPairsAttempted"),
        ("attempted_frozen", "nPairsAttemptedFrozen"),
        ("attempted_completion", "nPairsAttemptedCompletion"),
        ("registrations", "nRegistrationsAtThreshold"),
        ("registrations_primary", "nRegistrationsPrimaryRoute"),
        ("registrations_fallback", "nRegistrationsFallbackRoute"),
        ("registrations_deferred", "nRegistrationsDeferredRoute"),
        ("suppressed_opposite_side", "nOppositeSideSuppressed"),
        ("region_assigned", "nRegionAssignedRegistrations"),
        ("photo_regions", "nPhotoRegions"),
        ("region_photos", "nPhotoRegionPhotos"),
        ("multi_object_regions", "nMultiObjectRegions"),
        ("conflict_abstain", "nConflictAbstain"),
        ("conflict_dominated", "nConflictDominated"),
        ("cad_aliases", "nCadAliasRegistrations"),
        ("region_winners", "nRegionWinners"),
        ("region_groups_checked", "nRegionGroupsChecked"),
        ("region_groups_checked_front", "nRegionGroupsCheckedFront"),
        ("region_groups_checked_back", "nRegionGroupsCheckedBack"),
        ("region_groups_strict_back_nonprimary", "nRegionGroupsStrictBack"),
        ("check_not_physical", "nCheckNotPhysical"),
        ("check_not_populated", "nCheckNotPopulated"),
        ("check_strict_arm", "nCheckStrictArm"),
        ("accepted_registrations", "nAcceptedRegistrations"),
        ("near_duplicate_collapsed", "nNearDuplicateCollapsed"),
    ):
        put(name, f[key])
    rule = c["rule"]
    put("fConflictSupportRatio", f"{rule['dominance_ratio']:.1f}")
    put("fRegionOverlapIoM", f"{rule['region_overlap_iom']:.1f}")
    put("nNearDuplicateHammingBits", int(rule["near_duplicate_hamming_bits_of_256"]))
    put("pNearDuplicateAspect", f"{100 * rule['near_duplicate_aspect_tolerance']:.0f}\\%")
    put("fRegionCheckCostUsd", f"\\${c['region_check_cost_usd']:.2f}")
    put("nVtwoMappings", d["v2_members"])
    put("nVtwoRetainedFull", d["in_v3_full"])
    put("nVtwoRetained", d["in_v3_safe"])
    put("nVtwoDropped", d["dropped"])
    r = d["dropped_by_reason"]
    put("nVtwoDroppedConflict", r.get("rejected_region_conflict_abstain", 0) + r.get("rejected_region_conflict_dominated", 0))
    put("nVtwoDroppedNotPhysical", r.get("rejected_region_not_physical", 0) + r.get("rejected_region_not_physical_strict_arm", 0))
    put("nVtwoDroppedNotPopulated", r.get("rejected_region_not_populated", 0) + r.get("rejected_region_not_populated_strict_arm", 0))
    put("nVtwoDroppedSuppressed", r.get("rejected_opposite_side_suppressed", 0))
    put("nVtwoDroppedCadAlias", r.get("alias_render_identical_cad", 0))
    put("nVthreeNewMappings", d["v3_safe_mappings_not_from_v2"])
    put("nVthreeNewMappingsFull", d["v3_full_mappings_not_from_v2"])
    return m


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    verified = verify_inputs(config["inputs"])
    request = {"schema_version": VERSION, "config_name": config["name"], "inputs": verified}

    def build(tmp: Path) -> dict[str, Any]:
        counts, safe_table = compute(config["inputs"])
        write_json(tmp / "v3_counts.json", counts)
        pq.write_table(safe_table, tmp / "accepted_mappings_v3_safe.parquet")
        write_macros(tmp / "numbers_v3.tex", macros(counts), f"Generated by {VERSION} (config {config['name']}); do not edit by hand.")
        return {
            "code_revision": code_revision(Path(__file__).parent),
            "safe": {k: counts["safe"][k] for k in ("mappings", "normalized_objects", "board_sides", "photo_locations", "distinct_photos_sha256")},
            "full": {k: counts["full"][k] for k in ("mappings", "normalized_objects", "board_sides", "photo_locations", "distinct_photos_sha256")},
            "closure_checks": "all passed",
        }

    print(json.dumps(promote(args.output, request, build), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
