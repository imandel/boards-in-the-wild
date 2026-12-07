"""match-expand-v3 L2 acceptance, deduplication and the ``paper-accepted-mappings/v3`` frame.

Consumes the L2 registrations/regions table, the per-region media (dHashes, v3 frame) and
the per-region model check, and applies the calibrated rule (see ``POLICY``):

1. region conflict: a photo region holding registrations of more than one normalized
   object keeps its strongest hypothesis only if its support (min LoMa/RoMa inliers)
   is at least ``dominance_ratio`` x the runner-up's; otherwise every member abstains
   (``rejected_region_conflict_abstain``); dominated members are
   ``rejected_region_conflict_dominated``;
2. region check: the region's model verdict must say ``physical_photo`` and a populated
   board instance (``populated_values``); otherwise ``rejected_region_not_physical`` /
   ``rejected_region_not_populated`` / ``rejected_region_check_missing``;
3. deduplication per board side: registrations whose photos share the exact
   ``content_media_sha256_768`` group, or whose whole-photo 256-bit dHashes differ by at most
   ``near_duplicate_hamming`` bits with aspect ratios within ``near_duplicate_aspect``, are
   one visual-identity group (union-find, transitive). One mapping per
   (side, visual group); the other locations are kept as aliases. Registrations of other
   normalized objects whose registration render is byte-identical to a region winner's are
   observationally identical hypotheses: kept as ``cad_equivalent_object_ids`` of the
   winner's mapping, not counted as conflicts or as separate mappings.

Every registration keeps one final ``disposition`` and reason; nothing is dropped.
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

VERSION = "match-expand-v3-accept/v1"
POLICY_ID = "paper-accepted-mappings/v3-l2"


def hamming(first: str, second: str) -> int:
    return bin(int(first, 16) ^ int(second, 16)).count("1")


def region_decisions(registrations: list[dict[str, Any]], dominance_ratio: float) -> dict[str, tuple[str, str]]:
    """pair_id -> (stage, reason) for region-assigned registrations."""
    by_region: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in registrations:
        if row["region_stage"] == "region_assigned":
            by_region[str(row["photo_region_id"])].append(row)
    decisions: dict[str, tuple[str, str]] = {}
    for rows in by_region.values():
        ranked = sorted(rows, key=lambda row: int(row["region_support_rank"]))
        objects = {str(row["normalized_object_id"]) for row in rows}
        if len(objects) == 1:
            for row in ranked:
                decisions[str(row["pair_id"])] = ("region_winner", "single_object_region")
            continue
        top = ranked[0]
        # Byte-identical registration renders are observationally identical hypotheses (the
        # same drawn board under two normalized objects): aliases of the top, not rivals.
        rivals = [row for row in ranked[1:] if str(row["render_sha256"]) != str(top["render_sha256"])]
        if not rivals:
            decisions[str(top["pair_id"])] = ("region_winner", "render_identical_cad_aliases_only")
            for row in ranked[1:]:
                decisions[str(row["pair_id"])] = ("cad_alias", "alias_render_identical_cad")
            continue
        runner = rivals[0]
        dominates = int(top["support"]) >= dominance_ratio * max(int(runner["support"]), 1)
        for row in ranked:
            if dominates and row is top:
                decisions[str(row["pair_id"])] = ("region_winner", "dominant_hypothesis")
            elif dominates and str(row["render_sha256"]) == str(top["render_sha256"]):
                decisions[str(row["pair_id"])] = ("cad_alias", "alias_render_identical_cad")
            elif dominates:
                decisions[str(row["pair_id"])] = ("rejected", "rejected_region_conflict_dominated")
            else:
                decisions[str(row["pair_id"])] = ("rejected", "rejected_region_conflict_abstain")
    return decisions


def check_passes(check: dict[str, Any] | None, populated_values: set[str]) -> tuple[bool, str]:
    if not check or check.get("status") != "succeeded":
        return False, "rejected_region_check_missing"
    if check.get("medium") != "physical_photo":
        return False, "rejected_region_not_physical"
    if check.get("populated") not in populated_values:
        return False, "rejected_region_not_populated"
    return True, "accepted"


def visual_groups(
    mappings: list[dict[str, Any]], hamming_threshold: int, aspect_tolerance: float
) -> dict[str, str]:
    """pair_id -> visual group id, per board side (union-find)."""
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(first: str, second: str) -> None:
        a, b = find(first), find(second)
        if a != b:
            parent[max(a, b)] = min(a, b)

    by_side: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in mappings:
        by_side[str(row["normalized_subject_id"])].append(row)
    for rows in by_side.values():
        by_exact: defaultdict[str, list[str]] = defaultdict(list)
        for row in rows:
            find(str(row["pair_id"]))
            if row["content_media_sha256_768"]:
                by_exact[str(row["content_media_sha256_768"])].append(str(row["pair_id"]))
        for members in by_exact.values():
            for member in members[1:]:
                union(members[0], member)
        for index, first in enumerate(rows):
            for second in rows[index + 1 :]:
                if not first.get("photo_dhash256") or not second.get("photo_dhash256"):
                    continue
                aspect_a = first["photo_width"] / max(first["photo_height"], 1)
                aspect_b = second["photo_width"] / max(second["photo_height"], 1)
                if abs(aspect_a - aspect_b) > aspect_tolerance * max(aspect_a, aspect_b):
                    continue
                if hamming(first["photo_dhash256"], second["photo_dhash256"]) <= hamming_threshold:
                    union(str(first["pair_id"]), str(second["pair_id"]))
    return {
        pair_id: "visual_group_" + hashlib.sha256(f"{VERSION}\0{find(pair_id)}".encode()).hexdigest()[:24]
        for pair_id in parent
    }


def _region_winners(
    registrations: list[dict[str, Any]],
    media: dict[str, dict[str, Any]],
    dominance_ratio: float,
    near_duplicate_hamming: int,
    near_duplicate_aspect: float,
) -> tuple[dict[str, tuple[str, str]], list[dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]]]:
    """Region decisions, region winners with media fields, and (side, visual group) groups."""
    decisions = region_decisions(registrations, dominance_ratio)
    winners = []
    for row in registrations:
        if row["region_stage"] != "region_assigned" or decisions[str(row["pair_id"])][0] != "region_winner":
            continue
        region_media = media.get(str(row["photo_region_id"])) or {}
        winners.append(
            {
                **row,
                "exif_orientation": region_media.get("exif_orientation"),
                "photo_width": region_media.get("photo_width") or 0,
                "photo_height": region_media.get("photo_height") or 0,
                "photo_dhash256": region_media.get("photo_dhash256"),
                "media_status": region_media.get("media_status", "missing"),
            }
        )
    groups = visual_groups(winners, near_duplicate_hamming, near_duplicate_aspect)
    members: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in winners:
        row["visual_group_id"] = groups[str(row["pair_id"])]
        members[(str(row["normalized_subject_id"]), row["visual_group_id"])].append(row)
    for key in members:
        members[key].sort(
            key=lambda row: (
                row["media_status"] != "succeeded",
                -int(row["support"]),
                float(row["loma_roma_corner_delta"]),
                str(row["pair_id"]),
            )
        )
    return decisions, winners, members


def representatives(
    *, registrations_path: Path, media_path: Path, output_path: Path, dominance_ratio: float,
    near_duplicate_hamming: int, near_duplicate_aspect: float,
) -> dict[str, Any]:
    """The regions whose check decides each (side, visual group): the group representative."""
    registrations = pq.read_table(registrations_path).to_pylist()
    media = {str(row["photo_region_id"]): row for row in pq.read_table(media_path).to_pylist()}
    _, winners, members = _region_winners(registrations, media, dominance_ratio, near_duplicate_hamming, near_duplicate_aspect)
    rows = [
        {
            "photo_region_id": group[0]["photo_region_id"],
            "side": group[0]["side"],
            "predicted_route": group[0]["predicted_route"],
            "group_size": len(group),
            "needs_strict_arm": group[0]["side"] == "B" and group[0]["predicted_route"] != "PRIMARY",
        }
        for group in members.values()
    ]
    pq.write_table(pa.Table.from_pylist(rows), output_path)
    return {
        "region_winners": len(winners),
        "groups": len(rows),
        "F": sum(row["side"] == "F" for row in rows),
        "B": sum(row["side"] == "B" for row in rows),
        "B_non_primary": sum(row["needs_strict_arm"] for row in rows),
    }


def build(
    *,
    registrations_path: Path,
    media_path: Path,
    checks_f_path: Path,
    checks_b_path: Path,
    checks_strict_path: Path | None,
    rule: str,
    output_dir: Path,
    dominance_ratio: float,
    near_duplicate_hamming: int,
    near_duplicate_aspect: float,
    calibration_receipt: Path | None,
) -> dict[str, Any]:
    if rule not in {"base", "route_aware_strict_back"}:
        raise ValueError(f"unknown rule {rule}")
    if output_dir.exists():
        return json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    registrations = pq.read_table(registrations_path).to_pylist()
    media = {str(row["photo_region_id"]): row for row in pq.read_table(media_path).to_pylist()}
    checks = {
        side: {str(row["photo_region_id"]): row for row in pq.read_table(path).to_pylist()}
        for side, path in (("F", checks_f_path), ("B", checks_b_path))
    }
    strict = {str(row["photo_region_id"]): row for row in pq.read_table(checks_strict_path).to_pylist()} if checks_strict_path else {}
    decisions, winners, members = _region_winners(
        registrations, media, dominance_ratio, near_duplicate_hamming, near_duplicate_aspect
    )
    group_of = {str(row["pair_id"]): key for key, group in members.items() for row in group}
    group_verdict: dict[tuple[str, str], tuple[bool, str, dict[str, Any] | None]] = {}
    for key, group in members.items():
        head = group[0]
        check = checks[str(head["side"])].get(str(head["photo_region_id"]))
        ok, reason = check_passes(check, {"populated"})
        if ok and rule == "route_aware_strict_back" and head["side"] == "B" and head["predicted_route"] != "PRIMARY":
            ok, strict_reason = check_passes(strict.get(str(head["photo_region_id"])), {"populated"})
            reason = "accepted" if ok else strict_reason + "_strict_arm"
        group_verdict[key] = (ok, reason, check)
    winner_by_pair = {str(row["pair_id"]): row for row in winners}
    rows = []
    for row in registrations:
        pair_id = str(row["pair_id"])
        extra = winner_by_pair.get(pair_id, {})
        check = None
        if row["region_stage"] != "region_assigned":
            disposition, reason = "rejected", row["region_stage"]
        else:
            stage, reason = decisions[pair_id]
            if stage == "rejected":
                disposition = "rejected"
            elif stage == "cad_alias":
                disposition = "cad_alias"
            else:
                ok, reason, check = group_verdict[group_of[pair_id]]
                disposition = "accepted" if ok else "rejected"
        rows.append(
            {
                **row,
                "photo_frame": PHOTO_FRAME,
                "exif_orientation": extra.get("exif_orientation"),
                "photo_width": extra.get("photo_width"),
                "photo_height": extra.get("photo_height"),
                "photo_dhash256": extra.get("photo_dhash256"),
                "visual_group_id": extra.get("visual_group_id"),
                "region_check_medium": (check or {}).get("medium"),
                "region_check_populated": (check or {}).get("populated"),
                "region_check_model": (check or {}).get("model"),
                "region_check_prompt_version": (check or {}).get("prompt_version"),
                "disposition": disposition,
                "disposition_reason": reason,
                "training_authority": False if row.get("protected_role", "none") != "none" else None,
            }
        )
    accepted = [row for row in rows if row["disposition"] == "accepted"]
    accepted_regions = {str(row["photo_region_id"]) for row in accepted}
    cad_aliases: defaultdict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["disposition"] == "cad_alias":
            if str(row["photo_region_id"]) in accepted_regions:
                cad_aliases[str(row["photo_region_id"])].append(str(row["normalized_object_id"]))
            else:
                row["disposition"] = "rejected"
                row["disposition_reason"] = "cad_alias_of_rejected_region"
    row_by_pair = {str(row["pair_id"]): row for row in rows}
    mappings = []
    aliases = []
    for (subject, group), group_rows in sorted(members.items()):
        if not group_verdict[(subject, group)][0]:
            continue
        ranked = [row_by_pair[str(member["pair_id"])] for member in group_rows]
        head = ranked[0]
        mapping_id = "v3_mapping_" + hashlib.sha256(f"{POLICY_ID}\0{subject}\0{group}".encode()).hexdigest()[:24]
        mappings.append(
            {
                **head,
                "mapping_id": mapping_id,
                "accepted_set_policy_id": POLICY_ID,
                "alias_count": len(ranked) - 1,
                "cad_equivalent_object_ids": sorted(cad_aliases.get(str(head["photo_region_id"]), [])),
                "alias_pair_ids": [str(row["pair_id"]) for row in ranked[1:]],
                "alias_photo_file_location_ids": [str(row["photo_file_location_id"]) for row in ranked[1:]],
            }
        )
        for rank, row in enumerate(ranked):
            aliases.append(
                {
                    "mapping_id": mapping_id,
                    "pair_id": str(row["pair_id"]),
                    "photo_file_location_id": str(row["photo_file_location_id"]),
                    "photo_region_id": str(row["photo_region_id"]),
                    "is_representative": rank == 0,
                    "visual_group_id": group,
                }
            )
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), stage / "registration_dispositions.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(mappings), stage / "accepted_mappings.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(aliases), stage / "mapping_aliases.parquet", compression="zstd")

    def by(rows_: list[dict[str, Any]], *keys: str) -> dict[str, int]:
        return dict(sorted(Counter(" | ".join(str(row[key]) for key in keys) for row in rows_).items()))

    summary = {
        "schema_version": VERSION,
        "policy_id": POLICY_ID,
        "photo_frame": PHOTO_FRAME,
        "rule": rule,
        "registrations": len(rows),
        "dispositions": by(rows, "disposition"),
        "disposition_reasons": by(rows, "disposition_reason"),
        "accepted_registrations_raw": len(accepted),
        "accepted_mappings_deduplicated": len(mappings),
        "accepted_raw_by_route": by(accepted, "predicted_route"),
        "mappings_by_format_side": by(mappings, "format_group", "side"),
        "mappings_by_route": by(mappings, "predicted_route"),
        "mappings_by_route_label": by(mappings, "predicted_route", "predicted_label"),
        "mappings_normalized_objects": len({row["normalized_object_id"] for row in mappings}),
        "mappings_sides": len({row["normalized_subject_id"] for row in mappings}),
        "mappings_photo_locations": len({row["photo_file_location_id"] for row in mappings}),
        "mappings_source_groups": len({row["source_group"] for row in mappings}),
        "mappings_regions": len({row["photo_region_id"] for row in mappings}),
        "mappings_protected_role": by(mappings, "protected_role"),
        "mappings_with_cad_equivalents": sum(bool(row["cad_equivalent_object_ids"]) for row in mappings),
        "config": {
            "dominance_ratio": dominance_ratio,
            "near_duplicate_hamming_bits_of_256": near_duplicate_hamming,
            "near_duplicate_aspect_tolerance": near_duplicate_aspect,
            "calibration_receipt_sha256": sha256_file(calibration_receipt) if calibration_receipt else None,
        },
        "inputs": {
            "registrations": sha256_file(registrations_path),
            "region_media": sha256_file(media_path),
            "region_checks_f": sha256_file(checks_f_path),
            "region_checks_b": sha256_file(checks_b_path),
            "region_checks_strict": sha256_file(checks_strict_path) if checks_strict_path else None,
        },
    }
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    names = ["registration_dispositions.parquet", "accepted_mappings.parquet", "mapping_aliases.parquet", "summary.json"]
    success = {"schema_version": f"{VERSION}-success", "outputs": {name: sha256_file(stage / name) for name in names}}
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    rep = commands.add_parser("representatives")
    rep.add_argument("--registrations", type=Path, required=True)
    rep.add_argument("--media", type=Path, required=True)
    rep.add_argument("--output", type=Path, required=True)
    one = commands.add_parser("build")
    one.add_argument("--registrations", type=Path, required=True)
    one.add_argument("--media", type=Path, required=True)
    one.add_argument("--checks-f", type=Path, required=True)
    one.add_argument("--checks-b", type=Path, required=True)
    one.add_argument("--checks-strict", type=Path)
    one.add_argument("--rule", choices=["base", "route_aware_strict_back"], required=True)
    one.add_argument("--output-dir", type=Path, required=True)
    one.add_argument("--calibration-receipt", type=Path)
    for sub in (rep, one):
        sub.add_argument("--dominance-ratio", type=float, default=1.5)
        sub.add_argument("--near-duplicate-hamming", type=int, default=24)
        sub.add_argument("--near-duplicate-aspect", type=float, default=0.05)
    args = parser.parse_args()
    if args.command == "representatives":
        result = representatives(
            registrations_path=args.registrations, media_path=args.media, output_path=args.output,
            dominance_ratio=args.dominance_ratio, near_duplicate_hamming=args.near_duplicate_hamming,
            near_duplicate_aspect=args.near_duplicate_aspect,
        )
    else:
        result = build(
            registrations_path=args.registrations, media_path=args.media, checks_f_path=args.checks_f,
            checks_b_path=args.checks_b, checks_strict_path=args.checks_strict, rule=args.rule,
            output_dir=args.output_dir, dominance_ratio=args.dominance_ratio,
            near_duplicate_hamming=args.near_duplicate_hamming, near_duplicate_aspect=args.near_duplicate_aspect,
            calibration_receipt=args.calibration_receipt,
        )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
