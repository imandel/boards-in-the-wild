"""Authoritative per-mapping CAD rights class for the release and every public export.

    python rights_class_table.py <tables_root> <output_root> [--compare <stage8 rights_classes.parquet>]

Source of truth: the release tables' per-candidate class (board_candidates.distribution_class),
which applies the frozen submission policy (rights_decisions_submission_v2) plus the release
decisions: option 1 (TI restricted tier reference-only), all candidates with noncommercial
license evidence reference-only, accepted source terms mirrored. Object rule: a normalized
object is mirrored if ANY alias board-candidate location is
mirrored; mixed-alias objects are flagged.

Output rights_classes.parquet (one row per accepted mapping), stage8-compatible names:
relation_id, geometry_rights_class ('open_cad' | 'reference_only_cad'), rights_basis,
cad_license_expressions_json, rights_class_rule_id, mixed_alias, normalized_object_id,
alias_candidate_ids, mirrored_alias_candidate_ids, reference_reasons.
With --compare, also writes diff.parquet/diff.json against another class table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

RULE_ID = "boards-in-the-wild.cad-rights-class/v1-any-alias"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, default=None)
    parser.add_argument("--accepted", type=Path, default=None,
                        help="take mappings from this accepted table (relation_id, normalized_object_id) "
                             "instead of the tables' mappings; classes still come from the tables")
    parser.add_argument("--accepted-filter", default=None)
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print("no-op")
        return
    staging = args.output.with_name(args.output.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    data = args.tables / "data"
    cands = {r["candidate_id"]: r for r in pq.read_table(data / "board_candidates.parquet", columns=[
        "candidate_id", "distribution_class", "reference_reason", "license_expressions",
        "frozen_evidence_reasons"]).to_pylist()}
    objs = {r["normalized_object_id"]: r for r in pq.read_table(data / "normalized_objects.parquet", columns=[
        "normalized_object_id", "candidate_ids", "distribution_class", "license_expressions"]).to_pylist()}
    if args.accepted is not None:
        import duckdb

        where = f"where {args.accepted_filter}" if args.accepted_filter else ""
        maps = [{"mapping_id": rid, "normalized_object_id": obj,
                 "cad_distribution_class": objs[obj]["distribution_class"]}
                for rid, obj in duckdb.sql(
                    f"select relation_id, normalized_object_id from '{args.accepted}' {where}").fetchall()]
    else:
        maps = pq.read_table(data / "mappings.parquet", columns=[
            "mapping_id", "normalized_object_id", "cad_distribution_class"]).to_pylist()
    rows = []
    for m in maps:
        o = objs[m["normalized_object_id"]]
        aliases = sorted(o["candidate_ids"])
        mirrored = [c for c in aliases if cands[c]["distribution_class"] == "mirrored"]
        is_open = bool(mirrored)
        if is_open != (m["cad_distribution_class"] == "mirrored") or is_open != (o["distribution_class"] == "mirrored"):
            raise SystemExit(f"inconsistent class for {m['mapping_id']}")
        reasons = sorted({cands[c]["reference_reason"] for c in aliases if cands[c]["reference_reason"]})
        evidence = sorted({e for c in mirrored for e in cands[c]["frozen_evidence_reasons"] or []})
        rows.append({
            "relation_id": m["mapping_id"],
            "geometry_rights_class": "open_cad" if is_open else "reference_only_cad",
            "rights_basis": ("mirrored_" + "+".join(evidence)) if is_open else ("reference_only:" + "+".join(reasons)),
            "cad_license_expressions_json": json.dumps(o["license_expressions"] if is_open else []),
            "rights_class_rule_id": RULE_ID,
            "mixed_alias": 0 < len(mirrored) < len(aliases),
            "normalized_object_id": m["normalized_object_id"],
            "alias_candidate_ids": aliases,
            "mirrored_alias_candidate_ids": mirrored,
            "reference_reasons": reasons,
        })
    rows.sort(key=lambda r: r["relation_id"])
    pq.write_table(pa.Table.from_pylist(rows), staging / "rights_classes.parquet", compression="zstd")
    summary = {
        "rule_id": RULE_ID,
        "classes": dict(Counter(r["geometry_rights_class"] for r in rows)),
        "mixed_alias_mappings": sum(r["mixed_alias"] for r in rows),
        "tables_success_sha256": sha256_file(args.tables / "success.json"),
        "board_candidates_sha256": sha256_file(data / "board_candidates.parquet"),
        "accepted_sha256": sha256_file(args.accepted) if args.accepted else None,
        "accepted_filter": args.accepted_filter,
    }
    if args.compare:
        other = {r["relation_id"]: r for r in pq.read_table(args.compare).to_pylist()}
        diff = []
        for r in rows:
            o = other.get(r["relation_id"])
            if o is None or o["geometry_rights_class"] == r["geometry_rights_class"]:
                continue
            if r["geometry_rights_class"] == "open_cad":
                if r["mixed_alias"]:
                    why = "mixed_alias_any_rule"
                elif o["rights_basis"] == "no_root_license_file_evidence":
                    why = "open_evidence_without_root_license_file:" + "+".join(
                        sorted({e for c in r["mirrored_alias_candidate_ids"]
                                for e in cands[c]["frozen_evidence_reasons"] or []}))
                else:
                    why = "other:" + o["rights_basis"]
            else:
                why = "release_reference_only:" + "+".join(r["reference_reasons"])
            diff.append({"relation_id": r["relation_id"], "release_class": r["geometry_rights_class"],
                         "other_class": o["geometry_rights_class"], "other_basis": o["rights_basis"],
                         "reason": why, "mixed_alias": r["mixed_alias"],
                         "release_license_expressions_json": r["cad_license_expressions_json"],
                         "other_license_expressions_json": o.get("cad_license_expressions_json")})
        pq.write_table(pa.Table.from_pylist(diff), staging / "diff.parquet", compression="zstd")
        summary["compare"] = {"other_sha256": sha256_file(args.compare), "differences": len(diff),
                              "by_reason": dict(Counter(d["reason"] for d in diff)),
                              "by_other_basis": dict(Counter(d["other_basis"] for d in diff))}
    (staging / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (staging / "success.json").write_text(json.dumps({
        "rule_id": RULE_ID, "rights_classes_sha256": sha256_file(staging / "rights_classes.parquet"),
        "summary_sha256": sha256_file(staging / "summary.json")}, indent=1) + "\n")
    staging.rename(args.output)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
