#!/usr/bin/env python3
"""Provisional per-mapping rights class for an accepted table release has not classified yet.

This is a LOOKUP, not a new rule: release's authority is per normalized object and per board
candidate in its frozen tables (``normalized_objects.parquet``, ``board_candidates.parquet``),
under ``boards-in-the-wild.cad-rights-class/v1-any-alias``. For each mapping of the given
accepted table, the object's alias candidates are read from those tables exactly as release's
``experiments/release_hf/rights_class_table.py`` does, and the output uses release's columns.
``--verify-against`` recomputes a table release already issued and must reproduce it row for
row, or nothing is written. Provisional until release issues its own table for that set.

Usage: rights_lookup.py --tables <release tables dir> --tables-success-sha256 SHA
         --accepted PARQUET --accepted-sha256 SHA --output DIR
         [--verify-accepted PARQUET --verify-against <release rights dir>]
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


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(accepted: list[dict], objects: dict, candidates: dict) -> list[dict]:
    rows = []
    for mapping in accepted:
        obj = objects[mapping["normalized_object_id"]]
        aliases = sorted(obj["candidate_ids"])
        mirrored = [c for c in aliases if candidates[c]["distribution_class"] == "mirrored"]
        is_open = bool(mirrored)
        if is_open != (obj["distribution_class"] == "mirrored"):
            raise SystemExit(f"object class inconsistent with its candidates: {mapping['relation_id']}")
        reasons = sorted({candidates[c]["reference_reason"] for c in aliases if candidates[c]["reference_reason"]})
        evidence = sorted({e for c in mirrored for e in candidates[c]["frozen_evidence_reasons"] or []})
        rows.append(
            {
                "relation_id": mapping["relation_id"],
                "geometry_rights_class": "open_cad" if is_open else "reference_only_cad",
                "rights_basis": ("mirrored_" + "+".join(evidence)) if is_open else ("reference_only:" + "+".join(reasons)),
                "cad_license_expressions_json": json.dumps(obj["license_expressions"] if is_open else []),
                "rights_class_rule_id": RULE_ID,
                "mixed_alias": 0 < len(mirrored) < len(aliases),
                "normalized_object_id": mapping["normalized_object_id"],
                "alias_candidate_ids": aliases,
                "mirrored_alias_candidate_ids": mirrored,
                "reference_reasons": reasons,
            }
        )
    return sorted(rows, key=lambda row: row["relation_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--tables-success-sha256", required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--accepted-sha256", required=True)
    parser.add_argument("--verify-accepted", type=Path, required=True)
    parser.add_argument("--verify-against", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha(args.tables / "success.json") != args.tables_success_sha256:
        raise SystemExit("release tables receipt mismatch")
    if sha(args.accepted) != args.accepted_sha256:
        raise SystemExit("accepted table mismatch")
    data = args.tables / "data"
    candidates = {
        r["candidate_id"]: r
        for r in pq.read_table(
            data / "board_candidates.parquet",
            columns=["candidate_id", "distribution_class", "reference_reason", "license_expressions", "frozen_evidence_reasons"],
        ).to_pylist()
    }
    objects = {
        r["normalized_object_id"]: r
        for r in pq.read_table(
            data / "normalized_objects.parquet",
            columns=["normalized_object_id", "candidate_ids", "distribution_class", "license_expressions"],
        ).to_pylist()
    }
    # Reproduction: the lookup must reproduce release's issued table on its own mapping set.
    issued = {r["relation_id"]: r for r in pq.read_table(args.verify_against / "rights_classes.parquet").to_pylist()}
    verify_rows = classify(
        pq.read_table(args.verify_accepted, columns=["relation_id", "normalized_object_id"]).to_pylist(),
        objects,
        candidates,
    )
    fields = ("geometry_rights_class", "cad_license_expressions_json", "mixed_alias", "rights_basis")
    mismatches = [
        r["relation_id"] for r in verify_rows if any(r[f] != issued[r["relation_id"]][f] for f in fields)
    ]
    if len(verify_rows) != len(issued) or mismatches:
        raise SystemExit(f"lookup does not reproduce release's issued table: {len(mismatches)} rows differ")
    rows = classify(
        pq.read_table(args.accepted, columns=["relation_id", "normalized_object_id"]).to_pylist(),
        objects,
        candidates,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "rights_classes.parquet", compression="zstd")
    summary = {
        "rule_id": RULE_ID,
        "producer": "stage8-paper rights_lookup.py over release tables (provisional until release issues this set)",
        "classes": dict(Counter(r["geometry_rights_class"] for r in rows)),
        "mixed_alias_mappings": sum(r["mixed_alias"] for r in rows),
        "tables_success_sha256": args.tables_success_sha256,
        "accepted_sha256": args.accepted_sha256,
        "reproduced_release_table": {"rows": len(verify_rows), "mismatches": 0},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    (args.output / "success.json").write_text(
        json.dumps(
            {
                "rule_id": RULE_ID,
                "rights_classes_sha256": sha(args.output / "rights_classes.parquet"),
                "summary_sha256": sha(args.output / "summary.json"),
                "provisional": True,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
