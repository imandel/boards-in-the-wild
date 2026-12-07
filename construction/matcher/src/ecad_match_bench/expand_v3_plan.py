"""Freeze the match-expand-v3 execution manifest for one scope.

Scheduling-only change relative to the frozen Profile B run: pairs that the early stop or
the five-window cap never reached are executed with the unchanged matcher. The output is
a subset of the frozen ``pair_manifest_v1/pairs.parquet`` rows, byte-for-byte in every
column (same pair IDs, render bank, photo locations, plan signals), so every production
module consumes it unchanged.

Scopes (see the census for sizes):

* ``S0`` remaining PRIMARY pairs on every side + remaining FALLBACK pairs on capped sides;
* ``S1`` every remaining PRIMARY/FALLBACK pair (each side's full frozen queue);
* ``S2`` every remaining executable pair, DEFERRED included (evidence only: DEFERRED
  attempts are never fed to the frozen-policy cumulative selection);
* ``requested`` an explicit pair list (dry run / probes) with a purpose per pair.

Every requested or in-scope pair that is *not* executed stays queryable with a reason:
``already_attempted_frozen_noop`` (production attempt is reused unchanged),
``protected_<tier>`` (sealed identity; the photo is never opened), or
``route_outside_scope``. Legacy photo reads are limited to the exact manifest rows
written here (decision 0008): the purpose and output namespace are recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_inputs import sha256_file

VERSION = "match-expand-v3-execution-plan/v1"
SEALED_TIERS = ("sealed_photo", "sealed_design", "sealed_project_group")
SCOPES = ("S0", "S1", "S2", "requested")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _in_scope(scope: str, row: dict[str, Any]) -> bool:
    route = row["predicted_route"]
    if scope == "S0":
        return route == "PRIMARY" or (route == "FALLBACK" and row["side_class"] == "capped")
    if scope == "S1":
        return route in {"PRIMARY", "FALLBACK"}
    if scope == "S2":
        return True
    raise ValueError(f"unknown scope {scope}")


def build(
    *,
    census_dir: Path,
    pairs_path: Path,
    scope: str,
    output_dir: Path,
    output_namespace: str,
    requested_path: Path | None = None,
    excluded_tiers: tuple[str, ...] = SEALED_TIERS,
    code_revision: str,
) -> dict[str, Any]:
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    if (scope == "requested") != (requested_path is not None):
        raise ValueError("--requested is required exactly for scope=requested")
    census_path = census_dir / "pair_census.parquet"
    inputs = {
        "census_success": sha256_file(census_dir / "success.json"),
        "census": sha256_file(census_path),
        "pairs": sha256_file(pairs_path),
    }
    if requested_path is not None:
        inputs["requested"] = sha256_file(requested_path)
    config = {
        "implementation": VERSION,
        "scope": scope,
        "excluded_protected_tiers": sorted(excluded_tiers),
        "output_namespace": output_namespace,
        "code_revision": code_revision,
    }
    fingerprint = hashlib.sha256(
        json.dumps({"inputs": inputs, "config": config}, sort_keys=True).encode()
    ).hexdigest()
    if output_dir.exists():
        success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
        if success.get("request_fingerprint") != fingerprint:
            raise ValueError("existing execution plan has another request fingerprint")
        for name, digest in success["outputs"].items():
            if sha256_file(output_dir / name) != digest:
                raise ValueError(f"execution plan checksum mismatch: {name}")
        return success

    census = {
        str(row["pair_id"]): row
        for row in pq.read_table(
            census_path,
            columns=[
                "pair_id",
                "normalized_subject_id",
                "predicted_route",
                "matcher_batch_index",
                "side_class",
                "attempted",
                "protected_tier",
                "format_group",
                "side",
            ],
        ).to_pylist()
    }
    if requested_path is not None:
        requested_rows = pq.read_table(requested_path).to_pylist()
        purposes: dict[str, str] = {}
        for row in requested_rows:
            pair_id = str(row["pair_id"])
            if pair_id not in census:
                raise ValueError(f"requested pair is not in the frozen universe: {pair_id}")
            if pair_id in purposes:
                raise ValueError(f"requested pair listed twice: {pair_id}")
            purposes[pair_id] = str(row["purpose"])
        considered = sorted(purposes)
    else:
        purposes = {}
        considered = sorted(
            pair_id for pair_id, row in census.items() if not row["attempted"] and _in_scope(scope, row)
        )

    execute: list[str] = []
    not_executed: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []
    for pair_id in considered:
        row = census[pair_id]
        purpose = purposes.get(pair_id, f"scope_{scope}")
        if row["protected_tier"] in excluded_tiers:
            reason = f"protected_{row['protected_tier']}"
        elif row["attempted"] and purpose == "reproduction":
            # A reproduction arm re-executes frozen production pairs on purpose; its
            # attempts are compared with, never substituted for, the frozen attempts.
            reason = ""
        elif row["attempted"]:
            reason = "already_attempted_frozen_noop"
        else:
            reason = ""
        base = {
            "pair_id": pair_id,
            "purpose": purpose,
            "normalized_subject_id": row["normalized_subject_id"],
            "predicted_route": row["predicted_route"],
            "matcher_batch_index": int(row["matcher_batch_index"]),
            "side_class": row["side_class"],
            "format_group": row["format_group"],
            "side": row["side"],
            "protected_tier": row["protected_tier"],
        }
        if reason:
            not_executed.append({**base, "reason_code": reason})
        else:
            execute.append(pair_id)
            index_rows.append(base)

    pairs_table = pq.read_table(pairs_path)
    selected = pairs_table.filter(pc.is_in(pairs_table["pair_id"], value_set=pa.array(execute)))
    selected = selected.sort_by([("pair_id", "ascending")])
    if selected.num_rows != len(execute):
        raise ValueError("execution rows do not close over the selected pair IDs")
    if len(set(selected["pair_id"].to_pylist())) != selected.num_rows:
        raise ValueError("duplicate execution pair IDs")

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pq.write_table(selected, stage / "execution_pairs.parquet", compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(sorted(index_rows, key=lambda row: row["pair_id"])),
        stage / "execution_index.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(
            sorted(not_executed, key=lambda row: row["pair_id"]),
            schema=pa.schema(
                [
                    ("pair_id", pa.string()),
                    ("purpose", pa.string()),
                    ("normalized_subject_id", pa.string()),
                    ("predicted_route", pa.string()),
                    ("matcher_batch_index", pa.int64()),
                    ("side_class", pa.string()),
                    ("format_group", pa.string()),
                    ("side", pa.string()),
                    ("protected_tier", pa.string()),
                    ("reason_code", pa.string()),
                ]
            ),
        ),
        stage / "not_executed.parquet",
        compression="zstd",
    )
    photos = set(selected["photo_file_location_id"].to_pylist())
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "scope": scope,
        "considered_pairs": len(considered),
        "execution_pairs": len(execute),
        "execution_sides": len(set(selected["board_side_group_id"].to_pylist())),
        "execution_photos": len(photos),
        "execution_by_route": dict(Counter(row["predicted_route"] for row in index_rows)),
        "execution_by_purpose": dict(sorted(Counter(row["purpose"] for row in index_rows).items())),
        "execution_by_side_class": dict(sorted(Counter(row["side_class"] for row in index_rows).items())),
        "not_executed_by_reason": dict(sorted(Counter(row["reason_code"] for row in not_executed).items())),
        "max_pairs_per_side_batch": max(
            Counter(
                (row["normalized_subject_id"], row["matcher_batch_index"]) for row in index_rows
            ).values(),
            default=0,
        ),
        "legacy_access_contract": {
            "decision": "0008 manifest-bound exact reads",
            "manifest": "execution_pairs.parquet (frozen pair_manifest_v1 rows: snapshot, location, path, size, mtime)",
            "purpose": "LoMa-R/RoMa v2 registration of pairs the frozen early stop and cap did not reach",
            "output_namespace": output_namespace,
            "directories_enumerated": False,
            "writes_to_legacy_roots": False,
        },
        "config": config,
        "inputs": inputs,
    }
    _write_json(stage / "summary.json", summary)
    names = ["execution_pairs.parquet", "execution_index.parquet", "not_executed.parquet", "summary.json"]
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "execution_pairs": len(execute),
        "outputs": {name: sha256_file(stage / name) for name in names},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--scope", choices=SCOPES, required=True)
    parser.add_argument("--requested", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-namespace", required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument(
        "--exclude-tiers",
        default=",".join(SEALED_TIERS),
        help="comma-separated protected tiers to skip; empty string runs everything "
        "(owner decision 2026-09-28: nothing in the internet corpus is sealed)",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                census_dir=args.census_dir,
                pairs_path=args.pairs,
                scope=args.scope,
                output_dir=args.output_dir,
                output_namespace=args.output_namespace,
                requested_path=args.requested,
                excluded_tiers=tuple(value for value in args.exclude_tiers.split(",") if value),
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
