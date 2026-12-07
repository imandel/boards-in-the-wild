"""Select the match-expand-v3 dry-run cohort (branch coverage + random yield probe).

Deterministic (hash-ordered, seeded) selection from the Phase 1 census; no media opened.
Every selected pair carries a ``purpose`` consumed by ``expand_v3_plan``:

Branch cohort (each branch must be non-empty):

* ``branch_primary_stopped_v2`` / ``branch_primary_stopped_non_v2`` — every remaining
  frozen-route pair of a few primary-stopped sides (completion after the early stop);
* ``branch_capped`` — every remaining frozen-route pair of a few capped sides
  (continuation past the five-window cap to queue exhaustion);
* ``branch_opposite_side_v2_photo`` / ``branch_other_board_v2_photo`` — unattempted pairs
  whose photo already carries a v2 mapping of the opposite side / another board (the
  cross-side suppression and spatial-conflict paths that can touch v2 members);
* ``noop_check`` — already-attempted pairs: must be skipped and reused, never re-run;
* ``protected_check`` — sealed-identity pairs: must be excluded, never opened;
* ``reproduction`` — random already-attempted production pairs re-executed on purpose
  and compared with the frozen attempts (reproduction arm).

Random probe (``probe:<stratum>``): a seeded simple random sample of unattempted,
non-protected pairs within each stratum, measuring registration rates directly on the
population the completion run would execute.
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

VERSION = "match-expand-v3-dryrun-cohort/v1"
SEED = "match-expand-v3-dryrun-v1"
SEALED = {"sealed_photo", "sealed_design", "sealed_project_group"}
PROBE_STRATA = {
    "capped_primary": lambda r: r["side_class"] == "capped" and r["predicted_route"] == "PRIMARY",
    "capped_fallback": lambda r: r["side_class"] == "capped" and r["predicted_route"] == "FALLBACK",
    "stopped_v2_primary": lambda r: r["side_class"] == "primary_stopped_v2" and r["predicted_route"] == "PRIMARY",
    "stopped_non_v2_primary": lambda r: r["side_class"] == "primary_stopped_non_v2" and r["predicted_route"] == "PRIMARY",
    "stopped_fallback": lambda r: r["side_class"].startswith("primary_stopped") and r["predicted_route"] == "FALLBACK",
    "deferred_populated_unmatchable": lambda r: r["predicted_label"] == "populated_physical_unmatchable",
    "deferred_no_useful_board": lambda r: r["predicted_label"] == "no_useful_visible_board",
}


def _order(*parts: str) -> str:
    return hashlib.sha256("\0".join((SEED,) + parts).encode()).hexdigest()


def build(
    *,
    census_dir: Path,
    output_dir: Path,
    probe_per_stratum: int = 150,
    branch_sides: int = 2,
    max_branch_queue: int = 16,
    conflict_pairs: int = 8,
    reproduction_pairs: int = 96,
) -> dict[str, Any]:
    census_path = census_dir / "pair_census.parquet"
    config = {
        "implementation": VERSION,
        "seed": SEED,
        "probe_per_stratum": probe_per_stratum,
        "branch_sides": branch_sides,
        "max_branch_queue": max_branch_queue,
        "conflict_pairs": conflict_pairs,
        "reproduction_pairs": reproduction_pairs,
        "census_sha256": sha256_file(census_path),
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if output_dir.exists():
        success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
        if success["request_fingerprint"] != fingerprint:
            raise ValueError("existing dry-run cohort has another fingerprint")
        return success
    rows = pq.read_table(census_path).to_pylist()
    chosen: dict[str, dict[str, Any]] = {}

    def take(row: dict[str, Any], purpose: str) -> None:
        if row["pair_id"] not in chosen:
            chosen[row["pair_id"]] = {"pair_id": row["pair_id"], "purpose": purpose}

    remaining_by_side: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    attempted_by_side: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["attempted"]:
            attempted_by_side[row["normalized_subject_id"]].append(row)
        elif row["executable_frozen_route"]:
            remaining_by_side[row["normalized_subject_id"]].append(row)

    for side_class, purpose in (
        ("primary_stopped_v2", "branch_primary_stopped_v2"),
        ("primary_stopped_non_v2", "branch_primary_stopped_non_v2"),
        ("capped", "branch_capped"),
    ):
        eligible = sorted(
            (
                side
                for side, members in remaining_by_side.items()
                if members[0]["side_class"] == side_class
                and len(members) <= max_branch_queue
                and not any(member["protected_tier"] in SEALED for member in members)
                and any(member["predicted_route"] == "PRIMARY" for member in members)
            ),
            key=lambda side: _order("branch", side_class, side),
        )
        for side in eligible[:branch_sides]:
            for member in remaining_by_side[side]:
                take(member, purpose)
            noop = sorted(attempted_by_side[side], key=lambda r: _order("noop", r["pair_id"]))
            for member in noop[:1]:
                take(member, "noop_check")

    for flag, purpose in (
        ("photo_hosts_opposite_side_v2_mapping", "branch_opposite_side_v2_photo"),
        ("photo_hosts_other_board_v2_mapping", "branch_other_board_v2_photo"),
    ):
        eligible = sorted(
            (
                row
                for row in rows
                if row[flag]
                and not row["attempted"]
                and row["executable_frozen_route"]
                and row["protected_tier"] not in SEALED
            ),
            key=lambda row: _order(purpose, row["pair_id"]),
        )
        for row in eligible[:conflict_pairs]:
            take(row, purpose)

    protected = sorted(
        (row for row in rows if not row["attempted"] and row["protected_tier"] in SEALED),
        key=lambda row: _order("protected", row["pair_id"]),
    )
    for tier in sorted(SEALED):
        for row in [row for row in protected if row["protected_tier"] == tier][:1]:
            take(row, "protected_check")

    reproduction = sorted(
        (row for row in rows if row["attempted"] and row["protected_tier"] not in SEALED),
        key=lambda row: _order("reproduction", row["pair_id"]),
    )
    for row in reproduction[:reproduction_pairs]:
        take(row, "reproduction")

    strata_sizes = {}
    for stratum, predicate in PROBE_STRATA.items():
        population = [
            row
            for row in rows
            if not row["attempted"] and row["protected_tier"] not in SEALED and predicate(row)
        ]
        strata_sizes[stratum] = len(population)
        ordered = sorted(population, key=lambda row: _order("probe", stratum, row["pair_id"]))
        taken = 0
        for row in ordered:
            if taken >= probe_per_stratum:
                break
            if row["pair_id"] in chosen:
                continue
            chosen[row["pair_id"]] = {"pair_id": row["pair_id"], "purpose": f"probe:{stratum}"}
            taken += 1

    selected = sorted(chosen.values(), key=lambda row: row["pair_id"])
    counts = Counter(row["purpose"] for row in selected)
    required = [
        "branch_primary_stopped_v2",
        "branch_primary_stopped_non_v2",
        "branch_capped",
        "branch_opposite_side_v2_photo",
        "branch_other_board_v2_photo",
        "noop_check",
        "protected_check",
        "reproduction",
    ] + [f"probe:{name}" for name in PROBE_STRATA]
    empty = [name for name in required if counts.get(name, 0) == 0]
    if empty:
        raise ValueError(f"dry-run branches are empty: {empty}")
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    # The reproduction arm executes frozen pairs again; it gets its own plan so its
    # attempts can never enter cumulative selection next to the frozen attempts.
    pq.write_table(
        pa.Table.from_pylist([row for row in selected if row["purpose"] != "reproduction"]),
        stage / "requested_pairs.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([row for row in selected if row["purpose"] == "reproduction"]),
        stage / "reproduction_pairs.parquet",
    )
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "requested_pairs": len(selected),
        "by_purpose": dict(sorted(counts.items())),
        "probe_population_sizes": strata_sizes,
        "probe_inclusion_probability": {
            name: (min(probe_per_stratum, size) / size if size else None)
            for name, size in strata_sizes.items()
        },
        "config": config,
    }
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "requested_pairs_sha256": sha256_file(stage / "requested_pairs.parquet"),
        "reproduction_pairs_sha256": sha256_file(stage / "reproduction_pairs.parquet"),
        "summary_sha256": sha256_file(stage / "summary.json"),
    }
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--probe-per-stratum", type=int, default=150)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                census_dir=args.census_dir,
                output_dir=args.output_dir,
                probe_per_stratum=args.probe_per_stratum,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
