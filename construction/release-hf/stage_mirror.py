"""Stage the openly licensed CAD bytes that the HF release mirrors (option 1).

Mirror set (decision 2026-09-29, option 1): raw assets whose frozen submission
rights decision is ``mirror_raw`` with tier ``license_or_terms_governed`` (the TI
``restricted_verbatim_noncommercial`` tier is excluded), plus the normalized KiCad file
of every normalized object with at least one such alias board candidate.

Bytes are read only from exact, previously materialized project paths (the content-
addressed release materialization, its accepted drift delta, and normalization
artifacts) -- never from a legacy root -- and are verified against the recorded SHA-256
and size while copying. Output (content-addressed):

    <out>/raw/<sha[:2]>/<sha>
    <out>/normalized/<sha[:2]>/<sha>
    <out>/objects.parquet  (kind, content_sha256, size_bytes, priority, status)
    <out>/success.json

Resumable: rerunning skips files already present with the right size. The namespace is
built as ``<out>.partial`` and renamed when every object verified.

Usage: python stage_mirror.py <inputs_root> <output_root> [--workers N] [--plan-only]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "release-hf-v1-mirror/v1"
JU = "/data/ecad-corpus"
MATERIALIZATION = f"{JU}/releases/ecad-corpus-v1/materialization-ecad-only-v1/objects"
DELTA = f"{JU}/releases/ecad-corpus-v1/pro-drift-refresh-v1/execution/objects"
OBJECTS = (
    "/data/ecad-corpus-runs/match-expand-v3-frozen-inputs-v1/"
    "unified_match_pipeline_v1/subject_snapshot_v2/objects.parquet"
)
ACCEPTED = (
    "/data/ecad-corpus-runs/match-expand-v3-frozen-inputs-v1/"
    "unified_match_pipeline_v1/stage7_accepted_mappings_v2/accepted_mappings.parquet"
)
OPEN = "(distribution_mode = 'mirror_raw' and mirror_tier = 'license_or_terms_governed')"


def build_plan(inputs: Path) -> pa.Table:
    con = duckdb.connect()
    rd = inputs / "rights_decisions_submission_v2"
    con.execute(
        f"create view asset as select * from '{rd}/asset_rights_decisions.parquet'"
    )
    con.execute(
        f"create view cand as select * from '{rd}/candidate_rights_decisions.parquet'"
    )
    con.execute(
        f"create view raw as select * from '{inputs}/plan-ecad-accepted-v2/raw_assets.parquet'"
    )
    con.execute(f"create view obj as select * from '{OBJECTS}'")
    con.execute(f"create view acc as select * from '{ACCEPTED}'")
    # accepted-mapping project groups get priority 0 so they land first
    con.execute(
        "create table acc_groups as select list(distinct g) gs from "
        "(select unnest(project_group_ids) g from acc)"
    )
    raw = con.execute(
        f"""
        select 'raw' as kind, a.content_sha256, any_value(a.size_bytes) size_bytes,
               any_value(r.object_source) object_source,
               any_value(r.object_relative_path) object_relative_path,
               min(case when list_has_any(a.project_group_ids, (select gs from acc_groups))
                        then 0 else 2 end) priority
        from asset a join raw r using (file_location_id)
        where {OPEN}
        group by a.content_sha256
        """
    ).to_arrow_table().to_pylist()
    rows = []
    for row in raw:
        base = DELTA if row["object_source"].startswith("accepted_delta:") else MATERIALIZATION
        rel = row["object_relative_path"]
        if rel != f"sha256/{row['content_sha256'][:2]}/{row['content_sha256']}":
            raise ValueError(f"unexpected object path {rel}")
        rows.append(
            {
                "kind": "raw",
                "content_sha256": row["content_sha256"],
                "size_bytes": int(row["size_bytes"]),
                "source_path": f"{base}/{rel}",
                "priority": int(row["priority"]),
            }
        )
    normalized = con.execute(
        f"""
        with ol as (select normalized_object_id, normalized_sha256, normalized_size_bytes,
                           normalized_path_runtime, unnest(file_location_ids) loc from obj),
             openobj as (select distinct normalized_object_id from ol join cand
                         on cand.file_location_id = ol.loc where {OPEN}),
             accobj as (select distinct normalized_object_id from acc)
        select o.normalized_sha256 content_sha256, any_value(o.normalized_size_bytes) size_bytes,
               any_value(o.normalized_path_runtime) source_path,
               min(case when o.normalized_object_id in (select * from accobj) then 1 else 3 end)
                   priority
        from obj o where o.normalized_object_id in (select * from openobj)
        group by o.normalized_sha256
        """
    ).to_arrow_table().to_pylist()
    for row in normalized:
        if not row["source_path"].startswith(f"{JU}/"):
            raise ValueError(f"normalized source outside project root: {row['source_path']}")
        rows.append({"kind": "normalized", **row, "size_bytes": int(row["size_bytes"])})
    rows.sort(key=lambda r: (r["priority"], r["kind"], r["content_sha256"]))
    return pa.Table.from_pylist(rows)


def _copy_one(row: dict, staging: Path) -> dict:
    sha = row["content_sha256"]
    dest = staging / row["kind"] / sha[:2] / sha
    if dest.is_file() and dest.stat().st_size == row["size_bytes"]:
        return {**row, "status": "present", "seconds": 0.0}
    started = time.monotonic()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    digest = hashlib.sha256()
    size = 0
    try:
        with open(row["source_path"], "rb") as reader, open(tmp, "wb") as writer:
            for block in iter(lambda: reader.read(4 << 20), b""):
                digest.update(block)
                size += len(block)
                writer.write(block)
    except OSError as error:
        tmp.unlink(missing_ok=True)
        return {**row, "status": f"read_error:{type(error).__name__}", "seconds": 0.0}
    if digest.hexdigest() != sha or size != row["size_bytes"]:
        tmp.unlink(missing_ok=True)
        return {**row, "status": "hash_or_size_mismatch", "seconds": 0.0}
    os.chmod(tmp, 0o640)
    tmp.rename(dest)
    return {**row, "status": "copied", "seconds": time.monotonic() - started}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print(f"no-op: {args.output} complete")
        return
    staging = args.output.with_name(args.output.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    plan_path = staging / "plan.parquet"
    if not plan_path.is_file():
        pq.write_table(build_plan(args.inputs), plan_path, compression="zstd")
    plan = pq.read_table(plan_path).to_pylist()
    by_kind: dict[str, list[int]] = {}
    for row in plan:
        by_kind.setdefault(row["kind"], [0, 0])
        by_kind[row["kind"]][0] += 1
        by_kind[row["kind"]][1] += row["size_bytes"]
    print(f"plan: {len(plan)} objects {json.dumps(by_kind)}", flush=True)
    if args.plan_only:
        return
    results = []
    total_bytes = sum(r["size_bytes"] for r in plan)
    done_bytes = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_copy_one, row, staging) for row in plan]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            done_bytes += result["size_bytes"]
            if index % 250 == 0 or index == len(plan):
                elapsed = time.monotonic() - started
                rate = done_bytes / max(elapsed, 1e-6)
                eta = (total_bytes - done_bytes) / max(rate, 1)
                bad = sum(r["status"] not in ("copied", "present") for r in results)
                print(
                    f"{index}/{len(plan)} objects {done_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB "
                    f"{rate / 1e6:.1f} MB/s eta {eta / 60:.0f} min failures {bad}",
                    flush=True,
                )
    results.sort(key=lambda r: (r["kind"], r["content_sha256"]))
    pq.write_table(
        pa.Table.from_pylist(
            [{k: v for k, v in r.items() if k != "source_path"} for r in results]
        ),
        staging / "objects.parquet",
        compression="zstd",
    )
    failures = [r for r in results if r["status"] not in ("copied", "present")]
    summary = {
        "schema_version": SCHEMA,
        "objects": len(results),
        "bytes": total_bytes,
        "by_kind": by_kind,
        "failures": len(failures),
        "legacy_roots_read": False,
        "directories_enumerated": False,
    }
    (staging / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if failures:
        print(f"NOT promoted: {len(failures)} failures; see summary.json", flush=True)
        return
    objects_sha = hashlib.sha256((staging / "objects.parquet").read_bytes()).hexdigest()
    (staging / "success.json").write_text(
        json.dumps({**summary, "objects_parquet_sha256": objects_sha}, indent=1) + "\n"
    )
    staging.rename(args.output)
    print(f"promoted {args.output}", flush=True)


if __name__ == "__main__":
    main()
