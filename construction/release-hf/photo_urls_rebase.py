"""Re-target the photo URL table at another accepted set (e.g. v3-safe) for passes 2 and 3.

    python photo_urls_rebase.py <photo_urls_root> <accepted_mappings.parquet> <output_root>
        [--filter in_v3_safe]

Copies every row (URLs and verification results already obtained are kept) and sets
``in_accepted_mapping`` from the given accepted set, so photo_urls_v2.py / photo_urls_v3.py
verify exactly the photos of that set that are not yet SHA-256 verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("photo_urls", type=Path)
    parser.add_argument("accepted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--filter", default=None, help="boolean column of the accepted table")
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print("no-op")
        return
    where = f"where {args.filter}" if args.filter else ""
    accepted = {r[0] for r in duckdb.sql(
        f"select distinct photo_file_location_id from '{args.accepted}' {where}").fetchall()}
    rows = pq.read_table(args.photo_urls / "photo_urls.parquet").to_pylist()
    known = {r["photo_id"] for r in rows}
    missing = accepted - known
    if missing:
        raise SystemExit(f"{len(missing)} accepted photos are not in the candidate photo table")
    for r in rows:
        r["in_accepted_mapping"] = r["photo_id"] in accepted
    staging = args.output.with_name(args.output.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), staging / "photo_urls.parquet", compression="zstd")
    summary = {
        "schema_version": "release-hf-photo-urls-rebase/v1",
        "source": args.photo_urls.name,
        "accepted_sha256": hashlib.sha256(args.accepted.read_bytes()).hexdigest(),
        "filter": args.filter,
        "accepted_photos": len(accepted),
        "already_verified": sum(r["in_accepted_mapping"] and r["url_check"] == "sha256_match" for r in rows),
    }
    (staging / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (staging / "success.json").write_text(json.dumps({
        **summary, "photo_urls_sha256": hashlib.sha256((staging / "photo_urls.parquet").read_bytes()).hexdigest()},
        indent=1) + "\n")
    staging.rename(args.output)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
