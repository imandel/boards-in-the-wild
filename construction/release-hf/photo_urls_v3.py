"""Third URL-recovery pass (same rules: exact SHA-256 match only, <=4 requests per host,
contact User-Agent, no bytes kept) for accepted photos still without a verified URL.

New candidate sources:
  a. Adafruit: the wider rendition ladder seen on product pages
     (product-videos/1024x768, 1200x900, 970x728, 640x480, 310x233, original);
  b. vendor product images: the OSHWA-registered project website and documentation URL of
     the photo's repository (source_record_relations associated_oshwa_project), parsed
     for images with the corpus file name;
  c. one more request for the exact recorded URL whose bytes did not match (CDN edges differ).

Usage: python photo_urls_v3.py <pass2_root> <output_root>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import photo_urls as p1
import photo_urls_v2 as p2
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "release-hf-v1-photo-urls/v3"
ADAFRUIT = ("product-videos/1024x768", "1200x900", "970x728", "640x480", "310x233", "original")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pass2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print("no-op")
        return
    staging = args.output.with_name(args.output.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    prev = {r["photo_id"]: r for r in pq.read_table(args.pass2 / "photo_urls.parquet").to_pylist()}
    con = duckdb.connect()
    rel = dict(con.execute(
        f"select file_location_id, relative_path from '{p1.CATALOG}/legacy_oshwa/records.parquet' "
        f"union all select file_location_id, relative_path from '{p1.CATALOG}/legacy_hw/records.parquet'"
    ).fetchall())
    # repository native id -> OSHWA project pages
    records = {rid: (kind, native, url, payload) for rid, kind, native, url, payload in con.execute(
        f"select source_record_id, record_kind, native_record_id, source_url, native_payload_json "
        f"from '{p1.SOURCE_METADATA}/source_records.parquet' "
        f"where record_kind in ('repository', 'repository_tree', 'oshwa_project')").fetchall()}
    repo_ids = defaultdict(set)
    for rid, (kind, native, _, _) in records.items():
        if kind in ("repository", "repository_tree"):
            repo_ids[native.lower()].add(rid)
    oshwa_pages = defaultdict(set)
    for a, b in con.execute(
        f"select from_source_record_id, to_source_record_id from '{p1.SOURCE_METADATA}/source_record_relations.parquet' "
        f"where relation_type = 'associated_oshwa_project'").fetchall():
        for x, y in ((a, b), (b, a)):
            if x in records and y in records and records[y][0] == "oshwa_project" and records[x][0] != "oshwa_project":
                payload = json.loads(records[y][3])
                for url in (records[y][2], payload.get("projectWebsite"), payload.get("documentationUrl")):
                    if isinstance(url, str) and url.startswith("http") and "github.com" not in url:
                        oshwa_pages[records[x][1].lower()].add(url)
    targets = [pid for pid, r in prev.items()
               if r["in_accepted_mapping"] and r["url_check"] not in ("sha256_match", "derived_from_document")]
    journal_path = staging / "fetch_journal.jsonl"
    journal = {}
    if journal_path.is_file():
        for line in journal_path.read_text().splitlines():
            rec = json.loads(line)
            journal[rec["url"]] = rec
    limiter = p1.HostLimiter(per_host=4)
    candidates: dict[str, list[tuple[str, str]]] = defaultdict(list)
    page_cache: dict[str, set[str]] = {}

    def page_images(url: str) -> set[str]:
        if url not in page_cache:
            text = p2.fetch_text(url, limiter)
            page_cache[url] = p2.image_urls(text, url) if text else set()
        return page_cache[url]

    def build(pid: str) -> None:
        try:
            path = rel[pid]
            fname = path.rsplit("/", 1)[-1]
            r = prev[pid]
            if r["direct_url"]:
                candidates[pid].append((p2.encode(r["direct_url"]), "recheck_recorded_cdn_edge"))
            if "/_product_images/" in path:
                owner_repo = "/".join(path.split("/")[:2]).lower()
                if owner_repo.startswith("adafruit/"):
                    for rung in ADAFRUIT:
                        candidates[pid].append((p2.encode(f"https://cdn-shop.adafruit.com/{rung}/{fname}"),
                                                "vendor_cdn_pattern_adafruit_ladder"))
                for page in sorted(oshwa_pages.get(owner_repo, ())):
                    for img in page_images(page):
                        if p2.basename(img).lower() == fname.lower():
                            for v in p2.variants(img):
                                candidates[pid].append((v, "page_parse_oshwa_project"))
        except Exception as error:  # noqa: BLE001
            print(f"candidate build failed for {pid}: {error!r}"[:300], flush=True)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(build, targets))
    todo = sorted({u for pid in targets for u, _ in candidates[pid]
                   if u not in journal and p2.uhost(u) not in p2.UNREACHABLE_HOSTS})
    print(f"targets={len(targets)} oshwa_repos={len(oshwa_pages)} candidate_urls={len(todo)}", flush=True)
    if todo:
        p1.fetch_all(todo, journal, journal_path, workers=16)
    out, methods = [], Counter()
    for pid, r in prev.items():
        row = dict(r)
        if pid in targets:
            hit = next(((u, m) for u, m in candidates.get(pid, [])
                        if journal.get(u, {}).get("sha256") == r["sha256"]), None)
            if hit:
                row.update(direct_url=hit[0], url_check="sha256_match",
                           url_checked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(journal[hit[0]]["checked_at"])),
                           url_check_evidence="release-hf-v1-photo-urls-v3 fetch", url_recovery_method=hit[1],
                           direct_url_kind=r["direct_url_kind"] or hit[1])
                methods[hit[1]] += 1
        out.append(row)
    pq.write_table(pa.Table.from_pylist(out), staging / "photo_urls.parquet", compression="zstd")
    summary = {"schema_version": SCHEMA, "pass2": args.pass2.name, "targets": len(targets),
               "recovered_by_method": dict(methods), "fetched_bytes_retained": False}
    (staging / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    digest = hashlib.sha256((staging / "photo_urls.parquet").read_bytes()).hexdigest()
    (staging / "success.json").write_text(json.dumps({"schema_version": SCHEMA, "photo_urls_sha256": digest}, indent=1) + "\n")
    staging.rename(args.output)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
