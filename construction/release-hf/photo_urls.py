"""Resolve source URLs for candidate photos and verify accepted-mapping photos by SHA-256.

Stage A (offline, all candidate photos): for each photo file location
  1. a source-metadata photo claim whose native payload records ``local_path`` ==
     the photo's corpus path -> ``recorded_source_metadata`` (the download URL recorded
     at acquisition) and the record page;
  2. a GitHub repository-tree image claim -> ``repository_raw_path`` on the repository's
     recorded default branch (not commit-pinned);
  3. an unclaimed ``_product_images`` file (scraped from vendor product pages; the
     scraper never persisted its URLs) -> deterministic vendor CDN pattern for Adafruit
     (``cdn-shop.adafruit.com/<rung>/<file>``, rung ladder 970x728, 1200x900, original)
     and SparkFun (``www.sparkfun.com/media/catalog/product/<c1>/<c2>/<file>``),
     following our upstream photo recovery patterns; the page is
     the repository URL (and the Adafruit product page when the file name carries a PID);
  4. otherwise the repository or record page only, or nothing.

Stage B: reuse byte evidence already recorded by upstream-photo-recovery-adafruit-fetch-v1
and upstream-photo-recovery-cdn-probe-v1 (URL -> SHA-256 of the fetched bytes).

Stage C (network, accepted-mapping photos only): GET each still-unverified direct URL,
hash the stream, keep no bytes. Polite: <=4 concurrent requests per host, backoff on
429/5xx, User-Agent with contact address. A URL is ``verified`` only when the SHA-256 of
the served bytes equals the corpus photo's SHA-256.

Usage: python photo_urls.py <output_root> [--no-fetch] [--workers N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "release-hf-v1-photo-urls/v1"
RUNS = Path("/data/ecad-corpus-runs")
INPUTS = RUNS / "release-hf-v1-inputs"
CATALOG = RUNS / "release-hf-v1-inputs-catalog" / "catalog"
SOURCE_METADATA = RUNS / "paper-cr-inputs-v1" / "source_metadata"
STAGING = RUNS / "match-expand-v3-staging-v1" / "staging_manifest.parquet"
ACCEPTED = (
    RUNS / "match-expand-v3-frozen-inputs-v1" / "unified_match_pipeline_v1"
    / "stage7_accepted_mappings_v2" / "accepted_mappings.parquet"
)
PRIOR_FETCH = [
    RUNS / "upstream-photo-recovery-adafruit-fetch-v1" / "fetch_journal.jsonl",
    RUNS / "upstream-photo-recovery-cdn-probe-v1" / "probes.jsonl",
]
USER_AGENT = "boards-in-the-wild-release/1.0 (dataset URL verification; contact im334@cornell.edu)"
ADAFRUIT_RUNGS = ("970x728", "1200x900", "original")


def _quote_path(path: str) -> str:
    return urllib.parse.quote(path, safe="/")


def _find_local(payload, target: str):
    if isinstance(payload, dict):
        if payload.get("local_path") == target:
            yield payload
        for value in payload.values():
            yield from _find_local(value, target)
    elif isinstance(payload, list):
        for value in payload:
            yield from _find_local(value, target)


def resolve() -> list[dict]:
    con = duckdb.connect()
    photos = con.execute(
        f"""
        select s.key id, s.sha256, s.size_bytes, c.logical_root_id, c.relative_path
        from '{STAGING}' s
        join (select file_location_id, logical_root_id, relative_path from '{CATALOG}/legacy_hw/records.parquet'
              union all
              select file_location_id, logical_root_id, relative_path from '{CATALOG}/legacy_oshwa/records.parquet') c
          on c.file_location_id = s.key
        where s.kind = 'photo'
        order by s.key
        """
    ).fetchall()
    claims = defaultdict(list)
    for loc, record, role in con.execute(
        f"select file_location_id, source_record_id, claim_role from "
        f"'{INPUTS}/source_metadata/file_claims.parquet' where match_status = 'matched'"
        f" and claim_role in ('photos', 'image')"
    ).fetchall():
        claims[loc].append((record, role))
    needed = {record for values in claims.values() for record, _ in values}
    records = {}
    for record, kind, native, url, payload, source in con.execute(
        f"select r.source_record_id, r.record_kind, r.native_record_id, r.source_url,"
        f" r.native_payload_json, s.native_source_id from '{SOURCE_METADATA}/source_records.parquet' r"
        f" join '{SOURCE_METADATA}/sources.parquet' s using (source_id)"
    ).fetchall():
        if record in needed or kind == "repository":
            records[record] = (kind, native, url, payload, source)
    branch = {}
    for kind, native, url, payload, _ in records.values():
        if kind in ("repository", "repository_tree"):
            value = json.loads(payload).get("default_branch")
            if value:
                branch.setdefault(native.lower(), value)
    rows = []
    for photo_id, sha, size, root, rel in photos:
        row = {
            "photo_id": photo_id,
            "sha256": sha,
            "size_bytes": size,
            "source_id": None,
            "source_record_ids": sorted({r for r, _ in claims.get(photo_id, [])}),
            "direct_url": None,
            "direct_url_kind": None,
            "alternate_urls": [],
            "page_url": None,
        }
        resolved = False
        for record, role in sorted(claims.get(photo_id, []), key=lambda x: (x[1] != "photos", x[0])):
            kind, native, page, payload, source = records[record]
            row["source_id"] = source
            if role == "photos":
                hits = list(_find_local(json.loads(payload), rel))
                if hits and (hits[0].get("source_url") or hits[0].get("url")):
                    hit = hits[0]
                    row["direct_url"] = hit.get("source_url") or hit.get("url")
                    row["direct_url_kind"] = "recorded_source_metadata"
                    extra = hit.get("extra")
                    page_url = None
                    if isinstance(extra, str) and "page_url" in extra:
                        match = re.search(r"'page_url': '([^']+)'", extra)
                        page_url = match.group(1) if match else None
                    row["page_url"] = page_url or page
                    resolved = True
                    break
                row["page_url"] = row["page_url"] or page
            elif role == "image" and kind == "repository_tree":
                owner_repo = native
                prefix = owner_repo + "/"
                if rel.startswith(prefix) and branch.get(owner_repo.lower()):
                    repo_path = rel[len(prefix):]
                    row["direct_url"] = (
                        f"https://raw.githubusercontent.com/{owner_repo}/"
                        f"{branch[owner_repo.lower()]}/{_quote_path(repo_path)}"
                    )
                    row["direct_url_kind"] = "repository_raw_path"
                    row["page_url"] = page or f"https://github.com/{owner_repo}"
                    resolved = True
                    break
                row["page_url"] = row["page_url"] or page
        if not resolved and root == "legacy_oshwa" and "/_product_images/" in rel:
            owner, repo = rel.split("/", 2)[:2]
            fname = rel.rsplit("/", 1)[-1]
            row["source_id"] = row["source_id"] or "github_repositories"
            row["page_url"] = f"https://github.com/{owner}/{repo}"
            if owner.lower() == "adafruit":
                urls = [f"https://cdn-shop.adafruit.com/{rung}/{_quote_path(fname)}" for rung in ADAFRUIT_RUNGS]
                row["direct_url"], row["alternate_urls"] = urls[0], urls[1:]
                row["direct_url_kind"] = "vendor_cdn_pattern"
                pid = re.match(r"^(\d+)-\d+", fname)
                if pid:
                    row["page_url"] = f"https://www.adafruit.com/product/{pid.group(1)}"
            elif owner.lower() == "sparkfun" and len(fname) >= 2:
                row["direct_url"] = (
                    "https://www.sparkfun.com/media/catalog/product/"
                    f"{_quote_path(fname[0].lower())}/{_quote_path(fname[1].lower())}/{_quote_path(fname)}"
                )
                row["direct_url_kind"] = "vendor_cdn_pattern"
        elif not resolved and root == "legacy_oshwa" and row["page_url"] is None:
            owner, repo = rel.split("/", 2)[:2]
            row["page_url"] = f"https://github.com/{owner}/{repo}"
        rows.append(row)
    return rows


def prior_evidence() -> dict[str, dict]:
    evidence = {}
    for path in PRIOR_FETCH:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            record = json.loads(line)
            for attempt in record.get("attempts", []) + record.get("renditions", []):
                sha = attempt.get("sha256")
                url = attempt.get("url")
                if url and sha:
                    evidence[url] = {
                        "sha256": sha,
                        "checked_at": attempt.get("retrieved_at") or attempt.get("fetched_at"),
                        "evidence": path.parent.name,
                    }
    return evidence


class HostLimiter:
    def __init__(self, per_host: int):
        self.per_host = per_host
        self.locks: dict[str, threading.Semaphore] = defaultdict(lambda: threading.Semaphore(per_host))
        self.guard = threading.Lock()

    def get(self, host: str) -> threading.Semaphore:
        with self.guard:
            return self.locks[host]


def fetch_sha(url: str, limiter: HostLimiter) -> dict:
    host = urllib.parse.urlparse(url).netloc
    delay = 2.0
    last = {}
    for attempt in range(3):
        with limiter.get(host):
            started = time.time()
            try:
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=30) as response:
                    digest = hashlib.sha256()
                    size = 0
                    for block in iter(lambda: response.read(1 << 20), b""):
                        digest.update(block)
                        size += len(block)
                    return {"url": url, "http_status": response.status, "sha256": digest.hexdigest(),
                            "bytes": size, "checked_at": started, "error": None}
            except urllib.error.HTTPError as error:
                last = {"url": url, "http_status": error.code, "sha256": None, "bytes": None,
                        "checked_at": started, "error": f"HTTP {error.code}"}
                if error.code not in (429, 500, 502, 503, 504):
                    return last
            except Exception as error:  # noqa: BLE001 - network failures are recorded
                last = {"url": url, "http_status": None, "sha256": None, "bytes": None,
                        "checked_at": started, "error": f"{type(error).__name__}: {error}"[:200]}
                if attempt >= 1:
                    return last
        time.sleep(delay)
        delay *= 2
    return last


def fetch_all(urls: list[str], journal: dict, journal_path: Path, workers: int) -> None:
    """Per-host lanes (<=4 concurrent per host) so a slow host cannot starve the others."""

    by_host: dict[str, list[str]] = defaultdict(list)
    for url in dict.fromkeys(urls):
        by_host[urllib.parse.urlparse(url).netloc].append(url)
    lock = threading.Lock()
    limiter = HostLimiter(per_host=4)
    done = [0]
    total = sum(len(v) for v in by_host.values())
    print(f"fetching {total} urls over {len(by_host)} hosts", flush=True)
    tasks = [host_urls[lane::4] for host_urls in by_host.values() for lane in range(4)]
    tasks = [t for t in tasks if t]
    with journal_path.open("a") as out:

        def worker(lane_urls: list[str]) -> None:
            for url in lane_urls:
                result = fetch_sha(url, limiter)
                with lock:
                    out.write(json.dumps(result, sort_keys=True) + "\n")
                    out.flush()
                    journal[url] = result
                    done[0] += 1
                    if done[0] % 200 == 0:
                        print(f"fetched {done[0]}/{total}", flush=True)

        with ThreadPoolExecutor(max(workers, len(tasks))) as pool:
            list(pool.map(worker, tasks))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-fetch", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print("no-op")
        return
    staging = args.output.with_name(args.output.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    rows = resolve()
    accepted = {r[0] for r in duckdb.sql(f"select distinct photo_file_location_id from '{ACCEPTED}'").fetchall()}
    evidence = prior_evidence()
    journal_path = staging / "fetch_journal.jsonl"
    journal = {}
    if journal_path.is_file():
        for line in journal_path.read_text().splitlines():
            record = json.loads(line)
            journal[record["url"]] = record
    todo = []
    for row in rows:
        if row["photo_id"] not in accepted or not row["direct_url"]:
            continue
        for url in [row["direct_url"], *row["alternate_urls"]]:
            if url in evidence and evidence[url]["sha256"] == row["sha256"]:
                break
            if url in journal:
                if journal[url].get("sha256") == row["sha256"]:
                    break
                continue
            todo.append(url)
            break  # one new URL per photo per pass; rungs continue on the next pass
    print(f"photos={len(rows)} accepted={len(accepted)} prior_evidence_urls={len(evidence)} "
          f"journal={len(journal)} to_fetch={len(todo)}", flush=True)
    if not args.no_fetch:
        for _ in range(3):  # pass 1 + two more passes over the Adafruit rung ladder
            if not todo:
                break
            fetch_all(todo, journal, journal_path, args.workers)
            todo = []
            for row in rows:
                if row["photo_id"] not in accepted or not row["alternate_urls"]:
                    continue
                urls = [row["direct_url"], *row["alternate_urls"]]
                if any((evidence.get(u) or journal.get(u) or {}).get("sha256") == row["sha256"] for u in urls):
                    continue
                pending = [u for u in urls if u not in journal and u not in evidence]
                if pending:
                    todo.append(pending[0])
    out_rows = []
    for row in rows:
        verified_url, verified_at, verified_via = None, None, None
        status = "not_checked"
        for url in [u for u in [row["direct_url"], *row["alternate_urls"]] if u]:
            seen = evidence.get(url) or journal.get(url)
            if not seen:
                continue
            if seen.get("sha256") == row["sha256"]:
                verified_url, verified_at = url, seen.get("checked_at")
                verified_via = seen.get("evidence") or "release-hf-v1-photo-urls fetch"
                status = "sha256_match"
                break
            status = "sha256_mismatch" if seen.get("sha256") else f"unreachable:{seen.get('error')}"
        if verified_url:
            direct = verified_url
        elif row["direct_url_kind"] == "vendor_cdn_pattern":
            direct = None  # an unverified pattern guess is not published as the photo URL
        else:
            direct = row["direct_url"]
        out_rows.append({
            "photo_id": row["photo_id"],
            "sha256": row["sha256"],
            "size_bytes": row["size_bytes"],
            "source_id": row["source_id"],
            "source_record_ids": row["source_record_ids"],
            "direct_url": direct,
            "direct_url_kind": row["direct_url_kind"] if direct else None,
            "url_check": status,
            "url_checked_at": (
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(verified_at))
                if isinstance(verified_at, (int, float)) else None
            ),
            "url_check_evidence": verified_via,
            "page_url": row["page_url"],
            "in_accepted_mapping": row["photo_id"] in accepted,
        })
    pq.write_table(pa.Table.from_pylist(out_rows), staging / "photo_urls.parquet", compression="zstd")
    counts = Counter(
        (r["in_accepted_mapping"], r["direct_url_kind"], r["url_check"], r["page_url"] is not None)
        for r in out_rows
    )
    summary = {
        "schema_version": SCHEMA,
        "photos": len(out_rows),
        "accepted_photos": sum(r["in_accepted_mapping"] for r in out_rows),
        "user_agent": USER_AGENT,
        "fetched_bytes_retained": False,
        "counts": [
            {"accepted": a, "direct_url_kind": k, "url_check": s, "has_page_url": p, "photos": n}
            for (a, k, s, p), n in sorted(counts.items(), key=lambda x: str(x[0]))
        ],
    }
    (staging / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    digest = hashlib.sha256((staging / "photo_urls.parquet").read_bytes()).hexdigest()
    (staging / "success.json").write_text(
        json.dumps({"schema_version": SCHEMA, "photo_urls_sha256": digest,
                    "fetch_performed": not args.no_fetch}, indent=1) + "\n"
    )
    staging.rename(args.output)
    print("done", flush=True)


if __name__ == "__main__":
    main()
