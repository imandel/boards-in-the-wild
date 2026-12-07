"""Second URL-recovery pass for accepted-mapping photos without a verified direct URL.

Decision 2026-09-29: reconstruct direct URLs wherever possible, accepting a
candidate only on an exact SHA-256 match; same politeness rules (<=4 concurrent requests
per host, backoff, contact User-Agent, no fetched bytes kept).

Candidates per photo (all verified by SHA-256):
  a. the pass-1 URL(s) again, percent-encoded (spaces broke pass 1; some CDNs serve
     different renditions on different edges, so a second request can match);
  b. SparkFun product images: the Magento gallery "full" rendition that the original
     scraper downloaded, ``www.sparkfun.com/media/catalog/product/cache/<full>/<c1>/<c2>/<file>``
     (cache key read from the live gallery JSON; verified on two files before use);
  c. page parsing: fetch the recorded page (record page, or for vendor product images the
     vendor links found in the repository README) and collect <img>/srcset/og:image/JSON
     image URLs whose file name equals the corpus file name or the recorded URL's file
     name, plus query-stripped / CDN-size-stripped variants.
TI photos that were extracted from a PDF record the PDF URL and page instead (the photo
bytes are derived, so no direct URL can be verified).

Usage: python photo_urls_v2.py <pass1_root> <output_root> [--no-fetch]
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import threading
import time
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import photo_urls as p1
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "release-hf-v1-photo-urls/v2"
SPARKFUN_FULL = "f8158826193ba5faa8b862a9bd1eb9e9"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif")
URL_RE = re.compile(r"""https?:(?:\\?/){2}[^\s"'<>()\\]+(?:\\/[^\s"'<>()\\]+)*""")
SKIP_LINK_HOSTS = ("github.com", "githubusercontent.com", "shields.io", "creativecommons.org",
                   "youtube.com", "youtu.be", "twitter.com", "x.com", "facebook.com",
                   "instagram.com", "wikipedia.org", "oshwa.org")


def encode(url: str) -> str:
    return urllib.parse.quote(url, safe=":/?&=%#+,;@~!$'()*[]")


def upath(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).path
    except ValueError:
        return ""


def uhost(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).netloc.lower()
    except ValueError:
        return ""


def basename(url: str) -> str:
    return urllib.parse.unquote(upath(url).rsplit("/", 1)[-1])


def variants(url: str) -> list[str]:
    out = [url]
    stripped = url.split("?", 1)[0]
    out.append(stripped)
    out.append(re.sub(r"/cache/[0-9a-f]{32}/", "/", stripped))
    out.append(re.sub(r"_(\d+x\d*|\d*x\d+)(?=\.[A-Za-z]+$)", "", stripped))  # shopify size suffix
    out.append(re.sub(r"/r/\d+-\d+/", "/", stripped))
    return list(dict.fromkeys(encode(u) for u in out))


UNREACHABLE_HOSTS = {"www.analog.com", "analog.com"}  # pass 1: every request timed out


def fetch_text(url: str, limiter) -> str | None:
    host = urllib.parse.urlparse(url).netloc
    if host in UNREACHABLE_HOSTS:
        return None
    with limiter.get(host):
        try:
            req = p1.urllib.request.Request(encode(url), headers={"User-Agent": p1.USER_AGENT})
            with p1.urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read(8 << 20)
                return data.decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return None


def image_urls(page: str, base: str) -> set[str]:
    found = set()
    text = html.unescape(page)
    for m in URL_RE.finditer(text):
        u = m.group(0).replace("\\/", "/")
        if upath(u).lower().endswith(IMAGE_EXT):
            found.add(u)
    for m in re.finditer(r"""(?:src|data-src|content|href)\s*=\s*["']([^"']+)["']""", text):
        u = urllib.parse.urljoin(base, m.group(1))
        if upath(u).lower().endswith(IMAGE_EXT):
            found.add(u)
    for m in re.finditer(r"""srcset\s*=\s*["']([^"']+)["']""", text):
        for part in m.group(1).split(","):
            try:
                u = urllib.parse.urljoin(base, part.strip().split(" ")[0])
            except ValueError:
                continue
            if upath(u).lower().endswith(IMAGE_EXT):
                found.add(u)
    return {u if not u.startswith("//") else "https:" + u for u in found}


def readme_links(owner_repo: str, branch: str, limiter) -> list[str]:
    links = []
    for name in ("README.md", "readme.md", "Readme.md", "README.rst", "README"):
        text = fetch_text(f"https://raw.githubusercontent.com/{owner_repo}/{branch}/{name}", limiter)
        if text:
            for m in URL_RE.finditer(text):
                u = m.group(0).rstrip(".,;)]")
                host = uhost(u)
                if host and not any(h in host for h in SKIP_LINK_HOSTS) and not u.lower().endswith(IMAGE_EXT):
                    links.append(u)
            break
    return list(dict.fromkeys(links))[:6]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pass1", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-fetch", action="store_true")
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print("no-op")
        return
    staging = args.output.with_name(args.output.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    prev = {r["photo_id"]: r for r in pq.read_table(args.pass1 / "photo_urls.parquet").to_pylist()}
    resolved = {r["photo_id"]: r for r in p1.resolve()}
    con = duckdb.connect()
    rel = dict(con.execute(
        f"select file_location_id, relative_path from '{p1.CATALOG}/legacy_hw/records.parquet' "
        f"union all select file_location_id, relative_path from '{p1.CATALOG}/legacy_oshwa/records.parquet'"
    ).fetchall())
    branches = {}
    for native, payload in con.execute(
        f"select native_record_id, native_payload_json from '{p1.SOURCE_METADATA}/source_records.parquet' "
        f"where record_kind in ('repository', 'repository_tree')"
    ).fetchall():
        b = json.loads(payload).get("default_branch")
        if b:
            branches.setdefault(native.lower(), (native, b))
    # TI PDF-derived photos: record the PDF URL and page
    pdf_info = {}
    records = {}
    for rid, payload in con.execute(
        f"select source_record_id, native_payload_json from '{p1.SOURCE_METADATA}/source_records.parquet' "
        f"where source_id in (select source_id from '{p1.SOURCE_METADATA}/sources.parquet')"
    ).fetchall():
        records[rid] = payload
    targets = [pid for pid, r in prev.items() if r["in_accepted_mapping"] and r["url_check"] != "sha256_match"]
    for pid in targets:
        path = rel[pid]
        for rid in prev[pid]["source_record_ids"] or []:
            payload = json.loads(records.get(rid, "{}"))
            if not isinstance(payload, dict):
                continue
            for photo in payload.get("photos") or []:
                if isinstance(photo, dict) and photo.get("local_path") == path and isinstance(photo.get("extra"), dict) \
                        and photo["extra"].get("from_pdf"):
                    pdf_local = photo["extra"]["from_pdf"]
                    pdf_url = next((f.get("url") or f.get("source_url") for f in payload.get("files") or []
                                    if isinstance(f, dict) and f.get("local_path") == pdf_local), None)
                    pdf_info[pid] = {"derived_from_url": pdf_url, "derived_from_page": photo["extra"].get("page")}
    journal_path = staging / "fetch_journal.jsonl"
    journal = {}
    if journal_path.is_file():
        for line in journal_path.read_text().splitlines():
            rec = json.loads(line)
            journal[rec["url"]] = rec
    limiter = p1.HostLimiter(per_host=4)
    # candidate generation (network for page parsing)
    candidates: dict[str, list[tuple[str, str]]] = defaultdict(list)
    page_cache: dict[str, set[str]] = {}
    page_lock = threading.Lock()

    def page_images(url: str) -> set[str]:
        with page_lock:
            if url in page_cache:
                return page_cache[url]
        text = fetch_text(url, limiter) if not args.no_fetch else None
        imgs = image_urls(text, url) if text else set()
        with page_lock:
            page_cache[url] = imgs
        return imgs

    def build(pid: str) -> None:
        try:
            _build(pid)
        except Exception as error:  # noqa: BLE001 - one bad page must not stop the pass
            print(f"candidate build failed for {pid}: {error!r}"[:300], flush=True)

    def _build(pid: str) -> None:
        if pid in pdf_info:
            return
        r = resolved[pid]
        path = rel[pid]
        fname = path.rsplit("/", 1)[-1]
        names = {fname}
        for u in [r["direct_url"], *r["alternate_urls"]]:
            if u:
                names.add(basename(u))
                for v in variants(u):
                    candidates[pid].append((v, "recheck_recorded_or_reconstructed"))
        if path.startswith("sparkfun/") and "/_product_images/" in path:
            for c1, c2 in ((fname[0], fname[1]), (fname[0].lower(), fname[1].lower())):
                candidates[pid].append((encode(
                    f"https://www.sparkfun.com/media/catalog/product/cache/{SPARKFUN_FULL}/{c1}/{c2}/{fname}"),
                    "vendor_cdn_pattern_sparkfun_full"))
        pages = []
        page = r["page_url"]
        if page and "github.com" not in page:
            pages.append(page)
        if "/_product_images/" in path:
            owner_repo = "/".join(path.split("/")[:2])
            if owner_repo.lower() in branches and not args.no_fetch:
                native, branch = branches[owner_repo.lower()]
                pages.extend(readme_links(native, branch, limiter))
        for pg in pages:
            for img in page_images(pg):
                if basename(img) in names or basename(img).lower() in {n.lower() for n in names}:
                    for v in variants(img):
                        candidates[pid].append((v, "page_parse"))

    if not args.no_fetch:
        with ThreadPoolExecutor(32) as pool:
            list(pool.map(build, targets))
    todo = sorted({u for pid in targets for u, _ in candidates[pid]
                   if u not in journal and uhost(u) not in UNREACHABLE_HOSTS})
    print(f"targets={len(targets)} pdf_derived={len(pdf_info)} candidate_urls={len(todo)}", flush=True)
    if not args.no_fetch and todo:
        p1.fetch_all(todo, journal, journal_path, workers=16)
    by_sha = defaultdict(list)
    for u, rec in journal.items():
        if rec.get("sha256"):
            by_sha[rec["sha256"]].append(u)
    out = []
    methods = Counter()
    for pid, r in prev.items():
        row = dict(r)
        row["url_recovery_method"] = "pass1" if r["url_check"] == "sha256_match" else None
        row["derived_from_url"] = None
        row["derived_from_page"] = None
        if r["in_accepted_mapping"] and r["url_check"] != "sha256_match":
            hit = next(((u, m) for u, m in candidates.get(pid, [])
                        if journal.get(u, {}).get("sha256") == r["sha256"]), None)
            if hit:
                row.update(direct_url=hit[0], url_check="sha256_match",
                           url_checked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(journal[hit[0]]["checked_at"])),
                           url_check_evidence="release-hf-v1-photo-urls-v2 fetch", url_recovery_method=hit[1],
                           direct_url_kind=r["direct_url_kind"] or hit[1])
                methods[hit[1]] += 1
            elif pid in pdf_info:
                row.update(pdf_info[pid])
                row["url_check"] = "derived_from_document"
        out.append(row)
    pq.write_table(pa.Table.from_pylist(out), staging / "photo_urls.parquet", compression="zstd")
    summary = {"schema_version": SCHEMA, "pass1": str(args.pass1.name), "targets": len(targets),
               "recovered_by_method": dict(methods), "pdf_derived": len(pdf_info),
               "fetched_bytes_retained": False, "user_agent": p1.USER_AGENT}
    (staging / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    digest = hashlib.sha256((staging / "photo_urls.parquet").read_bytes()).hexdigest()
    (staging / "success.json").write_text(json.dumps({"schema_version": SCHEMA, "photo_urls_sha256": digest,
                                                      "fetch_performed": not args.no_fetch}, indent=1) + "\n")
    staging.rename(args.output)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
