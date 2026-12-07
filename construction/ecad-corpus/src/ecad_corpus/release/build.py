"""Immutable local release construction from a validated, fully materialized plan.

The build verifies every published object from project-controlled storage, creates a
path-free content inventory, and emits a small same-origin browser index.  It neither
opens legacy roots nor contacts remote object storage.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.storage import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .spec import load_release_spec
from .validation import validate_release_plan

RELEASE_BUILD_VERSION = "ecad-corpus.release-build/v1"
COPY_BLOCK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ReleaseBuildSummary:
    output_root: Path
    objects: int
    object_bytes: int
    browser_entries: int
    build_fingerprint: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(COPY_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def _safe_relative_path(value: str, *, label: str) -> Path:
    path = Path(value)
    if path.is_absolute() or not value or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{label} is not a safe relative path")
    return path


def _safe_child(root: Path, relative: str, *, label: str) -> Path:
    path = root / _safe_relative_path(relative, label=label)
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} escapes configured root") from error
    return path


def _object_key(digest: str) -> str:
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"invalid SHA-256 digest: {digest!r}")
    return f"objects/sha256/{digest[:2]}/{digest}"


def _path_record(
    *,
    digest: str,
    object_key: str,
    size_bytes: int,
    source_path: Path,
    source_kind: str,
    content_type: str,
) -> dict[str, Any]:
    if object_key != _object_key(digest):
        raise ValueError(f"object key does not agree with SHA-256: {object_key}")
    if size_bytes < 0:
        raise ValueError("object size must be nonnegative")
    return {
        "sha256": digest,
        "object_key": object_key,
        "size_bytes": size_bytes,
        "source_path": str(source_path),
        "source_kind": source_kind,
        "content_type": content_type,
    }


def _add_source(sources: dict[str, dict[str, Any]], record: dict[str, Any]) -> None:
    existing = sources.get(record["sha256"])
    if existing is None:
        sources[record["sha256"]] = record
        return
    for field in ("object_key", "size_bytes"):
        if existing[field] != record[field]:
            raise ValueError(f"conflicting content-addressed object metadata: {record['sha256']}")


def _verify_object(record: dict[str, Any]) -> tuple[str, int]:
    source = Path(record["source_path"])
    if not source.is_file():
        raise ValueError(f"release object source is not a regular file: {source}")
    size = source.stat().st_size
    if size != int(record["size_bytes"]):
        raise ValueError(f"release object size mismatch: {record['sha256']}")
    digest = _sha256_file(source)
    if digest != record["sha256"]:
        raise ValueError(f"release object SHA-256 mismatch: {record['sha256']}")
    return digest, size


def _verify_sources(sources: dict[str, dict[str, Any]], *, workers: int) -> None:
    if workers < 1:
        raise ValueError("workers must be positive")
    records = [sources[digest] for digest in sorted(sources)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_verify_object, record): record["sha256"] for record in records}
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 1000 == 0 or index == len(records):
                print(f"verified release objects {index}/{len(records)}", flush=True)


def _browser_index(*, plan_root: Path, release_id: str, plan_fingerprint: str) -> bytes:
    raw_by_location = {
        row["file_location_id"]: row
        for row in pq.read_table(plan_root / "raw_assets.parquet").to_pylist()
    }
    candidates = []
    for row in pq.read_table(plan_root / "board_candidates.parquet").to_pylist():
        raw = raw_by_location.get(row["file_location_id"])
        if raw is None:
            raise ValueError("board candidate has no matching release raw asset")
        candidates.append(
            {
                "id": row["normalization_input_id"],
                "path": row["relative_path"],
                "root": row["logical_root_id"],
                "format": row["probable_format"],
                "status": row["effective_status"],
                "reason": row["effective_reason_code"],
                "raw_object_key": raw["object_key"],
                "normalized_object_key": row.get("normalized_object_key"),
                "project_group_ids": row["project_group_ids"],
            }
        )
    candidates.sort(key=lambda row: row["id"])
    projects = sorted(
        pq.read_table(plan_root / "project_groups.parquet").to_pylist(),
        key=lambda row: row["project_group_id"],
    )
    payload = {
        "schema_version": "ecad-corpus.release-browser-index/v1",
        "release_id": release_id,
        "plan_fingerprint": plan_fingerprint,
        "board_candidates": candidates,
        "project_groups": projects,
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def _browser_html(*, release_id: str, plan_fingerprint: str) -> bytes:
    # The browser index intentionally uses textContent and generated anchors only; no source
    # filename or URL is interpolated as HTML.
    return f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{release_id} browser</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; min-width: 0; font: 14px/1.4 system-ui, sans-serif; color: #202124; }}
main {{ width: 100%; padding: 1rem; }}
h1 {{ margin: 0 0 .25rem; font-size: 1.4rem; }}
p {{ margin: .25rem 0 .75rem; }}
.controls {{ display: flex; flex-wrap: wrap; gap: .6rem; align-items: center; margin-bottom: .75rem; }}
input, select {{ max-width: 100%; padding: .3rem; font: inherit; }}
.table-wrap {{ width: 100%; max-height: calc(100vh - 12rem); overflow: auto; border: 1px solid #d0d0d0; }}
table {{ width: 100%; min-width: 760px; border-collapse: collapse; }}
th, td {{ padding: .45rem .55rem; text-align: left; vertical-align: top; border-bottom: 1px solid #e2e2e2; overflow-wrap: anywhere; }}
th {{ position: sticky; top: 0; background: #f7f7f7; white-space: nowrap; }}
td:first-child {{ min-width: 20rem; }}
@media (max-width: 700px) {{ main {{ padding: .6rem; }} .table-wrap {{ max-height: calc(100vh - 10rem); }} }}
</style>
<main>
  <h1>{release_id}</h1>
  <p>Plan fingerprint: <code>{plan_fingerprint}</code></p>
  <p id="summary">Loading browser index…</p>
  <div class="controls">
    <label>Search <input id="search" type="search" autofocus></label>
    <label>Status <select id="status"><option value="">all</option></select></label>
  </div>
  <div class="table-wrap"><table>
    <thead><tr><th>path</th><th>format</th><th>status</th><th>reason</th><th>raw</th><th>normalized</th></tr></thead>
    <tbody id="rows"></tbody>
  </table></div>
</main>
<script>
const byId = (id) => document.getElementById(id);
const link = (key, label) => {{
  if (!key) return document.createTextNode('—');
  const anchor = document.createElement('a');
  anchor.href = '/' + key;
  anchor.textContent = label;
  return anchor;
}};
fetch('browse-index.json').then((response) => {{
  if (!response.ok) throw new Error(`HTTP ${{response.status}}`);
  return response.json();
}}).then((index) => {{
  const all = index.board_candidates;
  const statuses = [...new Set(all.map((row) => row.status))].sort();
  for (const status of statuses) {{
    const option = document.createElement('option');
    option.value = status; option.textContent = status; byId('status').append(option);
  }}
  const render = () => {{
    const query = byId('search').value.toLowerCase();
    const status = byId('status').value;
    const rows = all.filter((row) => (!status || row.status === status) &&
      (!query || [row.path, row.root, row.format, row.status, row.reason].join(' ').toLowerCase().includes(query)));
    byId('summary').textContent = `${{rows.length.toLocaleString()}} of ${{all.length.toLocaleString()}} board candidates`;
    const tbody = byId('rows'); tbody.replaceChildren();
    for (const row of rows.slice(0, 1000)) {{
      const tr = document.createElement('tr');
      for (const value of [row.path, row.format || '—', row.status, row.reason || '—']) {{
        const cell = document.createElement('td'); cell.textContent = value; tr.append(cell);
      }}
      for (const [key, label] of [[row.raw_object_key, 'download'], [row.normalized_object_key, 'download']]) {{
        const cell = document.createElement('td'); cell.append(link(key, label)); tr.append(cell);
      }}
      tbody.append(tr);
    }}
  }};
  byId('search').addEventListener('input', render);
  byId('status').addEventListener('change', render);
  render();
}}).catch((error) => {{ byId('summary').textContent = `Failed to load browser index: ${{error.message}}`; }});
</script>
""".encode()


def build_release(
    *,
    spec_path: Path,
    plan_root: Path,
    raw_object_stores: dict[str, Path],
    artifact_roots: dict[str, Path],
    canonical_tables: dict[str, Path],
    output_root: Path,
    workers: int = 4,
) -> ReleaseBuildSummary:
    """Build a verified local release and a minimal same-origin browser index."""

    if not raw_object_stores:
        raise ValueError("at least one raw object store is required")
    validation = validate_release_plan(plan_root)
    if not validation["valid"]:
        raise ValueError("release plan validation failed")
    spec = load_release_spec(spec_path)
    plan = json.loads((plan_root / "success.json").read_text())
    if plan.get("release_id") != spec.release_id:
        raise ValueError("release plan and spec release IDs differ")
    if plan.get("spec_checksum") != _sha256_file(spec_path):
        raise ValueError("release plan was not created from this spec")
    if not plan.get("materialization_ready") or plan.get("unresolved_raw_hashes") != 0:
        raise ValueError("release plan has unresolved raw materialization")

    expected_tables = set(spec.required_tables)
    if set(canonical_tables) != expected_tables:
        raise ValueError("canonical table paths must exactly match release spec required_tables")
    canonical_rows = pq.read_table(plan_root / "canonical_objects.parquet").to_pylist()
    canonical_by_id = {row["table_id"]: row for row in canonical_rows}
    if set(canonical_by_id) != expected_tables:
        raise ValueError("release plan canonical objects do not match the release spec")

    sources: dict[str, dict[str, Any]] = {}
    for table_id in sorted(expected_tables):
        row = canonical_by_id[table_id]
        path = canonical_tables[table_id]
        _add_source(
            sources,
            _path_record(
                digest=row["sha256"],
                object_key=row["object_key"],
                size_bytes=int(row["size_bytes"]),
                source_path=path,
                source_kind=f"canonical_table:{table_id}",
                content_type=row["content_type"],
            ),
        )

    raw_rows = pq.read_table(plan_root / "raw_assets.parquet").to_pylist()
    for row in raw_rows:
        status = row["hash_status"]
        if status not in {"materialized", "accepted_delta"}:
            raise ValueError(f"raw asset is not locally materialized: {row['file_location_id']}")
        store_name = row.get("object_source")
        if not store_name or store_name not in raw_object_stores:
            raise ValueError(f"raw object store mapping missing: {store_name!r}")
        relative = row.get("object_relative_path")
        if not relative:
            raise ValueError("materialized raw asset lacks object relative path")
        _add_source(
            sources,
            _path_record(
                digest=row["content_sha256"],
                object_key=row["object_key"],
                size_bytes=int(row["size_bytes"]),
                source_path=_safe_child(
                    raw_object_stores[store_name], relative, label="raw object relative path"
                ),
                source_kind=store_name,
                content_type="application/octet-stream",
            ),
        )

    normalized_rows = pq.read_table(plan_root / "normalized_objects.parquet").to_pylist()
    for row in normalized_rows:
        digest = row["normalized_sha256"]
        if digest in sources:
            continue
        if row["source_kind"] != "project_artifact":
            raise ValueError(
                "normalized legacy-source object is not present in the materialized raw object set"
            )
        root_id = row["artifact_root_id"]
        if root_id not in artifact_roots:
            raise ValueError(f"normalized artifact root mapping missing: {root_id}")
        _add_source(
            sources,
            _path_record(
                digest=digest,
                object_key=row["object_key"],
                size_bytes=int(row["size_bytes"]),
                source_path=_safe_child(
                    artifact_roots[root_id],
                    row["artifact_relative_path"],
                    label="normalized artifact path",
                ),
                source_kind=f"normalized_artifact:{root_id}",
                content_type="application/octet-stream",
            ),
        )

    plan_artifacts = []
    for name, expected_checksum in sorted(plan["artifact_checksums"].items()):
        path = plan_root / name
        digest = _sha256_file(path)
        if digest != expected_checksum:
            raise ValueError(f"release plan artifact checksum mismatch: {name}")
        plan_artifacts.append(
            {
                "name": name,
                "sha256": digest,
                "size_bytes": path.stat().st_size,
                "object_key": _object_key(digest),
            }
        )
        _add_source(
            sources,
            _path_record(
                digest=digest,
                object_key=_object_key(digest),
                size_bytes=path.stat().st_size,
                source_path=path,
                source_kind=f"release_plan_artifact:{name}",
                content_type="application/vnd.apache.parquet"
                if name.endswith(".parquet")
                else "application/json",
            ),
        )

    object_inventory = [
        {
            "sha256": record["sha256"],
            "object_key": record["object_key"],
            "size_bytes": record["size_bytes"],
            "content_type": record["content_type"],
        }
        for record in (sources[digest] for digest in sorted(sources))
    ]
    build_fingerprint = stable_fingerprint(
        {
            "implementation": RELEASE_BUILD_VERSION,
            "release_plan_fingerprint": plan["plan_fingerprint"],
            "spec_checksum": plan["spec_checksum"],
            "objects": [
                (row["sha256"], row["object_key"], row["size_bytes"]) for row in object_inventory
            ],
            "plan_artifacts": [(row["name"], row["sha256"]) for row in plan_artifacts],
        },
        domain="ecad-corpus.release-build/v1",
    )
    if output_root.exists():
        success_path = output_root / "success.json"
        if not success_path.is_file():
            raise ValueError(f"existing release build lacks success manifest: {output_root}")
        existing = json.loads(success_path.read_text())
        if (
            existing.get("implementation_version") != RELEASE_BUILD_VERSION
            or existing.get("build_fingerprint") != build_fingerprint
        ):
            raise ValueError("existing release build has another input fingerprint")
        return ReleaseBuildSummary(
            output_root,
            existing["objects"],
            existing["object_bytes"],
            existing["browser_entries"],
            build_fingerprint,
        )

    _verify_sources(sources, workers=workers)
    browser_index = _browser_index(
        plan_root=plan_root,
        release_id=spec.release_id,
        plan_fingerprint=plan["plan_fingerprint"],
    )
    browser_html = _browser_html(
        release_id=spec.release_id,
        plan_fingerprint=plan["plan_fingerprint"],
    )
    release_manifest = {
        "schema_version": "ecad-corpus.release-manifest/v1",
        "release_id": spec.release_id,
        "snapshot_id": spec.snapshot_id,
        "normalization_version_id": spec.normalization_version_id,
        "implementation_version": RELEASE_BUILD_VERSION,
        "release_plan_fingerprint": plan["plan_fingerprint"],
        "build_fingerprint": build_fingerprint,
        "spec_checksum": plan["spec_checksum"],
        "object_inventory": {
            "object_key": None,  # Replaced after the deterministic inventory is written.
            "objects": len(object_inventory),
            "bytes": sum(int(row["size_bytes"]) for row in object_inventory),
        },
        "release_plan_artifacts": plan_artifacts,
        "browser": {
            "index_key": f"{spec.publish.release_prefix}/index.html",
            "data_key": f"{spec.publish.release_prefix}/browse-index.json",
            "entries": plan["board_candidates"],
        },
        "publish_target": {
            "provider": spec.publish.provider,
            "bucket": spec.publish.bucket,
            "object_prefix": spec.publish.object_prefix,
            "release_prefix": spec.publish.release_prefix,
            "public_base_url": spec.publish.public_base_url,
        },
    }

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        os.chmod(staging, 0o770)
        public = staging / "public"
        public.mkdir(mode=0o770)
        objects_bytes = _parquet_bytes(object_inventory)
        objects_digest = hashlib.sha256(objects_bytes).hexdigest()
        objects_key = _object_key(objects_digest)
        release_manifest["object_inventory"]["object_key"] = objects_key
        release_manifest_bytes = (
            json.dumps(release_manifest, indent=2, sort_keys=True) + "\n"
        ).encode()
        (staging / "objects.parquet").write_bytes(objects_bytes)
        (staging / "upload_sources.parquet").write_bytes(
            _parquet_bytes([sources[digest] for digest in sorted(sources)])
        )
        (public / "index.html").write_bytes(browser_html)
        (public / "browse-index.json").write_bytes(browser_index)
        (public / "release-manifest.json").write_bytes(release_manifest_bytes)
        artifacts = {
            "objects.parquet": _sha256_file(staging / "objects.parquet"),
            "upload_sources.parquet": _sha256_file(staging / "upload_sources.parquet"),
            "public/index.html": _sha256_file(public / "index.html"),
            "public/browse-index.json": _sha256_file(public / "browse-index.json"),
            "public/release-manifest.json": _sha256_file(public / "release-manifest.json"),
        }
        if artifacts["objects.parquet"] != objects_digest:
            raise AssertionError("objects inventory checksum changed unexpectedly")
        summary = {
            "implementation_version": RELEASE_BUILD_VERSION,
            "release_id": spec.release_id,
            "release_plan_fingerprint": plan["plan_fingerprint"],
            "build_fingerprint": build_fingerprint,
            "spec_checksum": plan["spec_checksum"],
            "objects": len(object_inventory),
            "object_bytes": sum(int(row["size_bytes"]) for row in object_inventory),
            "browser_entries": plan["board_candidates"],
            "public_base_url": spec.publish.public_base_url,
            "artifact_checksums": artifacts,
            "safety": {
                "legacy_source_files_opened": False,
                "legacy_directories_enumerated": False,
                "source_writes": False,
                "uploads_performed": False,
                "all_local_object_sources_sha256_verified": True,
            },
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return ReleaseBuildSummary(
        output_root,
        len(object_inventory),
        sum(int(row["size_bytes"]) for row in object_inventory),
        plan["board_candidates"],
        build_fingerprint,
    )
