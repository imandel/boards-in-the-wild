"""Assemble the Hugging Face upload folders.

    python assemble_upload.py mirror <tables_root> <mirror_staging> <mirror_upload_root>
    python assemble_upload.py tables <tables_root> <mirror_upload_root> <upload_root> [--labels-status TEXT]

``mirror``: hard-links exactly the files listed in data/mirror_files.parquet from the
SHA-256-verified content-addressed staging (same filesystem), checking sizes; resumable.
Done once per mirror set (the slow, metadata-heavy step).

``tables``: copies data/ and manifest.json, renders README.md (data card) and LICENSE.md,
and writes checksums.sha256 over the table files plus one line per mirror file (the mirror
files are content-addressed and were hash-verified when staged, so their line is taken
from the table rather than re-hashing 21 GB).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def human(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def photo_url_coverage_images(data: Path) -> str:
    photos = pq.read_table(data / "photos.parquet", columns=[
        "sha256", "in_accepted_mapping", "url_check"]).to_pylist()
    images = {}
    for p in photos:
        if p["in_accepted_mapping"]:
            images[p["sha256"]] = images.get(p["sha256"], False) or p["url_check"] == "sha256_match"
    return (f"{sum(images.values()):,} of {len(images):,} distinct images have at least one photo location "
            "with a verified direct URL")


def photo_url_coverage(data: Path) -> tuple[str, list[dict]]:
    photos = pq.read_table(data / "photos.parquet", columns=[
        "photo_id", "source_id", "in_accepted_mapping", "direct_url", "url_check", "page_url"]).to_pylist()
    sources = {r["source_id"]: r["source_name"] for r in pq.read_table(data / "sources.parquet").to_pylist()}
    by = Counter()
    rows = []
    for p in photos:
        if not p["in_accepted_mapping"]:
            continue
        if p["direct_url"] and p["url_check"] == "sha256_match":
            bucket = "verified_direct_url"
        elif p["direct_url"]:
            bucket = "direct_url_unverified"
        elif p["url_check"] == "derived_from_document":
            bucket = "derived_from_document"
        elif p["page_url"]:
            bucket = "page_or_repo_url_only"
        else:
            bucket = "nothing"
        by[bucket] += 1
        rows.append({"source": sources.get(p["source_id"], p["source_id"]), "bucket": bucket})
    total = sum(by.values())
    text = ", ".join(f"{k.replace('_', ' ')} {v}/{total}" for k, v in sorted(by.items()))
    return text, rows


def assemble_mirror(tables: Path, staging_root: Path, out: Path) -> None:
    if (out / "success.json").is_file():
        print("no-op")
        return
    partial = out.with_name(out.name + ".partial")
    partial.mkdir(parents=True, exist_ok=True)
    mirror = pq.read_table(tables / "data" / "mirror_files.parquet",
                           columns=["mirror_path", "kind", "content_sha256", "size_bytes"]).to_pylist()
    kinds = Counter()
    for i, row in enumerate(mirror, 1):
        sha = row["content_sha256"]
        source = staging_root / ("raw" if row["kind"] == "raw" else "normalized") / sha[:2] / sha
        target = partial / row["mirror_path"]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
        if target.stat().st_size != row["size_bytes"]:
            raise SystemExit(f"size mismatch {target}")
        kinds[row["kind"]] += 1
        if i % 2000 == 0:
            print(f"{i}/{len(mirror)}", flush=True)
    (partial / "success.json").write_text(json.dumps({
        "schema_version": "release-hf-v1-upload-mirror/v1",
        "mirror_files_sha256": sha256_file(tables / "data" / "mirror_files.parquet"),
        "staging_success_sha256": sha256_file(staging_root / "success.json"),
        "files": dict(kinds),
    }, indent=1) + "\n")
    partial.rename(out)
    print(f"mirror assembled: {dict(kinds)}")


def source_and_photo_counts(data: Path) -> dict:
    records = pq.read_table(data / "source_records.parquet", columns=["project_group_ids"]).to_pylist()
    photos = pq.read_table(data / "photos.parquet", columns=["sha256", "in_accepted_mapping"]).to_pylist()
    scope = sum(bool(r["project_group_ids"]) for r in records)
    return {
        "source_records_scope": f"{scope:,}",
        "source_records_photo_only": f"{len(records) - scope:,}",
        "photos_distinct": f"{len({p['sha256'] for p in photos}):,}",
        "accepted_photos_distinct": f"{len({p['sha256'] for p in photos if p['in_accepted_mapping']}):,}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["mirror", "tables"])
    parser.add_argument("tables", type=Path)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("upload", type=Path)
    parser.add_argument("--labels-status", default=None)
    parser.add_argument("--evaluation-note", default="",
                        help="appended to the Evaluation section (e.g. when the release set is not the evaluated set)")
    parser.add_argument("--precision-text", default="587/600 strictly valid")
    parser.add_argument("--evaluation-headline", default="", help="markdown placed first in the Evaluation section")
    parser.add_argument("--labels", type=Path, default=None, help="promoted build_labels output")
    parser.add_argument("--extra", type=Path, action="append", default=[],
                        help="promoted output whose data/ subtree is added (e.g. build_eval_v3)")
    parser.add_argument("--families-text", default=(
        "two mappings share a family when they share a project group, source record, photo file "
        "location, photo bytes (SHA-256), normalized CAD bytes or raw CAD bytes, or, where the seed "
        "plan recorded one, the same 768-px visual content hash (re-encoded near-duplicate photos "
        "are otherwise not merged)."))
    args = parser.parse_args()
    if args.mode == "mirror":
        assemble_mirror(args.tables, args.mirror, args.upload)
        return
    if not (args.tables / "success.json").is_file() or not (args.mirror / "success.json").is_file():
        raise SystemExit("tables and mirror upload folder must be promoted (success.json)")
    if (args.upload / "success.json").is_file():
        print("no-op")
        return
    staging = args.upload.with_name(args.upload.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    shutil.copytree(args.tables / "data", staging / "data")
    shutil.copy2(args.tables / "manifest.json", staging / "manifest.json")
    manifest = json.loads((staging / "manifest.json").read_text())
    if args.labels is not None:
        if not (args.labels / "success.json").is_file():
            raise SystemExit("labels output is not promoted")
        shutil.copytree(args.labels / "data" / "labels", staging / "data" / "labels")
        labels_manifest = json.loads((args.labels / "labels_manifest.json").read_text())
        manifest["labels"] = labels_manifest
        descriptions = {
            "labels/components": "one row per public COCO annotation (component region in photo px; refdes, category, DNP)",
            "labels/open_cad_pads": "pads of mirrored-CAD mappings in board mm and photo px, with source license",
            "labels/cad_components": "CAD components (board-mm placement, refdes, category, DNP) of accepted objects; value/footprint for mirrored only",
            "labels/component_geometries": "fab/courtyard/silk/pad polygons in board mm, mirrored designs only (source license)",
            "labels/pad_attributes": "pad type/shape/copper layers/drill, mirrored designs only (source license)",
        }
        for path in sorted((staging / "data" / "labels").glob("*.parquet")):
            name = f"labels/{path.stem}"
            manifest["tables"][name] = {
                "path": f"data/labels/{path.name}", "rows": pq.ParquetFile(path).metadata.num_rows,
                "columns": pq.read_schema(path).names, "description": descriptions.get(name, ""),
                "schema_version": f"boards-in-the-wild.table/v1:{name}",
            }
        for path in sorted((staging / "data" / "labels" / "coco").glob("*.json")):
            manifest["tables"][f"labels/coco/{path.stem}"] = {
                "path": f"data/labels/coco/{path.name}", "rows": None, "columns": None,
                "description": "COCO (public export stage8-public-component-labels/v1): link-only images, "
                               "component annotations, board/render/photo matrices",
                "schema_version": "stage8-public-component-labels/v1",
            }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    for extra in args.extra:
        if not (extra / "success.json").is_file():
            raise SystemExit(f"extra output is not promoted: {extra}")
        for path in sorted((extra / "data").rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(extra / "data")
            target = staging / "data" / rel
            if target.exists():
                raise SystemExit(f"extra would overwrite {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            name = rel.with_suffix("").as_posix()
            if path.suffix == ".parquet":
                meta = pq.read_schema(target).metadata or {}
                manifest["tables"][name] = {
                    "path": f"data/{rel.as_posix()}", "rows": pq.ParquetFile(target).metadata.num_rows,
                    "columns": pq.read_schema(target).names,
                    "description": meta.get(b"boards_in_the_wild.description", b"").decode(),
                    "schema_version": meta.get(b"boards_in_the_wild.schema_version", b"").decode(),
                }
            else:
                manifest["tables"][name] = {"path": f"data/{rel.as_posix()}", "rows": None, "columns": None,
                                            "description": "summary", "schema_version": None}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    counts = manifest["counts"]
    mirror_meta = json.loads((args.mirror / "success.json").read_text())
    if mirror_meta["mirror_files_sha256"] != sha256_file(staging / "data" / "mirror_files.parquet"):
        raise SystemExit("mirror upload folder was assembled for a different mirror_files table")
    mirror = pq.read_table(staging / "data" / "mirror_files.parquet",
                           columns=["mirror_path", "kind", "content_sha256"]).to_pylist()
    kinds = Counter(row["kind"] for row in mirror)
    if args.labels_status is None:
        if args.labels is None:
            args.labels_status = ("Component labels (COCO for all mappings; component-level fields for "
                                  "reference-only designs and full geometry for mirrored designs) are being "
                                  "added in an update to this release.")
        else:
            lc = manifest["labels"]["counts"]
            maps_tbl = pq.read_table(staging / "data" / "mappings.parquet", columns=["board_to_photo_matrix"])
            untransformed = sum(v is None for v in maps_tbl.column("board_to_photo_matrix").to_pylist())
            args.labels_status = (
                "Labels are in `data/labels/`: the public COCO export (`coco/public_component_labels*.json`, "
                f"stage8-public-component-labels/v1; {lc['coco_images']:,} mappings with a validated board "
                f"transform, {lc['coco_annotations']:,} component annotations, link-only images) and Parquet "
                "views of it (`components.parquet`), CAD component placement for every accepted object "
                "(`cad_components.parquet`), and — for mirrored designs only, under the source license — pad "
                "polygons (`open_cad_pads.parquet`), full fab/courtyard/silk/pad geometry "
                "(`component_geometries.parquet`) and pad attributes (`pad_attributes.parquet`). "
                f"The {untransformed:,} mappings without a validated board transform carry the render→photo "
                "homography only and no labels.")
    coverage_text, _ = photo_url_coverage(staging / "data")
    table_rows = "\n".join(
        f"| `{info['path']}` | {info['rows']:,} | {info['description']} |" if info["rows"] is not None else
        f"| `{info['path']}` | | {info['description']} |"
        for name, info in sorted(manifest["tables"].items())
    )
    split_f = counts["split_families"]
    split_m = counts["split_mappings"]
    fill = {
        "version": manifest["version"],
        "accepted_set_id": manifest["accepted_set_id"],
        **{k: (f"{v:,}" if isinstance(v, int) else v) for k, v in counts.items()},
        "source_records": f"{manifest['tables']['source_records']['rows']:,}",
        "normalized_objects_reference_only": f"{counts['normalized_objects'] - counts['normalized_objects_mirrored']:,}",
        "mappings_reference_cad": f"{counts['mappings'] - counts['mappings_mirrored_cad']:,}",
        "mirrored_unique_raw_bytes_h": human(counts["mirrored_unique_raw_bytes"]),
        "split_families": f"{split_f['train']:,} / {split_f['validation']:,} / {split_f['test']:,}",
        "split_mappings": f"{split_m['train']:,} / {split_m['validation']:,} / {split_m['test']:,}",
        "reference_reasons": "; ".join(
            f"{k.replace('_', ' ')} {v:,}" for k, v in sorted(counts["reference_reasons"].items())),
        "table_rows": table_rows,
        "mirror_raw_files": f"{kinds['raw']:,}",
        "mirror_normalized_files": f"{kinds['normalized_kicad']:,}",
        "photo_url_coverage": coverage_text,
        "photo_url_coverage_images": photo_url_coverage_images(staging / "data"),
        "labels_status": args.labels_status,
        "eval_frame": f"{manifest['tables']['evaluation/precision_sampling_frame']['rows']:,}",
        "split_rule_id": ", ".join(sorted({r["split_rule_id"] for r in pq.read_table(
            staging / "data" / "splits.parquet", columns=["split_rule_id"]).to_pylist()})),
        "families_text": args.families_text,
        "evaluation_note": args.evaluation_note,
        "precision_text": args.precision_text,
        "evaluation_headline": ("\n" + args.evaluation_headline + "\n") if args.evaluation_headline else "",
        **source_and_photo_counts(staging / "data"),
    }
    card = (HERE / "card_template.md").read_text()
    (staging / "README.md").write_text(card.format(**fill))
    (staging / "LICENSE.md").write_text((HERE / "license_template.md").read_text())

    lines = []
    for path in sorted(staging.rglob("*")):
        if path.is_file() and path.name not in ("checksums.sha256", "success.json"):
            lines.append(f"{sha256_file(path)}  {path.relative_to(staging).as_posix()}")
    lines += [f"{row['content_sha256']}  {row['mirror_path']}" for row in mirror]
    lines.sort(key=lambda line: line.split("  ", 1)[1])
    (staging / "checksums.sha256").write_text("\n".join(lines) + "\n")
    (staging / "success.json").write_text(json.dumps({
        "schema_version": "release-hf-v1-upload/v1",
        "tables_success_sha256": sha256_file(args.tables / "success.json"),
        "mirror_upload_success_sha256": sha256_file(args.mirror / "success.json"),
        "files": len(lines) + 1,
        "mirror_files": dict(kinds),
        "photo_url_coverage": coverage_text,
    }, indent=1) + "\n")
    staging.rename(args.upload)
    print(f"assembled {args.upload}: {len(lines)} files; mirror {dict(kinds)}; photos {coverage_text}")


if __name__ == "__main__":
    main()
