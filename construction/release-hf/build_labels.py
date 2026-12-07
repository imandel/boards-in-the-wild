"""Build the release label files from a promoted stage8-paper merge + nominal COCO.

    python build_labels.py <tables_root> <stage8_merge_root> <stage8_public_export_root> <output_root>

Release policy (option 1): COCO and component-level labels (position, box/polygon,
category, reference designator, DNP flag) for every mapping; full geometry (fab /
courtyard / silk / pad polygons, pad attributes) and CAD value/footprint strings only
for mirrored (openly licensed) designs. Labels are nominal design intent: amodal,
DNP-flagged, not visibility-verified. Internal protected-role metadata is dropped.

The COCO files are stage8-paper's public export (ADR 0037, stage8-public-component-labels/v1,
built from the release's authoritative rights-class table) copied verbatim; the Parquet
views are re-shaped from it or filtered from the same merge with the same field rules.

Outputs (under <output_root>/data/labels/):
  coco/public_component_labels{,.development_train,.development_validation,.development_test}.json
  components.parquet             one row per COCO annotation (all labelled mappings)
  open_cad_pads.parquet          pads of open-CAD mappings (board mm + photo px), from the export
  cad_components.parquet         one row per CAD component of each accepted normalized object
  component_geometries.parquet   mirrored designs only (board mm, KiCad board frame)
  pad_attributes.parquet         mirrored designs only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import (  # noqa: E402
    PHOTO_FRAME,
    RELEASE,
    RELEASE_VERSION,
    TABLE_SCHEMA,
    sha256_file,
)

SPLIT = {"development_train": "train", "development_validation": "validation", "development_test": "test"}


def add_metadata(path: Path, name: str, description: str) -> None:
    table = pq.read_table(path)
    meta = {
        b"boards_in_the_wild.release": f"{RELEASE}/{RELEASE_VERSION}".encode(),
        b"boards_in_the_wild.table": name.encode(),
        b"boards_in_the_wild.schema_version": f"{TABLE_SCHEMA}:{name}".encode(),
        b"boards_in_the_wild.description": description.encode(),
        b"boards_in_the_wild.photo_coordinate_frame": PHOTO_FRAME.encode(),
    }
    pq.write_table(table.replace_schema_metadata({**(table.schema.metadata or {}), **meta}), path,
                   compression="zstd")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    parser.add_argument("merge", type=Path)
    parser.add_argument("coco", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print("no-op")
        return
    staging = args.output.with_name(args.output.name + ".partial")
    if staging.exists():
        raise SystemExit(f"remove stale {staging}")
    out = staging / "data" / "labels"
    (out / "coco").mkdir(parents=True)
    con = duckdb.connect()
    con.execute("set threads to 8")
    con.execute("set memory_limit='24GB'")
    T = args.tables / "data"
    con.execute(f"create table maps as select mapping_id, normalized_sha256, normalized_object_id, photo_id, "
                f"cad_distribution_class, split from '{T}/mappings.parquet'")
    con.execute(f"create table objs as select normalized_sha256, distribution_class from '{T}/normalized_objects.parquet'")
    mirrored_sha = "(select normalized_sha256 from objs where distribution_class = 'mirrored')"

    # COCO: the public export, verbatim
    import shutil

    coco_files = {}
    for name in ("public_component_labels.json", "public_component_labels.development_train.json",
                 "public_component_labels.development_validation.json",
                 "public_component_labels.development_test.json"):
        shutil.copy2(args.coco / name, out / "coco" / name)
        coco_files[name] = sha256_file(out / "coco" / name)
    coco = json.loads((out / "coco" / "public_component_labels.json").read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i for i in coco["images"]}
    rows = []
    for a in coco["annotations"]:
        im = images[a["image_id"]]
        rows.append({
            "mapping_id": im["relation_id"], "photo_id": im["photo_file_location_id"],
            "coco_image_id": a["image_id"], "coco_annotation_id": a["id"],
            "component_id": a["component_id"], "reference": a.get("reference"),
            "category": cats[a["category_id"]], "cad_dnp": a.get("cad_dnp"),
            "bbox_photo_xywh": a["bbox"], "polygon_photo": a["segmentation"][0] if a.get("segmentation") else None,
            "position_photo_xy": a.get("position_xy"), "area_px2": a.get("area"),
            "split": SPLIT.get(im["development_split"], im["development_split"]),
            "cad_rights_class": im["geometry_rights_class"],
        })
    pq.write_table(pa.Table.from_pylist(rows), out / "components.parquet", compression="zstd")
    add_metadata(out / "components.parquet", "labels/components",
                 "One row per public COCO annotation: nominal design-intent component region projected into "
                 "the photo (amodal, DNP flagged, not visibility-verified), photo pixels.")
    pads = pq.read_table(args.coco / "open_cad_pads.parquet")
    pq.write_table(pads, out / "open_cad_pads.parquet", compression="zstd")
    add_metadata(out / "open_cad_pads.parquet", "labels/open_cad_pads",
                 "Pads of open-CAD mappings (board mm and photo px) with the source CAD license expressions.")
    open_images = {i["relation_id"] for i in coco["images"] if i["geometry_rights_class"] == "open_cad"}
    map_class = dict(con.execute("select mapping_id, cad_distribution_class from maps").fetchall())
    mismatched = [rid for rid, i in ((i["relation_id"], i) for i in coco["images"])
                  if (map_class.get(rid) == "mirrored") != (i["geometry_rights_class"] == "open_cad")]
    if mismatched or not set(pads.column("relation_id").to_pylist()) <= open_images:
        raise SystemExit(f"public export disagrees with the release rights class: {mismatched[:5]}")

    # cad_components.parquet: value/footprint only for mirrored designs
    con.execute(f"""
        copy (
          select c.component_id, c.normalized_sha256, c.reference, c.side, c.x_mm, c.y_mm, c.rotation_deg,
                 c.cad_expected_population, (c.cad_expected_population <> 'expected_present') cad_dnp,
                 c.population_evidence_type, c.category_name, c.category_status, c.source_format,
                 case when c.normalized_sha256 in {mirrored_sha} then c.value end "value",
                 case when c.normalized_sha256 in {mirrored_sha} then c.footprint end "footprint",
                 case when c.normalized_sha256 in {mirrored_sha} then 'mirrored' else 'reference_only' end
                   cad_distribution_class
          from '{args.merge}/components.parquet' c
          where c.normalized_sha256 in (select normalized_sha256 from maps)
          order by c.normalized_sha256, c.component_id
        ) to '{out}/cad_components.parquet' (format parquet, compression zstd)
    """)
    add_metadata(out / "cad_components.parquet", "labels/cad_components",
                 "CAD components of each accepted normalized object (board mm, KiCad board frame). "
                 "Value and footprint strings only for mirrored designs.")

    # full geometry: mirrored only
    con.execute(f"""
        copy (select * from '{args.merge}/component_geometries.parquet'
              where normalized_sha256 in {mirrored_sha}
                and normalized_sha256 in (select normalized_sha256 from maps)
              order by normalized_sha256, geometry_id)
        to '{out}/component_geometries.parquet' (format parquet, compression zstd)
    """)
    add_metadata(out / "component_geometries.parquet", "labels/component_geometries",
                 "Full component geometry (fab, courtyard, silk, pad polygons) in absolute KiCad board "
                 "millimetres, mirrored designs only; follows the source design's license.")
    con.execute(f"""
        copy (select * from '{args.merge}/pad_attributes.parquet'
              where normalized_sha256 in {mirrored_sha}
                and normalized_sha256 in (select normalized_sha256 from maps)
              order by normalized_sha256, geometry_id)
        to '{out}/pad_attributes.parquet' (format parquet, compression zstd)
    """)
    add_metadata(out / "pad_attributes.parquet", "labels/pad_attributes",
                 "Pad attributes (type, shape, copper layers, drill) by geometry_id, mirrored designs only.")

    counts = {
        "components": pq.ParquetFile(out / "components.parquet").metadata.num_rows,
        "cad_components": pq.ParquetFile(out / "cad_components.parquet").metadata.num_rows,
        "component_geometries_mirrored": pq.ParquetFile(out / "component_geometries.parquet").metadata.num_rows,
        "pad_attributes_mirrored": pq.ParquetFile(out / "pad_attributes.parquet").metadata.num_rows,
        "coco_sha256": coco_files,
        "coco_images": len(coco["images"]),
        "coco_annotations": len(coco["annotations"]),
        "open_cad_pads": pads.num_rows,
    }
    receipts = {
        "merge_success_sha256": sha256_file(args.merge / "success.json"),
        "public_export_success_sha256": sha256_file(args.coco / "success.json"),
        "tables_success_sha256": sha256_file(args.tables / "success.json"),
        "open_cad_pads_sha256": sha256_file(args.coco / "open_cad_pads.parquet"),
        "components_sha256": sha256_file(args.merge / "components.parquet"),
        "component_geometries_sha256": sha256_file(args.merge / "component_geometries.parquet"),
        "pad_attributes_sha256": sha256_file(args.merge / "pad_attributes.parquet"),
    }
    (staging / "labels_manifest.json").write_text(json.dumps({"counts": counts, "inputs": receipts}, indent=1) + "\n")
    (staging / "success.json").write_text(json.dumps({
        "schema_version": "release-hf-v1-labels/v1",
        "labels_manifest_sha256": sha256_file(staging / "labels_manifest.json"),
    }, indent=1) + "\n")
    staging.rename(args.output)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
