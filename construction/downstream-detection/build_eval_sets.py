#!/usr/bin/env python3
"""Freeze the evaluation sets (photo lists + separate truth files).

Sets:
- `primary_T`: train36 (freeze development-train-headon36-6398f20056c3) + vendor11 (freeze
  development-train-vendor11-f58f50ddd65e): every annotation of every exhaustive photo is a
  positive; `occluded_ignore` CAD-hint boxes (train36 cad_hints.parquet) are ignore regions.
- `anchors_devtest`: bombolini_test_anchor_truth_v1 visible anchors (targeted, recall only).
- `val12_smoke`: consumed development-validation evaluation_inputs.json (smoke check only).
- `fpic_test`: FPIC boards with split bucket 80..94; ignore = dropped TP/unvalidated instances.

Photos come from the content-addressed staged copy (paper-downstream-photos-v1) by SHA-256,
except FPIC (external dataset). Inputs are the exact staged copies of the freezes, bound by
SHA-256 below; the output namespace records every input hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

RUNS = Path("/data/ecad-corpus-runs")
PHOTOS = RUNS / "paper-downstream-photos-v1"
EXPECTED = {
    "train36_freeze/decisions.json": "6398f20056c3930c60b882e5b8802f85f371ee6a69065d607c7896bff53dd5dc",
    "train36_freeze/success.json": "9abb66517c01c2a350d9555f9ca4a8b86cac5917dc5a0686d7dc00ff563de64f",
    "headon40_artifact/cad_hints.parquet": None,
    "headon40_artifact/photos.parquet": None,
    "headon40_artifact/success.json": "ddabdb13eab0d68635661774937064599f6c8b8bdbd7eacb36ec2a555927754a",
    "vendor11_freeze/decisions.json": "f58f50ddd65e95ccfb7cd7dc26be53615a0a7ce4def035ddf315b45838e10f92",
    "vendor11_freeze/photos.json": "5162481dae375e55715e84099a545182692d4e3d1f80bde2c76c57ee8f8b4b9c",
    "vendor11_freeze/success.json": "38593680880e50478d609fc53b545497371ee5d3a3e2c6c28328dc12abdbf008",
    "anchor/anchor_truth.parquet": None,
    "anchor/success.json": "bcc24da797d4eefa0a7d0f18597e6fba8008bbc86ba45b8c9319fb6dbb6ca138",
    "val12/evaluation_inputs.json": "733ba738c234f6251c8114c76fd602c42dc379437bb2764b1893c6f08522ff81",
    "fpic/sources.jsonl": "0dabe9daecc3bb9ae55888b4e8c2425418e4b38069480801159f7c6920f066b3",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def staged_photo(index: dict, sha: str) -> str:
    return str(PHOTOS / index[sha])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True, help="dir with the staged freezes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o007)
    hashes = {}
    for name, expected in EXPECTED.items():
        actual = sha256(args.inputs / name)
        if expected is not None and actual != expected:
            raise SystemExit(f"input checksum mismatch {name}")
        hashes[name] = actual
    # success receipts bind the parquet tables that have no pinned hash above
    head = json.loads((args.inputs / "headon40_artifact/success.json").read_text())
    for name in ("cad_hints.parquet", "photos.parquet"):
        if head["outputs"][name] != hashes[f"headon40_artifact/{name}"]:
            raise SystemExit(f"headon40 {name} not bound by its receipt")
    anchor_success = json.loads((args.inputs / "anchor/success.json").read_text())
    if anchor_success["outputs"]["anchor_truth.parquet"] != hashes["anchor/anchor_truth.parquet"]:
        raise SystemExit("anchor truth not bound by its receipt")
    manifest = pq.read_table(PHOTOS / "manifest.parquet").to_pylist()
    index = {r["photo_sha256"]: r["staged_relative_path"] for r in manifest if r["status"] == "staged"}

    sets: dict[str, dict] = {}

    # primary T
    photos36 = {r["photo_id"]: r for r in pq.read_table(args.inputs / "headon40_artifact/photos.parquet").to_pylist()}
    hints36 = {r["hint_id"]: r for r in pq.read_table(args.inputs / "headon40_artifact/cad_hints.parquet").to_pylist()}
    photosv = {r["photo_id"]: r for r in json.loads((args.inputs / "vendor11_freeze/photos.json").read_text())["records"]}
    photos, truths, ignores = [], [], []
    for part, decisions_name, photo_rows in (
        ("train36", "train36_freeze/decisions.json", photos36),
        ("vendor11", "vendor11_freeze/decisions.json", photosv),
    ):
        state = json.loads((args.inputs / decisions_name).read_text())["photos"]
        for photo_id in sorted(state):
            decision = state[photo_id]
            if decision["status"] != "exhaustive":
                continue
            photo = photo_rows[photo_id]
            photos.append(
                {
                    "photo_id": photo_id,
                    "part": part,
                    "relation_id": photo["relation_id"],
                    "family_id": photo["leakage_family_id"],
                    "path": staged_photo(index, photo["photo_sha256"]),
                    "sha256": photo["photo_sha256"],
                    "width": int(photo["photo_width"]),
                    "height": int(photo["photo_height"]),
                }
            )
            for annotation in decision["annotations"]:
                hint = hints36.get(annotation["source_hint_id"] or "", {}) if part == "train36" else {}
                reference = str(hint.get("reference") or "")
                prefix = "".join(ch for ch in reference.upper().split("_")[0] if ch.isalpha())
                truths.append(
                    {
                        "photo_id": photo_id,
                        "annotation_id": annotation["annotation_id"],
                        "bbox_xywh": [float(v) for v in annotation["bbox_xywh"]],
                        "geometry_status": annotation["geometry_status"],
                        "reference_prefix": prefix if part == "train36" and reference else None,
                    }
                )
            for hint_id, outcome in sorted(decision["candidate_decisions"].items()):
                if outcome["outcome"] == "occluded_ignore":
                    ignores.append(
                        {"photo_id": photo_id, "bbox_xywh": [float(v) for v in hints36[hint_id]["bbox_xywh"]]}
                    )
    sets["primary_T"] = {"photos": photos, "truths": truths, "ignores": ignores}

    # anchors (targeted, recall only)
    anchors = pq.read_table(args.inputs / "anchor/anchor_truth.parquet").to_pylist()
    sr = {
        r["photo_sha256"]: r
        for r in pq.read_table(RUNS / "stage8-paper-full-b-v1-inputs/source_reads.parquet").to_pylist()
    }
    visible = [a for a in anchors if a["review_outcome"] in {"visible_present_correct", "visible_present_adjusted"}]
    aphotos = {}
    for a in anchors:
        read = sr[a["photo_sha256"]]
        if int(read["photo_exif_orientation"]) not in (0, 1):
            raise SystemExit("anchor photo with EXIF rotation; frame check required")
        aphotos[a["photo_sha256"]] = {
            "photo_id": "anchor_" + a["photo_sha256"][:24],
            "relation_id": a["relation_id"],
            "family_id": a["leakage_family_id"],
            "path": staged_photo(index, a["photo_sha256"]),
            "sha256": a["photo_sha256"],
            "width": int(read["photo_width"]),
            "height": int(read["photo_height"]),
        }
    sets["anchors_devtest"] = {
        "photos": sorted(aphotos.values(), key=lambda r: r["photo_id"]),
        "truths": [
            {
                "photo_id": "anchor_" + a["photo_sha256"][:24],
                "annotation_id": a["anchor_truth_id"],
                "bbox_xywh": [float(v) for v in a["reviewed_source_bbox_xywh"]],
                "geometry_status": a["review_outcome"],
                "reference_prefix": a["reference_prefix"],
            }
            for a in sorted(visible, key=lambda r: r["anchor_truth_id"])
        ],
        "ignores": [],
        "targeted_recall_only": True,
    }

    # val12 smoke
    ev = json.loads((args.inputs / "val12/evaluation_inputs.json").read_text())
    sets["val12_smoke"] = {
        "photos": [
            {
                "photo_id": p["photo_id"],
                "relation_id": p["relation_id"],
                "family_id": p["leakage_family_id"],
                "path": staged_photo(index, p["photo_sha256"]),
                "sha256": p["photo_sha256"],
                "width": int(p["width"]),
                "height": int(p["height"]),
            }
            for p in ev["photos"]
        ],
        "truths": [
            {"photo_id": t["photo_id"], "annotation_id": t["annotation_id"], "bbox_xywh": t["bbox_xywh"],
             "geometry_status": t["geometry_status"], "reference_prefix": None}
            for t in ev["truths"]
        ],
        "ignores": [{"photo_id": r["photo_id"], "bbox_xywh": r["bbox_xywh"]} for r in ev["ignore_regions"]],
    }

    # FPIC test
    fpic = [json.loads(line) for line in (args.inputs / "fpic/sources.jsonl").read_text().splitlines() if line.strip()]
    fpic = [r for r in fpic if r["split"] == "test"]
    sets["fpic_test"] = {
        "photos": [
            {"photo_id": r["image_id"], "family_id": r["family_id"], "path": r["path"], "sha256": r["sha256"],
             "width": r["width"], "height": r["height"]}
            for r in fpic
        ],
        "truths": [
            {"photo_id": r["image_id"], "annotation_id": f"{r['image_id']}#{i}", "bbox_xywh": b,
             "geometry_status": "fpic_polygon_bbox", "reference_prefix": None}
            for r in fpic for i, b in enumerate(r["boxes"])
        ],
        "ignores": [{"photo_id": r["image_id"], "bbox_xywh": b} for r in fpic for b in r["ignore_boxes"]],
    }

    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"schema_version": "paper-downstream-eval-sets/v1", "input_sha256": hashes, "sets": {}}
    for name, content in sets.items():
        for photo in content["photos"]:
            if not Path(photo["path"]).is_file():
                raise SystemExit(f"missing photo {photo['photo_id']}")
        photo_list = {"set": name, "photos": [
            {k: p[k] for k in ("photo_id", "path", "sha256", "width", "height")} for p in content["photos"]
        ]}
        (args.output / f"{name}.photos.json").write_text(json.dumps(photo_list, indent=1, sort_keys=True) + "\n")
        (args.output / f"{name}.truth.json").write_text(json.dumps({"set": name, **content}, indent=1, sort_keys=True) + "\n")
        summary["sets"][name] = {
            "photos": len(content["photos"]),
            "families": len({p.get("family_id") for p in content["photos"]}),
            "truths": len(content["truths"]),
            "ignores": len(content["ignores"]),
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    outputs = {p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.name != "success.json"}
    (args.output / "success.json").write_text(json.dumps({"schema_version": "paper-downstream-eval-sets/v1-success", "outputs": outputs}, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["sets"], indent=2))


if __name__ == "__main__":
    main()
