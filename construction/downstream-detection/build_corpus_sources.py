#!/usr/bin/env python3
"""Corpus nominal COCO -> one-class box sources for arms B/C.

Filtering and splitting rules:
- family split `stage8-development-split/v1` over seed_plan_v2 leakage families; keep only
  `development_train` families; remove every evaluation family (primary T, val12, anchors,
  read from the frozen eval-set truth files) and every photo whose SHA-256 is an evaluation photo;
- drop category `board_hardware` and any other single-copper-terminal annotation (the export
  files TP-designated single pads under FPIC `TP`), drop `attributes.cad_dnp`; every other
  category -> `component`;
- clip to the image; drop boxes under 1 px on a side;
- one training image per unique photo SHA-256 (annotations of mappings sharing it are united);
- drop images with zero kept boxes;
- C = B families with sha256("paper-downstream-c25/v1:"+family) % 100 < 25.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

RUNS = Path("/data/ecad-corpus-runs")
SEED_PLAN = RUNS / "release-hf-v1-inputs/seed_plan_v2"
PHOTOS = RUNS / "paper-downstream-photos-v1"
EVALSETS = RUNS / "paper-downstream-evalsets-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def development_split(family: str) -> str:
    bucket = int(hashlib.sha256(("stage8-development-split/v1:" + family).encode()).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "development_train"
    if bucket < 90:
        return "development_validation"
    return "development_test"


def in_c25(family: str) -> bool:
    return int(hashlib.sha256(("paper-downstream-c25/v1:" + family).encode()).hexdigest()[:8], 16) % 100 < 25


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-dir", type=Path, required=True)
    parser.add_argument("--coco-success-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o007)
    if sha256(args.coco_dir / "success.json") != args.coco_success_sha256:
        raise SystemExit("COCO receipt mismatch")
    receipt = json.loads((args.coco_dir / "success.json").read_text())
    coco_path = args.coco_dir / "nominal_design_intent_coco.json"
    if sha256(coco_path) != receipt["outputs"]["nominal_design_intent_coco.json"]:
        raise SystemExit("COCO json drift")
    coco = json.loads(coco_path.read_text())

    relation_family = {
        r["relation_id"]: r["leakage_family_id"]
        for r in pq.read_table(SEED_PLAN / "family_evidence.parquet").to_pylist()
    }
    evalsets_success = sha256(EVALSETS / "success.json")
    eval_families, eval_shas = set(), set()
    for name in ("primary_T", "val12_smoke", "anchors_devtest"):
        content = json.loads((EVALSETS / f"{name}.truth.json").read_text())
        eval_families |= {p["family_id"] for p in content["photos"]}
        eval_shas |= {p["sha256"] for p in content["photos"]}
    staged = {
        r["photo_sha256"]: r["staged_relative_path"]
        for r in pq.read_table(PHOTOS / "manifest.parquet").to_pylist()
        if r["status"] == "staged"
    }
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    reasons: Counter[str] = Counter()
    kept_categories: Counter[str] = Counter()
    image_ok: dict[int, dict] = {}
    ineligible_shas: set[str] = set()
    for image in coco["images"]:
        family = relation_family.get(image["relation_id"])
        if family is None:
            raise SystemExit(f"relation without family {image['relation_id']}")
        if image.get("leakage_family_id") not in (None, family):
            raise SystemExit("COCO family differs from seed_plan_v2")
        split = development_split(family)
        if image.get("development_split") not in (None, split):
            raise SystemExit("COCO development_split differs from stage8-development-split/v1")
        if split != "development_train":
            reasons[f"image_not_train_split:{split}"] += 1
            ineligible_shas.add(image["photo_sha256"])
            continue
        if family in eval_families:
            reasons["image_evaluation_family"] += 1
            ineligible_shas.add(image["photo_sha256"])
            continue
        if image["photo_sha256"] in eval_shas:
            reasons["image_evaluation_photo_sha"] += 1
            ineligible_shas.add(image["photo_sha256"])
            continue
        if image["photo_sha256"] not in staged:
            reasons["image_photo_not_staged"] += 1
            ineligible_shas.add(image["photo_sha256"])
            continue
        image_ok[image["id"]] = {**image, "family_id": family}
    # Photo-level closure: identical photo bytes can sit at several file locations in different
    # leakage families (17 such SHAs in this export, some straddling train/test). A photo is
    # used only if every mapping that shows it is eligible; its family is the smallest id.
    for image_id in [k for k, v in image_ok.items() if v["photo_sha256"] in ineligible_shas]:
        reasons["image_photo_shared_with_ineligible_mapping"] += 1
        del image_ok[image_id]
    photo_family: dict[str, str] = {}
    for image in image_ok.values():
        sha = image["photo_sha256"]
        photo_family[sha] = min(photo_family.get(sha, image["family_id"]), image["family_id"])
    for image in image_ok.values():
        if image["family_id"] != photo_family[image["photo_sha256"]]:
            reasons["image_photo_family_merged"] += 1
        image["family_id"] = photo_family[image["photo_sha256"]]
    boxes_by_image: dict[int, list[list[float]]] = defaultdict(list)
    for annotation in coco["annotations"]:
        image = image_ok.get(annotation["image_id"])
        if image is None:
            continue
        name = categories[annotation["category_id"]]
        if name == "board_hardware":
            reasons["annotation_board_hardware"] += 1
            continue
        if int(annotation["attributes"]["terminals"]) == 1:
            # One copper terminal is treated as board hardware. The export files
            # single-terminal TP-designated pads under FPIC `TP`; they are dropped like FPIC TP.
            reasons[f"annotation_single_terminal:{name}"] += 1
            continue
        if annotation["attributes"]["cad_dnp"]:
            reasons["annotation_cad_dnp"] += 1
            continue
        x, y, w, h = (float(v) for v in annotation["bbox"])
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(image["width"]), x + w), min(float(image["height"]), y + h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            reasons["annotation_under_1px"] += 1
            continue
        boxes_by_image[annotation["image_id"]].append([x1, y1, x2 - x1, y2 - y1])
        kept_categories[name] += 1
    by_photo: dict[str, dict] = {}
    for image_id, image in sorted(image_ok.items()):
        boxes = boxes_by_image.get(image_id, [])
        sha = image["photo_sha256"]
        row = by_photo.setdefault(
            sha,
            {
                "image_id": f"corpus/{sha}",
                "source": "corpus",
                "path": str(PHOTOS / staged[sha]),
                "sha256": sha,
                "width": int(image["width"]),
                "height": int(image["height"]),
                "family_id": image["family_id"],
                "split": "train",
                "relations": [],
                "boxes": [],
            },
        )
        if row["family_id"] != image["family_id"] or (row["width"], row["height"]) != (
            int(image["width"]),
            int(image["height"]),
        ):
            raise SystemExit(f"photo shared across families or frames: {sha}")
        row["relations"].append(image["relation_id"])
        row["boxes"].extend(boxes)
    rows = []
    for sha in sorted(by_photo):
        row = by_photo[sha]
        if not row["boxes"]:
            reasons["photo_zero_kept_boxes"] += 1
            continue
        rows.append(row)
    families = sorted({r["family_id"] for r in rows})
    c_families = [f for f in families if in_c25(f)]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "sources_b.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    (args.output_dir / "c_families.json").write_text(json.dumps(c_families, indent=0) + "\n")
    c_rows = [r for r in rows if r["family_id"] in set(c_families)]
    summary = {
        "schema_version": "paper-downstream-corpus-sources/v1",
        "coco_success_sha256": args.coco_success_sha256,
        "coco_images": len(coco["images"]),
        "coco_annotations": len(coco["annotations"]),
        "evalsets_success_sha256": evalsets_success,
        "evaluation_families_excluded": len(eval_families),
        "reasons": dict(sorted(reasons.items())),
        "b_photos": len(rows),
        "b_relations": sum(len(r["relations"]) for r in rows),
        "b_families": len(families),
        "b_boxes": sum(len(r["boxes"]) for r in rows),
        "b_kept_categories": dict(kept_categories.most_common()),
        "c_photos": len(c_rows),
        "c_families": len(c_families),
        "c_boxes": sum(len(r["boxes"]) for r in c_rows),
        "family_overlap_with_evaluation": len(set(families) & eval_families),
        "photo_overlap_with_evaluation": len({r["sha256"] for r in rows} & eval_shas),
        "builder_sha256": sha256(Path(__file__)),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    outputs = {n: sha256(args.output_dir / n) for n in ("sources_b.jsonl", "c_families.json", "summary.json")}
    (args.output_dir / "success.json").write_text(json.dumps({"schema_version": "paper-downstream-corpus-sources/v1-success", "outputs": outputs}, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
