#!/usr/bin/env python3
"""Random-sample placement check of a nominal COCO export (protocol v1, frozen).

``sample``: rank every annotation of one nominal COCO (bound by its success.json SHA-256)
by the protocol's seeded SHA-256 rule and keep the first N. Reads no media.

``bundle``: for a frozen sample, read each exact photo (catalog path from the accepted
table, verified by SHA-256), cut the protocol's crop, draw the protocol's overlay, and write
an ``ecad review serve`` bundle (review_rows.jsonl, review_spec.json, media/). It never
serves anything; launching the review server is a separate step:

    ecad review serve --table <bundle>/review_rows.jsonl --spec <bundle>/review_spec.json \
        --media-root check=<bundle>/media --decisions-root <state> --port <port>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# v2 (2026-09-29): the review spec's labels are exactly {in_progress, complete}, as the
# structured-form loader requires (v1 bundles were not loadable), and the bundle is validated by
# building the actual review session before it is promoted.
VERSION = "stage8-paper-random-placement-check-tools/v2"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stage(output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    stage = output.with_name(f".{output.name}.staging-{os.getpid()}")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    return stage


def _promote(stage: Path, output: Path, receipt: dict) -> None:
    receipt["outputs"] = {
        str(path.relative_to(stage)): sha(path) for path in sorted(stage.rglob("*")) if path.is_file()
    }
    (stage / "success.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(stage, output)


def sample(args: argparse.Namespace) -> None:
    protocol = json.loads(args.protocol.read_text())
    if sha(args.protocol) != args.protocol_sha256:
        raise SystemExit("protocol checksum mismatch")
    if sha(args.coco / "success.json") != args.coco_success_sha256:
        raise SystemExit("COCO receipt checksum mismatch")
    receipt = json.loads((args.coco / "success.json").read_text())
    table = args.coco / "annotations.parquet"
    if sha(table) != receipt["outputs"]["annotations.parquet"]:
        raise SystemExit("COCO annotations checksum mismatch")
    rows = pq.read_table(
        table,
        columns=["annotation_id", "image_id", "relation_id", "component_id", "reference", "category"],
    ).to_pylist()
    seed = protocol["seed"]

    def rank(row: dict) -> str:
        key = f"{row['relation_id']}:{row['component_id']}"
        return hashlib.sha256(f"{seed}\0{key}".encode()).hexdigest()

    chosen = sorted(rows, key=rank)[: int(protocol["sample_size"])]
    for position, row in enumerate(chosen):
        row["sample_rank"] = position
        row["rank_key"] = rank(row)
    stage = _stage(args.output)
    pq.write_table(pa.Table.from_pylist(chosen), stage / "sample.parquet")
    _promote(
        stage,
        args.output,
        {
            "schema_version": f"{VERSION}/sample-success",
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": args.protocol_sha256,
            "coco_success_sha256": args.coco_success_sha256,
            "frame_annotations": len(rows),
            "sample_size": len(chosen),
            "media_read": 0,
        },
    )
    print(json.dumps({"frame": len(rows), "sample": len(chosen)}))


def bundle(args: argparse.Namespace) -> None:
    import cv2
    import numpy as np

    protocol = json.loads(args.protocol.read_text())
    if sha(args.protocol) != args.protocol_sha256:
        raise SystemExit("protocol checksum mismatch")
    if sha(args.sample / "success.json") != args.sample_success_sha256:
        raise SystemExit("sample receipt checksum mismatch")
    sample_receipt = json.loads((args.sample / "success.json").read_text())
    if sample_receipt["protocol_sha256"] != args.protocol_sha256:
        raise SystemExit("sample was drawn under another protocol")
    coco_receipt = json.loads((args.coco / "success.json").read_text())
    if sha(args.coco / "success.json") != sample_receipt["coco_success_sha256"]:
        raise SystemExit("COCO is not the one the sample was drawn from")
    chosen = pq.read_table(args.sample / "sample.parquet").to_pylist()
    keys = {(r["relation_id"], r["component_id"]) for r in chosen}
    annotations = {
        (r["relation_id"], r["component_id"]): r
        for r in pq.read_table(
            args.coco / "annotations.parquet",
            columns=["relation_id", "component_id", "segmentation_json", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "reference"],
        ).to_pylist()
        if (r["relation_id"], r["component_id"]) in keys
    }
    bundle_rows = {
        r["relation_id"]: r for r in pq.read_table(args.coco / "transform_bundle.parquet").to_pylist()
    }
    if sha(args.accepted) != args.accepted_sha256:
        raise SystemExit("accepted mappings checksum mismatch")
    photos = {
        r["relation_id"]: r["photo_path"]
        for r in pq.read_table(args.accepted, columns=["relation_id", "photo_path"]).to_pylist()
    }
    stage = _stage(args.output)
    media = stage / "media"
    media.mkdir()
    review_rows = []
    decoded: dict[str, np.ndarray] = {}
    for row in sorted(chosen, key=lambda r: r["sample_rank"]):
        key = (row["relation_id"], row["component_id"])
        annotation = annotations[key]
        frame = bundle_rows[row["relation_id"]]
        photo_path = Path(photos[row["relation_id"]])
        if photo_path.as_posix() not in decoded:
            payload = photo_path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != frame["photo_sha256"]:
                raise SystemExit(f"photo SHA-256 drift: {row['relation_id']}")
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if (image.shape[1], image.shape[0]) != (frame["photo_width"], frame["photo_height"]):
                raise SystemExit(f"photo frame mismatch: {row['relation_id']}")
            decoded = {photo_path.as_posix(): image}
        image = decoded[photo_path.as_posix()]
        cx = annotation["bbox_x"] + annotation["bbox_w"] / 2
        cy = annotation["bbox_y"] + annotation["bbox_h"] / 2
        side = max(4 * max(annotation["bbox_w"], annotation["bbox_h"]), 160)
        x0 = int(max(0, min(image.shape[1] - 1, cx - side / 2)))
        y0 = int(max(0, min(image.shape[0] - 1, cy - side / 2)))
        x1 = int(min(image.shape[1], max(x0 + 1, cx + side / 2)))
        y1 = int(min(image.shape[0], max(y0 + 1, cy + side / 2)))
        crop = image[y0:y1, x0:x1]
        factor = max(1, min(8, int(np.ceil(512 / max(1, min(crop.shape[:2]))))))
        raw = cv2.resize(crop, (crop.shape[1] * factor, crop.shape[0] * factor), interpolation=cv2.INTER_NEAREST)
        overlay = raw.copy()
        polygon = (np.asarray(json.loads(annotation["segmentation_json"])) - [x0, y0]) * factor
        cv2.polylines(overlay, [polygon.round().astype(np.int32)], True, (255, 255, 0), 2, cv2.LINE_AA)
        subject = f"check_{row['sample_rank']:03d}"
        raw_path, overlay_path = media / f"{subject}-raw.png", media / f"{subject}-overlay.png"
        cv2.imwrite(str(raw_path), raw)
        cv2.imwrite(str(overlay_path), overlay)
        review_rows.append(
            {
                "subject_id": subject,
                "sample_rank": row["sample_rank"],
                "relation_id": row["relation_id"],
                "component_id": row["component_id"],
                "refdes": annotation["reference"],
                "raw_uri": f"media://check/{raw_path.name}",
                "raw_sha256": sha(raw_path),
                "overlay_uri": f"media://check/{overlay_path.name}",
                "overlay_sha256": sha(overlay_path),
                "crop_origin_xy": [x0, y0],
                "crop_upscale": factor,
            }
        )
    fields = [
        {
            "key": key,
            "title": key.capitalize(),
            "required": True,
            "options": [{"value": value, "title": value.replace("_", " ")} for value in values],
        }
        for key, values in protocol["fields"].items()
    ]
    spec = {
        "schema_version": "review-spec/v1",
        "spec_id": f"stage8-paper-random-placement-check-v1-{args.sample_success_sha256[:12]}",
        "task": {
            "id": "stage8_paper_random_placement_check_v1",
            "title": "Random placement check of nominal component labels",
            "subject_type": "component_overlay_crop",
        },
        "subject": {"id_field": "subject_id"},
        "media": [
            {"key": "raw", "role": "primary", "uri_field": "raw_uri", "sha256_field": "raw_sha256"},
            {"key": "overlay", "role": "comparison", "uri_field": "overlay_uri", "sha256_field": "overlay_sha256"},
        ],
        "layout": {"mode": "structured_form"},
        "metadata": ["refdes", "sample_rank"],
        "labels": [
            {"title": "In progress", "value": "in_progress"},
            {"title": "Complete", "value": "complete"},
        ],
        "form": {
            "context": {
                "protocol_sha256": args.protocol_sha256,
                "sample_success_sha256": args.sample_success_sha256,
                "coco_success_sha256": sample_receipt["coco_success_sha256"],
            },
            "fields": fields,
        },
        "decision": {"revision_required": True, "comment": {"enabled": True, "required": False}, "conflict": {"enabled": True}},
        "keyboard": {"next": "j", "previous": "k"},
    }
    with (stage / "review_rows.jsonl").open("w") as stream:
        for row in review_rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    (stage / "review_spec.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    from ecad_corpus.review.session import build_table_session

    session = build_table_session(
        table_path=stage / "review_rows.jsonl",
        spec_path=stage / "review_spec.json",
        media_roots={"check": media},
    )
    if len(session.items) != len(review_rows):
        raise SystemExit("review session does not contain every subject")
    _promote(
        stage,
        args.output,
        {
            "schema_version": f"{VERSION}/bundle-success",
            "protocol_sha256": args.protocol_sha256,
            "sample_success_sha256": args.sample_success_sha256,
            "coco_schema": coco_receipt.get("schema_version"),
            "subjects": len(review_rows),
            "served": False,
        },
    )
    print(json.dumps({"subjects": len(review_rows), "photos_read": len({photos[r['relation_id']] for r in chosen})}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "bundle"):
        sub = commands.add_parser(name)
        sub.add_argument("--protocol", type=Path, required=True)
        sub.add_argument("--protocol-sha256", required=True)
        sub.add_argument("--coco", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
    commands.choices["sample"].add_argument("--coco-success-sha256", required=True)
    commands.choices["bundle"].add_argument("--sample", type=Path, required=True)
    commands.choices["bundle"].add_argument("--sample-success-sha256", required=True)
    commands.choices["bundle"].add_argument("--accepted", type=Path, required=True)
    commands.choices["bundle"].add_argument("--accepted-sha256", required=True)
    args = parser.parse_args()
    {"sample": sample, "bundle": bundle}[args.command](args)


if __name__ == "__main__":
    main()
