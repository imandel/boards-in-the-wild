"""Every previously human-labelled subject, for exclusion from the fresh v3 evaluation.

Sources (a subject is one row; identity tokens are enriched from the frozen pair manifest):
paper-600, Stage 6 521 review, multi-board 410, Stage 7 pilot 289, registration landmarks
(80 + repeats), 280 whole-image photo labels, all Bombolini review-UI sessions whose rows
carry a Stage 7 relation id or raw photo hash (component/overlay/gate reviews, phone gold),
and the HQ250 protected manifest.
"""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

frozen_inputs, dev_dir, staging_dir, registry, hq250, output = (Path(value) for value in sys.argv[1:7])
pipe = frozen_inputs / "unified_match_pipeline_v1"
pairs = {
    row["pair_id"]: row
    for row in pq.read_table(
        pipe / "pair_manifest_v1/pairs.parquet",
        columns=["pair_id", "normalized_subject_id", "normalized_object_id", "photo_file_location_id", "content_media_sha256_768"],
    ).to_pylist()
}
relation_to_pair = {
    "stage7_relation_" + hashlib.sha256(f"stage7-candidate-v1\0{pair}".encode()).hexdigest()[:24]: pair for pair in pairs
}
subjects = {
    row["normalized_subject_id"]: row["project_group_ids"] or []
    for row in pq.read_table(pipe / "pair_manifest_v1/subjects.parquet", columns=["normalized_subject_id", "project_group_ids"]).to_pylist()
}
photo_by_sha = {
    row["sha256"]: row["key"]
    for row in pq.read_table(staging_dir / "staging_manifest.parquet", columns=["kind", "key", "sha256"]).to_pylist()
    if row["kind"] == "photo"
}
visual_by_location = {row["photo_file_location_id"]: row["content_media_sha256_768"] for row in pairs.values()}
rows = []


def add(source: str, pair_id: str | None = None, location: str | None = None, object_id: str | None = None) -> None:
    pair = pairs.get(pair_id) if pair_id else None
    if pair:
        location = location or pair["photo_file_location_id"]
        object_id = object_id or pair["normalized_object_id"]
    rows.append(
        {
            "source": source,
            "pair_id": pair_id if pair else None,
            "normalized_object_id": object_id,
            "photo_file_location_id": location,
            "content_media_sha256_768": visual_by_location.get(location) if location else None,
            "project_group_ids": subjects.get(pair["normalized_subject_id"], []) if pair else [],
        }
    )


for row in pq.read_table(pipe / "stage7_paper_evaluation_v1/evaluation_candidates.parquet").to_pylist():
    add("paper600", row["pair_id"])
for row in pq.read_table(dev_dir / "stage6_evaluation_decision_v1/adjudicated_rows.parquet").to_pylist():
    add("stage6_521", row["pair_id"])
for row in pq.read_table(pipe / "stage7_multiboard_candidate_evaluation_v1/evaluation_candidates.parquet").to_pylist():
    add("multiboard410", row["pair_id"])
for row in pq.read_table(dev_dir / "stage7_population_instance_pilot_v2/relation_outcomes.parquet").to_pylist():
    add("pilot289", row["pair_id"])
for row in pq.read_table(dev_dir / "stage7_registration_landmark_annotation_v1/coordinator_context.parquet").to_pylist():
    add("landmark80", row["pair_id"])
for row in pq.read_table(dev_dir / "stage7_registration_landmark_repeat_v1/repeat_crosswalk.parquet").to_pylist():
    add("landmark_repeat", row["pair_id"])
for name in ("photo_vlm_tuning_labels_v1/whole_image_semantic_labels.parquet", "photo_vlm_holdout_v1/whole_image_route_holdout_labels.parquet"):
    for row in pq.read_table(dev_dir / name).to_pylist():
        add("whole_image_photo_labels", location=row["file_location_id"])
unmapped = 0
for session in (json.loads(line) for line in (registry / "human-sessions.jsonl").read_text().splitlines()):
    source = Path(session.get("source") or "")
    if not source.is_file() or source.suffix != ".jsonl":
        continue
    for line in source.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        pair = relation_to_pair.get(item.get("relation_id") or "")
        location = photo_by_sha.get(item.get("raw_sha256") or "") or photo_by_sha.get(item.get("photo_sha256") or "")
        if pair or location:
            add("review_ui:" + Path(session["path"]).name, pair, location)
        else:
            unmapped += 1
for sample in json.loads(hq250.read_text())["samples"]:
    src = sample.get("source") or {}
    add("hq250", location=src.get("photo_file_location_id"), object_id=src.get("normalized_object_id") or sample.get("family_id"))
pq.write_table(pa.Table.from_pylist(rows), output)
from collections import Counter  # noqa: E402

print(json.dumps({"rows": len(rows), "unmapped_review_rows": unmapped, "by_source": dict(Counter(r["source"].split(":")[0] for r in rows))}, indent=2))
