"""Fresh blinded 600-mapping precision cohort over the deduplicated v3 frame (one number).

Protocol (decision 0023, amended 2026-09-28):

* frame = every deduplicated v3-FULL mapping (``paper-accepted-mappings/v3``; each carries
  ``in_v3_safe``, recorded outside the blinded assignments) (one per board side
  and visual-identity group) that shares no leakage token with any previously labelled
  subject: pair, normalized object, exact photo location, visual-identity hint
  (``content_media_sha256_768`` and the v3 visual group), or project group;
* proportional allocation over the eight format x side strata (largest remainder), seeded
  hash-ordered simple random sampling within strata, so the sample is self-weighting and
  its Wilson interval is the corpus estimate;
* three fully overlapping reviewer assignments with independent deterministic orders plus
  a separate blinded adjudication pass; reviewers see only CAD reference, outlined photo
  context, crop and registration overlay (``stage7_paper_evaluation._blinded_overview``),
  rendered in the ONE v3 photo frame (``cv2_imread_color_exif_applied/v1``);
* strata sizes, inclusion probabilities, and checksums stay outside the blinded
  assignments. No review server is started here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_exif import PHOTO_FRAME, load_photo_v3_frame
from ecad_match_bench.expand_v3_inputs import sha256_file
from ecad_match_bench.stage7_paper_evaluation import _blinded_overview
from ecad_match_bench.stage7_pilot import _as_bgr, _derive_geometry, _matrix_json, _polygon_json

VERSION = "match-expand-v3-evaluation-cohort/v1"
SEED = "match-expand-v3-evaluation-v1"
FORMATS = ("Allegro", "Altium", "Eagle", "KiCad")
REVIEWERS = ("reviewer1", "reviewer2", "reviewer3")


def _order(*parts: str) -> str:
    return hashlib.sha256("\0".join((SEED,) + parts).encode()).hexdigest()


def proportional_allocation(sizes: dict[tuple[str, str], int], total: int) -> dict[tuple[str, str], int]:
    population = sum(sizes.values())
    quotas = {key: total * size / population for key, size in sizes.items()}
    allocation = {key: math.floor(value) for key, value in quotas.items()}
    remainder = total - sum(allocation.values())
    for key in sorted(quotas, key=lambda key: (-(quotas[key] - allocation[key]), key))[:remainder]:
        allocation[key] += 1
    return allocation


def labelled_tokens(labelled: list[dict[str, Any]]) -> set[str]:
    tokens: set[str] = set()
    for row in labelled:
        for kind in ("pair_id", "normalized_object_id", "photo_file_location_id", "content_media_sha256_768"):
            if row.get(kind):
                tokens.add(f"{kind}:{row[kind]}")
        for group in row.get("project_group_ids") or []:
            tokens.add(f"project_group:{group}")
    return tokens


def mapping_tokens(row: dict[str, Any], alias_locations: list[str], alias_visuals: list[str]) -> set[str]:
    tokens = {
        f"pair_id:{row['pair_id']}",
        f"normalized_object_id:{row['normalized_object_id']}",
        f"photo_file_location_id:{row['photo_file_location_id']}",
    }
    if row.get("content_media_sha256_768"):
        tokens.add(f"content_media_sha256_768:{row['content_media_sha256_768']}")
    tokens |= {f"photo_file_location_id:{value}" for value in alias_locations}
    tokens |= {f"content_media_sha256_768:{value}" for value in alias_visuals if value}
    for group in row.get("project_group_ids") or []:
        tokens.add(f"project_group:{group}")
    return tokens


def build(
    *,
    accepted_dir: Path,
    labelled_path: Path,
    pairs_path: Path,
    subjects_path: Path,
    review_spec_path: Path,
    guidelines_path: Path,
    output_dir: Path,
    total: int = 600,
    code_revision: str,
) -> dict[str, Any]:
    if output_dir.exists():
        return json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    mappings = pq.read_table(accepted_dir / "accepted_mappings.parquet").to_pylist()
    project_groups = {
        str(row["normalized_subject_id"]): list(row["project_group_ids"] or [])
        for row in pq.read_table(subjects_path, columns=["normalized_subject_id", "project_group_ids"]).to_pylist()
    }
    for row in mappings:
        row["project_group_ids"] = project_groups.get(str(row["normalized_subject_id"]), [])
    aliases = pq.read_table(accepted_dir / "mapping_aliases.parquet").to_pylist()
    labelled = pq.read_table(labelled_path).to_pylist()
    pair_info = {
        str(row["pair_id"]): row
        for row in pq.read_table(pairs_path, columns=["pair_id", "content_media_sha256_768", "photo_file_location_id"]).to_pylist()
    }
    alias_by_mapping: defaultdict[str, list[str]] = defaultdict(list)
    for row in aliases:
        alias_by_mapping[str(row["mapping_id"])].append(str(row["pair_id"]))
    blocked = labelled_tokens(labelled)
    frame = []
    exclusion_counts: Counter[str] = Counter()
    for row in mappings:
        alias_pairs = alias_by_mapping[str(row["mapping_id"])]
        tokens = mapping_tokens(
            row,
            [str(pair_info[pair]["photo_file_location_id"]) for pair in alias_pairs],
            [str(pair_info[pair]["content_media_sha256_768"] or "") for pair in alias_pairs],
        )
        hits = tokens & blocked
        if hits:
            for kind in {hit.split(":", 1)[0] for hit in hits}:
                exclusion_counts[kind] += 1
            exclusion_counts["any"] += 1
            continue
        frame.append(row)
    strata: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in frame:
        strata[(str(row["format_group"]), str(row["side"]))].append(row)
    sizes = {key: len(value) for key, value in strata.items()}
    allocation = proportional_allocation(sizes, total)
    selected = []
    frame_rows = []
    for key, rows in sorted(strata.items()):
        ordered = sorted(rows, key=lambda row: _order("stratified", key[0], key[1], str(row["mapping_id"])))
        chosen = {str(row["mapping_id"]) for row in ordered[: allocation[key]]}
        for row in rows:
            frame_rows.append(
                {
                    "mapping_id": str(row["mapping_id"]),
                    "pair_id": str(row["pair_id"]),
                    "format_group": key[0],
                    "side": key[1],
                    "stratum_size": sizes[key],
                    "stratum_quota": allocation[key],
                    "inclusion_probability": allocation[key] / sizes[key],
                    "selected": str(row["mapping_id"]) in chosen,
                    "in_v3_safe": bool(row.get("in_v3_safe")),
                }
            )
        selected += [row for row in rows if str(row["mapping_id"]) in chosen]
    if len(selected) != total:
        raise ValueError(f"selected {len(selected)} != {total}")
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    (stage / "media").mkdir(parents=True)
    media_manifest = []
    evaluation_rows = []
    for row in sorted(selected, key=lambda row: str(row["mapping_id"])):
        review_id = "v3_eval_" + hashlib.sha256(f"{VERSION}\0{row['mapping_id']}".encode()).hexdigest()[:24]
        # Staged node-local copies are byte-identical to the canonical files (staging manifest).
        photo = load_photo_v3_frame(row.get("photo_path_staged_local") or row["photo_path"])
        render_path = Path(str(row.get("render_path_staged_local") or row["render_path"]))
        if sha256_file(render_path) != str(row["render_sha256"]):
            raise ValueError(f"render checksum mismatch: {row['pair_id']}")
        render = _as_bgr(cv2.imread(str(render_path), cv2.IMREAD_UNCHANGED))
        geometry = _derive_geometry(row, photo, render)
        overview = _blinded_overview(photo, render, geometry)
        relative = Path("media") / f"{review_id}.jpg"
        if not cv2.imwrite(str(stage / relative), overview, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"could not write {relative}")
        digest = sha256_file(stage / relative)
        media_manifest.append({"review_id": review_id, "relative_path": str(relative), "sha256": digest, "size_bytes": (stage / relative).stat().st_size})
        crop_x1, crop_y1, crop_x2, crop_y2 = geometry["crop_bbox"]
        evaluation_rows.append(
            {
                **{key: value for key, value in row.items() if key not in {"alias_pair_ids", "alias_photo_file_location_ids"}},
                "review_id": review_id,
                "photo_frame": PHOTO_FRAME,
                "board_polygon_json": _polygon_json(geometry["clipped"]),
                "visible_polygon_fraction": geometry["visible_fraction"],
                "photo_width": photo.shape[1],
                "photo_height": photo.shape[0],
                "crop_x": crop_x1,
                "crop_y": crop_y1,
                "crop_width": crop_x2 - crop_x1,
                "crop_height": crop_y2 - crop_y1,
                "rectified_crop_to_photo_homography_json": _matrix_json(geometry["rectified_crop_to_photo"]),
                "overview_uri": f"media://v3-eval/{relative.as_posix()}",
                "overview_sha256": digest,
            }
        )
    for reviewer in REVIEWERS:
        ordered = sorted(evaluation_rows, key=lambda row: _order(f"{reviewer}-blinded-order", row["review_id"]))
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {"review_id": row["review_id"], "overview_uri": row["overview_uri"], "review_status": "unresolved", "review_order": index}
                    for index, row in enumerate(ordered, 1)
                ]
            ),
            stage / f"{reviewer}_assignment.parquet",
        )
    pq.write_table(pa.Table.from_pylist(frame_rows), stage / "sampling_frame.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(evaluation_rows), stage / "evaluation_candidates.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(media_manifest), stage / "media_manifest.parquet")
    shutil.copyfile(review_spec_path, stage / "review_spec.json")
    shutil.copyfile(guidelines_path, stage / "review_guidelines.md")
    summary = {
        "schema_version": VERSION,
        "seed": SEED,
        "policy_id": "paper-accepted-mappings/v3-l2",
        "photo_frame": PHOTO_FRAME,
        "deduplicated_mappings": len(mappings),
        "frame_after_exclusion": len(frame),
        "excluded_mappings": exclusion_counts["any"],
        "exclusion_token_kinds_nonexclusive": dict(sorted(exclusion_counts.items())),
        "labelled_subjects": len(labelled),
        "labelled_sources": dict(Counter(str(row.get("source")) for row in labelled)),
        "strata_sizes": {f"{k[0]}:{k[1]}": v for k, v in sorted(sizes.items())},
        "allocation_proportional": {f"{k[0]}:{k[1]}": v for k, v in sorted(allocation.items())},
        "selected": len(evaluation_rows),
        "selected_in_v3_safe": sum(bool(row.get("in_v3_safe")) for row in evaluation_rows),
        "frame_in_v3_safe": sum(bool(row.get("in_v3_safe")) for row in frame),
        "v3_safe_subsample_note": "proportional allocation gives every v3-full mapping, hence every v3-safe mapping, the same inclusion probability up to rounding (see sampling_frame.inclusion_probability); the v3-safe members of the sample are a self-weighting random sample of v3-safe of random size",
        "selected_unique_photos": len({row["photo_file_location_id"] for row in evaluation_rows}),
        "selected_unique_objects": len({row["normalized_object_id"] for row in evaluation_rows}),
        "reviewers": list(REVIEWERS),
        "adjudication": "separate blinded pass over any subject without unanimous agreement",
        "primary_endpoint": "correct board/revision, correct side, populated physical board instance, usable registration, no unresolved competing mapping; unclear = failure",
        "estimator": "sample proportion with Wilson 95% interval (self-weighting proportional allocation)",
        "review_servers_started": False,
        "code_revision": code_revision,
        "inputs": {
            "accepted_mappings": sha256_file(accepted_dir / "accepted_mappings.parquet"),
            "mapping_aliases": sha256_file(accepted_dir / "mapping_aliases.parquet"),
            "labelled_subjects": sha256_file(labelled_path),
            "review_spec": sha256_file(review_spec_path),
            "guidelines": sha256_file(guidelines_path),
        },
    }
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    names = [
        "sampling_frame.parquet",
        "evaluation_candidates.parquet",
        "media_manifest.parquet",
        "review_spec.json",
        "review_guidelines.md",
        "summary.json",
    ] + [f"{reviewer}_assignment.parquet" for reviewer in REVIEWERS]
    success = {"schema_version": f"{VERSION}-success", "outputs": {name: sha256_file(stage / name) for name in names}}
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accepted-dir", type=Path, required=True)
    parser.add_argument("--labelled", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--review-spec", type=Path, required=True)
    parser.add_argument("--guidelines", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total", type=int, default=600)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(json.dumps(build(accepted_dir=args.accepted_dir, labelled_path=args.labelled, pairs_path=args.pairs, subjects_path=args.subjects, review_spec_path=args.review_spec, guidelines_path=args.guidelines, output_dir=args.output_dir, total=args.total, code_revision=args.code_revision), indent=2))


if __name__ == "__main__":
    main()
