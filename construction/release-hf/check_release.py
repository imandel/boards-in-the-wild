"""Quick checks of an assembled (or downloaded) release folder before reporting it done.

    python check_release.py <release_root> <out_dir> --numbers <numbers.tex> --code-repo <path>

1. counts against the paper's numbers.tex;
2. checksums.sha256 verifies;
3. joins close (mapping object/photo/side/family, candidate<->file, mirror paths exist);
4. no absolute paths, hostnames, user names, tokens or Bombolini material in any table
   cell, README or LICENSE;
5. 10 random mappings with mirrored CAD: rehydrate the photo from the released data only
   and draw the overlay (PNG);
6. 10 random reference-only CAD records: HEAD/GET their recorded URL; report the rate.
Writes <out_dir>/checks.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tables import ABSOLUTE  # noqa: E402

BOMBOLINI = re.compile(r"bombolini", re.IGNORECASE)
UA = "boards-in-the-wild-release-check/1.0 (contact im334@cornell.edu)"


def macro(numbers: str, name: str) -> int | None:
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{([0-9,]+)\s*(?:\\xspace\s*)?\}", numbers)
    return int(m.group(1).replace(",", "")) if m else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--numbers", type=Path, required=True)
    parser.add_argument("--code-repo", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--mirror", type=Path, default=None, help="mirror upload folder if separate")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.code_repo / "src"))
    sys.path.insert(0, str(args.code_repo / "examples"))
    data = args.root / "data"
    t = {p.relative_to(data).with_suffix("").as_posix(): pq.read_table(p) for p in data.rglob("*.parquet")}
    results: dict = {}

    # 1 counts
    numbers = args.numbers.read_text()
    maps = t["mappings"].to_pylist()
    photos = t["photos"].to_pylist()
    expect = {
        "nSources": t["sources"].num_rows,
        "nBoardsNormalized": t["normalized_objects"].num_rows,
        "nCadCandidatesDiscovered": t["board_candidates"].num_rows,
        "nMappingsAccepted": len(maps),
        "nAcceptedNormalizedObjects": len({m["normalized_object_id"] for m in maps}),
        "nAcceptedPhotoLocations": len({m["photo_id"] for m in maps}),
        "nPhotosInExecutablePairs": len(photos),
        "nExifRotatedCandidatePhotos": sum(p["frames_differ"] for p in photos),
        "nExifRotatedAcceptedPhotos": sum(p["frames_differ"] for p in photos if p["in_accepted_mapping"]),
        "nMappingsAutomaticPolicy": sum(m["acceptance_cohort"] == "base_policy_v1" for m in maps),
        "nMultiboardMappingsAccepted": sum(m["acceptance_cohort"] != "base_policy_v1" for m in maps),
        "nMultiboardCandidatesReviewed": t["evaluation/multiboard_review"].num_rows,
        "nPaperEvaluationMappings": t["evaluation/precision_final_labels"].num_rows,
        "nPaperEvaluationEligibleMappings": t["evaluation/precision_sampling_frame"].num_rows,
        "nEvaluationStrictValid": sum(bool(r["strict_good"]) for r in t["evaluation/precision_final_labels"].to_pylist()),
        "nRegistrationLandmarkUsable": t["evaluation/landmark_primary_relation_metrics"].num_rows,
        "nRegistrationLandmarkUnusable": t["evaluation/landmark_primary_unusable_subjects"].num_rows,
        "nRegistrationLandmarkPairs": t["evaluation/landmark_annotations"].num_rows,
        "nRegistrationLandmarkRepeats": t["evaluation/landmark_repeat_relation_metrics"].num_rows,
        "nReleaseCandidatesMirrored": sum(r["distribution_class"] == "mirrored" for r in t["board_candidates"].to_pylist()),
        "nReleaseCandidatesNotMirrored": sum(r["distribution_class"] != "mirrored" for r in t["board_candidates"].to_pylist()),
        "nReleaseTiRestrictedCandidates": sum(r["reference_reason"] == "ti_restricted_noncommercial_terms" for r in t["board_candidates"].to_pylist()),
    }
    expect["nMappingsOpenCad"] = sum(m["cad_distribution_class"] == "mirrored" for m in maps)
    expect["nMappingsReferenceOnlyCad"] = sum(m["cad_distribution_class"] != "mirrored" for m in maps)
    expect["nReleaseObjectsMirrored"] = sum(r["distribution_class"] == "mirrored" for r in t["normalized_objects"].to_pylist())
    expect["nReleaseObjectsReferenceOnly"] = sum(r["distribution_class"] != "mirrored" for r in t["normalized_objects"].to_pylist())
    if "evaluation/v3/precision_final_labels" in t:
        v3 = t["evaluation/v3/precision_final_labels"].to_pylist()
        expect["nPaperEvaluationMappings"] = len(v3)
        expect["nEvaluationStrictValid"] = sum(bool(r["strict_good"]) for r in v3 if r["in_v3_safe"])
        expect["nEvaluationStrictValidFull"] = sum(bool(r["strict_good"]) for r in v3)
        expect["nPaperEvaluationEligibleMappings"] = t["evaluation/v3/precision_sampling_frame"].num_rows
    coco_path = data / "labels" / "coco" / "public_component_labels.json"
    if coco_path.is_file():
        images = json.loads(coco_path.read_text())["images"]
        expect["nCocoPhotos"] = len({i["photo_sha256"] for i in images})  # distinct images among COCO images
        expect["nCocoPhotoLocations"] = len({i["photo_file_location_id"] for i in images})
        expect["nUnprojectedMappings"] = sum(m["board_to_photo_matrix"] is None for m in maps)
    ref = [r for r in t["board_candidates"].to_pylist() if r["distribution_class"] != "mirrored"]
    expect["nReleaseCandidatesExactRetrieval"] = sum(r["retrieval_recipe"] != "record_locator_only" for r in ref)
    expect["nReleaseCandidatesManualRetrieval"] = sum(r["retrieval_recipe"] == "record_locator_only" for r in ref)
    count_rows = []
    for name, value in expect.items():
        paper = macro(numbers, name)
        count_rows.append({"macro": name, "release": value, "paper": paper,
                           "match": paper == value if paper is not None else None})
    results["counts"] = count_rows

    # 2 checksums
    if not args.skip_checksums:
        bad = []
        lines = (args.root / "checksums.sha256").read_text().splitlines()
        for line in lines:
            digest, rel = line.split("  ", 1)
            h = hashlib.sha256()
            local = args.root / rel
            if not local.is_file() and args.mirror is not None:
                local = args.mirror / rel
            with local.open("rb") as f:
                for block in iter(lambda: f.read(4 << 20), b""):
                    h.update(block)
            if h.hexdigest() != digest:
                bad.append(rel)
        results["checksums"] = {"files": len(lines), "mismatches": bad}

    # 3 joins
    objs = {r["normalized_object_id"]: r for r in t["normalized_objects"].to_pylist()}
    photo_ids = {p["photo_id"] for p in photos}
    fams = {r["leakage_family_id"] for r in t["splits"].to_pylist()}
    cands = {r["candidate_id"] for r in t["board_candidates"].to_pylist()}
    files = {r["file_id"] for r in t["cad_files"].to_pylist()}
    mirror_paths = {r["mirror_path"] for r in t["mirror_files"].to_pylist()}
    joins = {
        "mapping_object_missing": sum(m["normalized_object_id"] not in objs for m in maps),
        "mapping_photo_missing": sum(m["photo_id"] not in photo_ids for m in maps),
        "mapping_side_invalid": sum(m["side"] not in ("F", "B") for m in maps),
        "mapping_family_missing": sum(m["leakage_family_id"] not in fams for m in maps),
        "mapping_candidate_missing": sum(any(c not in cands for c in m["cad_candidate_ids"]) for m in maps),
        "candidate_without_file_row": len(cands - files),
        "mirror_path_missing_in_table": sum(
            1 for r in t["cad_files"].to_pylist() if r["mirror_path"] and r["mirror_path"] not in mirror_paths),
        "mirror_file_missing_on_disk": sum(
            not ((args.root / p).is_file() or (args.mirror is not None and (args.mirror / p).is_file()))
            for p in mirror_paths),
        "mirrored_object_mapping_with_reference_class": sum(
            m["cad_distribution_class"] != objs[m["normalized_object_id"]]["distribution_class"] for m in maps),
    }
    results["joins"] = joins

    # 4 hygiene
    offenders = []
    for name, table in t.items():
        for col in table.column_names:
            if pa.types.is_string(table.schema.field(col).type):
                for v in table.column(col).to_pylist():
                    if v and (ABSOLUTE.search(v) or BOMBOLINI.search(v)):
                        offenders.append({"table": name, "column": col, "value": v[:160]})
                        break
    for coco_path in sorted((data / "labels" / "coco").glob("*.json")) if (data / "labels" / "coco").is_dir() else []:
        text = coco_path.read_text()
        for m in list(ABSOLUTE.finditer(text))[:3] + list(BOMBOLINI.finditer(text))[:3]:
            offenders.append({"file": coco_path.name, "match": m.group(0)})
    for doc in ("README.md", "LICENSE.md", "manifest.json"):
        text = (args.root / doc).read_text().replace("im334@cornell.edu", "<contact>")  # the takedown contact
        for m in list(ABSOLUTE.finditer(text)) + list(BOMBOLINI.finditer(text)):
            offenders.append({"file": doc, "match": m.group(0)})
    results["hygiene"] = offenders

    # 5 overlays of mirrored mappings
    from boards_in_the_wild.rehydrate import rehydrate_photo
    from overlay import draw  # code repo example

    rng = random.Random(args.seed)
    open_maps = [m for m in maps if m["cad_distribution_class"] == "mirrored"]
    by_photo = {p["photo_id"]: p for p in photos}
    overlays = []
    for m in rng.sample(open_maps, 10):
        res = rehydrate_photo(by_photo[m["photo_id"]], args.out / "rehydrated")
        row = {"mapping_id": m["mapping_id"], "photo_status": res.status, "url": res.url}
        if res.status in ("ok", "present"):
            import cv2

            image = draw(m, Path(res.path), [])
            target = args.out / "overlays" / f"{m['mapping_id']}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), image)
            row["overlay"] = str(target)
        overlays.append(row)
    results["overlays"] = overlays

    # 6 reference-only URL liveness
    ref_files = [r for r in t["cad_files"].to_pylist()
                 if r["distribution_class"] == "reference_only" and r["retrieval_recipe"] != "record_locator_only"]
    live = []
    for r in rng.sample(ref_files, 10):
        if r["retrieval_recipe"] == "repository_path":
            url = (f"https://raw.githubusercontent.com/{r['repository']}/{r['default_branch']}/"
                   f"{urllib.parse.quote(r['repository_path'])}")
        elif r["retrieval_recipe"] == "package_member":
            url = r["source_package_url"]
        else:
            url = r["locator_value"]
        status = None
        for method in ("HEAD", "GET"):
            try:
                req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    status = resp.status
                    break
            except urllib.error.HTTPError as e:
                status = e.code
            except Exception as e:  # noqa: BLE001
                status = type(e).__name__
        live.append({"file_id": r["file_id"], "recipe": r["retrieval_recipe"], "url": url, "status": status})
    results["reference_only_liveness"] = {
        "resolved": sum(x["status"] == 200 for x in live), "checked": len(live), "rows": live}
    (args.out / "checks.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
    print(json.dumps({
        "count_mismatches": [r for r in count_rows if r["match"] is False],
        "checksums": {k: (len(v) if isinstance(v, list) else v) for k, v in results.get("checksums", {}).items()},
        "joins": joins, "hygiene_offenders": len(offenders),
        "overlays_ok": sum("overlay" in o for o in overlays),
        "reference_liveness": f"{results['reference_only_liveness']['resolved']}/{len(live)}",
    }, indent=1))


if __name__ == "__main__":
    main()
