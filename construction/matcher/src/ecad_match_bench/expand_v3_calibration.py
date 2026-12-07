"""Development-label calibration for the v3 L2 rule (region check + conflict margin).

Development labels only (scope decision 2026-09-28): the paper-600 final adjudication, the
Stage 6 521-relation review, the 410 multi-board review, the 289 population pilot (a
subset of the 521), and photo-level whole-image labels (120 semantic + 160 holdout). All
are relation/photo labels made on frozen production pairs, so they join the L2
registrations by ``pair_id`` / ``photo_file_location_id``. Labels whose review media were
drawn in the raw (non-EXIF) frame on a photo whose frames differ are excluded from
geometry-sensitive use and reported.

Scored as a filter: recall of the human-rejected minority, leak rate and
over-rejection, each numerator/denominator. Every number here is in-sample development
evidence, not a test result.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_accept import check_passes, region_decisions

POPULATED = "correct_populated_board_instance"
BARE = "correct_identity_bare_or_unpopulated"
RENDER = "correct_identity_render_or_ecad_image"
IDENTITY_WRONG = {"wrong_board_or_revision", "wrong_side"}


def load_dev_labels(frozen_inputs: Path, dev_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    pipe = frozen_inputs / "unified_match_pipeline_v1"
    labels: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pq.read_table(pipe / "stage7_paper_final_adjudication_v1/final_adjudicated_labels.parquet").to_pylist():
        labels[str(row["pair_id"])].append({"source": "paper600", "label": str(row["final_label"])})
    for row in pq.read_table(dev_dir / "stage6_evaluation_decision_v1/adjudicated_rows.parquet").to_pylist():
        labels[str(row["pair_id"])].append({"source": "stage6_521", "label": str(row["review_label"])})
    for name in ("accepted_mappings.parquet", "reviewed_nonpromoted_mappings.parquet"):
        for row in pq.read_table(pipe / "stage7_accepted_mappings_v2" / name).to_pylist():
            if row.get("direct_review_id"):
                labels[str(row["pair_id"])].append({"source": "multiboard410", "label": str(row["direct_decision_label"])})
    photo_labels: dict[str, str] = {}
    for name, column in (
        ("photo_vlm_tuning_labels_v1/whole_image_semantic_labels.parquet", "interpreted_human_label"),
        ("photo_vlm_holdout_v1/whole_image_route_holdout_labels.parquet", "interpreted_human_label"),
    ):
        for row in pq.read_table(dev_dir / name).to_pylist():
            photo_labels[str(row["file_location_id"])] = str(row[column])
    return labels, photo_labels


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {"n": numerator, "d": denominator, "rate": (numerator / denominator) if denominator else None}


def calibrate(
    *,
    registrations_path: Path,
    checks_path: Path,
    frozen_inputs: Path,
    dev_dir: Path,
    exif_dir: Path,
    ratios: list[float],
    output_path: Path,
) -> dict[str, Any]:
    registrations = pq.read_table(registrations_path).to_pylist()
    checks = {str(row["photo_region_id"]): row for row in pq.read_table(checks_path).to_pylist()} if checks_path.exists() else {}
    labels, photo_labels = load_dev_labels(frozen_inputs, dev_dir)
    frame_differs = {
        str(row["photo_file_location_id"])
        for row in pq.read_table(exif_dir / "photo_orientation.parquet").to_pylist()
        if row["frames_differ"]
    }
    by_pair = {str(row["pair_id"]): row for row in registrations}
    report: dict[str, Any] = {"dev_labelled_pairs": len(labels), "photo_labelled_locations": len(photo_labels)}
    excluded_exif = [pair for pair, rows in labels.items() if by_pair.get(pair, {}).get("photo_file_location_id") in frame_differs]
    report["dev_pairs_on_exif_frame_differ_photos_excluded"] = sorted(excluded_exif)

    # --- region check on labelled registrations ---
    for rule_name, values in (("populated_only", {"populated"}), ("populated_or_unclear", {"populated", "unclear"})):
        tallies: Counter[str] = Counter()
        for pair, rows in labels.items():
            registration = by_pair.get(pair)
            if registration is None or registration["region_stage"] != "region_assigned" or pair in excluded_exif:
                continue
            check = checks.get(str(registration["photo_region_id"]))
            if check is None:
                continue
            final = rows[-1]["label"]
            ok, _ = check_passes(check, values)
            klass = "populated" if final == POPULATED else "bare" if final == BARE else "render" if final == RENDER else None
            if klass:
                tallies[f"{klass}:{'accept' if ok else 'reject'}"] += 1
        rejected = tallies["bare:reject"] + tallies["render:reject"]
        negatives = rejected + tallies["bare:accept"] + tallies["render:accept"]
        report[f"region_check_{rule_name}"] = {
            "recall_of_human_rejected_bare_or_render": _ratio(rejected, negatives),
            "recall_bare": _ratio(tallies["bare:reject"], tallies["bare:reject"] + tallies["bare:accept"]),
            "recall_render": _ratio(tallies["render:reject"], tallies["render:reject"] + tallies["render:accept"]),
            "leak_rate": _ratio(negatives - rejected, negatives),
            "over_rejection_of_human_populated": _ratio(
                tallies["populated:reject"], tallies["populated:reject"] + tallies["populated:accept"]
            ),
            "tallies": dict(tallies),
        }
        # photo-level whole-image human labels (medium / population of the whole photo)
        photo_tallies: Counter[str] = Counter()
        for registration in registrations:
            label = photo_labels.get(str(registration["photo_file_location_id"]))
            if label is None or registration["region_stage"] != "region_assigned":
                continue
            check = checks.get(str(registration["photo_region_id"]))
            if check is None:
                continue
            ok, _ = check_passes(check, values)
            photo_tallies[f"{label}:{'accept' if ok else 'reject'}"] += 1
        report[f"region_check_{rule_name}_photo_level"] = dict(sorted(photo_tallies.items()))

    # --- conflict margin on labelled registrations in multi-object regions ---
    members: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in registrations:
        if row["region_stage"] == "region_assigned":
            members[str(row["photo_region_id"])].append(row)
    multi = {region for region, rows in members.items() if len({r["normalized_object_id"] for r in rows}) > 1}
    margin: dict[str, Any] = {}
    for ratio in ratios:
        decisions = region_decisions(registrations, ratio)
        tallies = Counter()
        for pair, rows in labels.items():
            registration = by_pair.get(pair)
            if registration is None or registration.get("photo_region_id") not in multi or pair in excluded_exif:
                continue
            final = rows[-1]["label"]
            stage, reason = decisions[pair]
            klass = "identity_correct" if final in {POPULATED, BARE, RENDER} else "identity_wrong" if final in IDENTITY_WRONG else "other"
            tallies[f"{klass}:{'kept' if stage == 'region_winner' else reason}"] += 1
        kept_wrong = tallies["identity_wrong:kept"]
        wrong = sum(value for key, value in tallies.items() if key.startswith("identity_wrong:"))
        correct = sum(value for key, value in tallies.items() if key.startswith("identity_correct:"))
        margin[str(ratio)] = {
            "recall_of_human_wrong_identity": _ratio(wrong - kept_wrong, wrong),
            "leak_rate": _ratio(kept_wrong, wrong),
            "over_rejection_of_identity_correct": _ratio(correct - tallies["identity_correct:kept"], correct),
            "tallies": dict(sorted(tallies.items())),
        }
    report["conflict_margin"] = margin
    report["multi_object_regions"] = len(multi)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registrations", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--frozen-inputs", type=Path, required=True)
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--exif-dir", type=Path, required=True)
    parser.add_argument("--ratios", default="1.0,1.25,1.5,2,3,5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            calibrate(
                registrations_path=args.registrations,
                checks_path=args.checks,
                frozen_inputs=args.frozen_inputs,
                dev_dir=args.dev_dir,
                exif_dir=args.exif_dir,
                ratios=[float(value) for value in args.ratios.split(",")],
                output_path=args.output,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
