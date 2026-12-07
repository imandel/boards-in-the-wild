"""Stratified development-label check of the L2 region rule and a projected v3 leak.

Motivation (2026-09-29): the development labels are mostly PRIMARY-routed regions, while the
exhaustive run adds FALLBACK and DEFERRED registrations where bad regions are far more
common. Report, by whole-photo route stratum x side, the filter metrics on development
labels and project the number of bad accepted mappings in the actual run:

  stratum = PRIMARY | FALLBACK-bare | FALLBACK-render | DEFERRED  (frozen plan route/label)
  labels  = pair-level development labels (populated-correct = good; human bare/render = bad)
            plus photo-level whole-image labels (populated* = good; bare_sparse_physical_only,
            render_ecad_only, no_useful_visible_board = bad), EXIF-frame-affected pairs excluded
  contamination_s = bad accepted / accepted among labelled regions of stratum s (Wilson 95%)
  projected bad_s = contamination_s x accepted regions of stratum s in the run

Development labels are risk-stratified, not random within strata: the projection is an
internal planning number; the fresh blinded 600 is the only reported precision.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ecad_match_bench.expand_v3_accept import region_decisions
from ecad_match_bench.expand_v3_calibration import BARE, POPULATED, RENDER, load_dev_labels

PHOTO_GOOD = {
    "single_populated_matchable",
    "single_populated_physical_visible",
    "multiple_populated_matchable",
    "multiple_populated_physical_visible",
    "mixed_populated_and_nonprimary",
}
PHOTO_BAD = {"bare_sparse_physical_only", "render_ecad_only", "no_useful_visible_board"}


def wilson(successes: int, total: int, z: float = 1.959964) -> list[float | None]:
    if not total:
        return [None, None]
    phat = successes / total
    denominator = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5)
    return [(centre - margin) / denominator, (centre + margin) / denominator]


def stratum(route: str, label: str) -> str:
    if route == "PRIMARY":
        return "PRIMARY"
    if route == "FALLBACK":
        return "FALLBACK-render" if label == "render_ecad_only" else "FALLBACK-bare"
    return "DEFERRED"


def base_rule(check: dict[str, Any] | None) -> bool:
    return bool(check and check.get("medium") == "physical_photo" and check.get("populated") == "populated")


def route_aware_rule(check: dict[str, Any] | None, route: str) -> bool:
    """Degenerate first idea (kept for the record): the model's confidence is 1.0 on
    4,059 of 4,061 development answers, so a confidence gate cannot act."""
    if not base_rule(check):
        return False
    return route == "PRIMARY" or float(check.get("confidence") or 0.0) >= 0.9


def route_aware_strict_rule(check: dict[str, Any] | None, strict_check: dict[str, Any] | None, route: str, side: str) -> bool:
    """Route-aware variant (declared 2026-09-29 before evaluation): the relaxed back-face
    prompt (v2) is
    trusted only for PRIMARY-routed photos; a B-side region of a FALLBACK/DEFERRED photo must
    also pass the strict prompt v1."""
    if not base_rule(check):
        return False
    return route == "PRIMARY" or side == "F" or base_rule(strict_check)


def evaluate(
    *,
    registrations_path: Path,
    checks_f_paths: list[Path],
    checks_b_paths: list[Path],
    checks_strict_paths: list[Path],
    frozen_inputs: Path,
    dev_dir: Path,
    exif_dir: Path,
    dominance_ratio: float,
    output_path: Path,
) -> dict[str, Any]:
    registrations = pq.read_table(registrations_path).to_pylist()
    checks_by_side: dict[str, dict[str, dict[str, Any]]] = {"F": {}, "B": {}, "strict": {}}
    for side, paths in (("F", checks_f_paths), ("B", checks_b_paths), ("strict", checks_strict_paths)):
        for path in paths:
            for row in pq.read_table(path).to_pylist():
                if row["status"] == "succeeded":
                    checks_by_side[side][str(row["photo_region_id"])] = row
    labels, photo_labels = load_dev_labels(frozen_inputs, dev_dir)
    frame_differs = {
        str(row["photo_file_location_id"])
        for row in pq.read_table(exif_dir / "photo_orientation.parquet").to_pylist()
        if row["frames_differ"]
    }
    decisions = region_decisions(registrations, dominance_ratio)
    winners = [
        row
        for row in registrations
        if row["region_stage"] == "region_assigned" and decisions[str(row["pair_id"])][0] == "region_winner"
    ]
    rules: dict[str, Callable[[dict[str, Any] | None, dict[str, Any] | None, str, str], bool]] = {
        "base": lambda check, strict, route, side: base_rule(check),
        "route_aware_conf09_degenerate": lambda check, strict, route, side: route_aware_rule(check, route),
        "route_aware_strict_back": route_aware_strict_rule,
    }
    report: dict[str, Any] = {"dominance_ratio": dominance_ratio, "rules": {}}
    for name, rule in rules.items():
        tallies: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        accepted_run: Counter[tuple[str, str]] = Counter()
        checked_run: Counter[tuple[str, str]] = Counter()
        for row in winners:
            key = (stratum(str(row["predicted_route"]), str(row["predicted_label"])), str(row["side"]))
            check = checks_by_side[str(row["side"])].get(str(row["photo_region_id"]))
            if check is None:
                continue
            checked_run[key] += 1
            strict = checks_by_side["strict"].get(str(row["photo_region_id"]))
            ok = rule(check, strict, str(row["predicted_route"]), str(row["side"]))
            accepted_run[key] += ok
            if row["photo_file_location_id"] in frame_differs:
                continue
            pair_label = labels.get(str(row["pair_id"]))
            truth = None
            if pair_label:
                final = pair_label[-1]["label"]
                truth = "good" if final == POPULATED else "bad" if final in {BARE, RENDER} else None
            if truth is None:
                photo = photo_labels.get(str(row["photo_file_location_id"]))
                truth = "good" if photo in PHOTO_GOOD else "bad" if photo in PHOTO_BAD else None
            if truth:
                tallies[key][f"{truth}:{'accept' if ok else 'reject'}"] += 1
        strata = {}
        projected_bad = projected_lo = projected_hi = 0.0
        total_accepted = 0
        for key in sorted(set(tallies) | set(accepted_run)):
            t = tallies[key]
            bad = t["bad:accept"] + t["bad:reject"]
            good = t["good:accept"] + t["good:reject"]
            accepted_labelled = t["bad:accept"] + t["good:accept"]
            contamination = t["bad:accept"] / accepted_labelled if accepted_labelled else None
            low, high = wilson(t["bad:accept"], accepted_labelled)
            n_accepted = accepted_run[key]
            total_accepted += n_accepted
            if contamination is not None:
                projected_bad += contamination * n_accepted
                projected_lo += (low or 0) * n_accepted
                projected_hi += (high or 0) * n_accepted
            strata[f"{key[0]}|{key[1]}"] = {
                "labelled_bad": bad,
                "labelled_good": good,
                "leak": f"{t['bad:accept']}/{bad}",
                "over_rejection": f"{t['good:reject']}/{good}",
                "contamination_among_accepted": [t["bad:accept"], accepted_labelled, contamination, low, high],
                "run_regions_checked": checked_run[key],
                "run_regions_accepted": n_accepted,
                "projected_bad_accepted": None if contamination is None else round(contamination * n_accepted, 1),
                "projected_bad_accepted_wilson95": [None if low is None else round(low * n_accepted, 1), None if high is None else round(high * n_accepted, 1)],
            }
        def set_projection(keep: Callable[[str], bool]) -> dict[str, Any]:
            chosen = {k: v for k, v in strata.items() if keep(k.split("|")[0])}
            accepted = sum(v["run_regions_accepted"] for v in chosen.values())
            labelled = [v for v in chosen.values() if v["contamination_among_accepted"][2] is not None]
            bad = sum(v["projected_bad_accepted"] or 0 for v in labelled)
            low = sum(v["projected_bad_accepted_wilson95"][0] or 0 for v in labelled)
            high = sum(v["projected_bad_accepted_wilson95"][1] or 0 for v in labelled)
            unlabelled = accepted - sum(v["run_regions_accepted"] for v in labelled)
            return {
                "accepted_regions": accepted,
                "accepted_regions_in_strata_without_labels": unlabelled,
                "projected_bad": round(bad, 1),
                "projected_bad_wilson95_stratum_sum": [round(low, 1), round(high, 1)],
                "implied_precision": (1 - bad / accepted) if accepted else None,
                "implied_precision_range": [(1 - high / accepted) if accepted else None, (1 - low / accepted) if accepted else None],
            }

        report["rules"][name] = {
            "sets": {
                "v3_safe_PRIMARY_only": set_projection(lambda s: s == "PRIMARY"),
                "v3_full_all_routes": set_projection(lambda s: True),
            },
            "strata": strata,
            "run_regions_accepted": total_accepted,
            "projected_bad_accepted": round(projected_bad, 1),
            "projected_bad_accepted_wilson95_sum": [round(projected_lo, 1), round(projected_hi, 1)],
            "implied_precision": 1 - projected_bad / total_accepted if total_accepted else None,
            "implied_precision_range": [
                1 - projected_hi / total_accepted if total_accepted else None,
                1 - projected_lo / total_accepted if total_accepted else None,
            ],
            "strata_without_labels_accepted": sum(
                accepted_run[key] for key in accepted_run if not (tallies[key]["bad:accept"] + tallies[key]["good:accept"])
            ),
        }
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registrations", type=Path, required=True)
    parser.add_argument("--checks-f", type=Path, action="append", required=True, help="region checks used for F-side regions (prompt v1)")
    parser.add_argument("--checks-b", type=Path, action="append", required=True, help="region checks used for B-side regions (prompt v2)")
    parser.add_argument("--checks-strict", type=Path, action="append", default=[], help="prompt v1 checks for any region (strict arm)")
    parser.add_argument("--frozen-inputs", type=Path, required=True)
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--exif-dir", type=Path, required=True)
    parser.add_argument("--dominance-ratio", type=float, default=1.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        registrations_path=args.registrations,
        checks_f_paths=args.checks_f,
        checks_b_paths=args.checks_b,
        checks_strict_paths=args.checks_strict,
        frozen_inputs=args.frozen_inputs,
        dev_dir=args.dev_dir,
        exif_dir=args.exif_dir,
        dominance_ratio=args.dominance_ratio,
        output_path=args.output,
    )
    print(json.dumps({name: {k: v for k, v in rule.items() if k != "strata"} for name, rule in result["rules"].items()}, indent=2))


if __name__ == "__main__":
    main()
