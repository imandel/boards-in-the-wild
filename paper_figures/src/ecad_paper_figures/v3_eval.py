"""Camera-ready v3 evaluation macros from match-expand's frozen evaluation result.

Reads ``match-expand-v3-evaluation-result-v1`` (result.json, raw_agreement.json,
raw_labels_snapshot.parquet, final_labels.parquet), checks the reported numbers against the
per-rater and final labels, and adds positive/negative specific agreement, PABAK and the
front/back precision split with Wilson 95% intervals.

    python -m ecad_paper_figures.v3_eval --config configs/camera_ready_eval_v3.json \
        --output /data/ecad-corpus-runs/paper-cr-v3-eval-v1
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .cr_common import code_revision, promote, verify_inputs, write_json, write_macros

VERSION = "paper-cr-v3-eval/v1"
GOOD = "correct_populated_board_instance"
FAILURE_GROUPS = {
    "wrong_board_or_revision": "WrongBoard",
    "wrong_side": "WrongSide",
    "bad_homography": "BadRegistration",
    "correct_identity_bare_or_unpopulated": "Bare",
}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _eq(label: str, left: Any, right: Any, tol: float = 1e-9) -> None:
    same = abs(left - right) <= tol if isinstance(left, float) or isinstance(right, float) else left == right
    if not same:
        raise ValueError(f"check failed: {label}: {left} != {right}")


def compute(inputs: dict[str, dict[str, str]]) -> dict[str, Any]:
    result = json.loads(Path(inputs["result"]["path"]).read_text())
    agreement = json.loads(Path(inputs["raw_agreement"]["path"]).read_text())
    raw = pq.read_table(inputs["raw_labels"]["path"]).to_pylist()
    final = pq.read_table(inputs["final_labels"]["path"]).to_pylist()
    raters = sorted({r["reviewer_id"] for r in raw})
    labels: dict[str, dict[str, str]] = {}
    revisions = Counter()
    for r in raw:
        labels.setdefault(r["subject_id"], {})[r["reviewer_id"]] = r["label"]
        if int(r["revision"]) > 1:
            revisions[r["reviewer_id"]] += 1
    subjects = sorted(labels)
    good = {s: {rid: labels[s][rid] == GOOD for rid in raters} for s in subjects}
    out: dict[str, Any] = {"raters": raters, "subjects": len(subjects), "revised_labels_by_rater": dict(revisions)}
    unanimous = [s for s in subjects if len(set(good[s].values())) == 1]
    out["unanimous"] = len(unanimous)
    out["unanimous_failures"] = sum(1 for s in unanimous if not any(good[s].values()))
    out["flagged_failures_by_rater"] = {rid: sum(1 for s in subjects if not good[s][rid]) for rid in raters}
    pairs = {}
    for a, b in itertools.combinations(raters, 2):
        both_good = sum(1 for s in subjects if good[s][a] and good[s][b])
        both_fail = sum(1 for s in subjects if not good[s][a] and not good[s][b])
        disagree = len(subjects) - both_good - both_fail
        pairs[f"{a}|{b}"] = {
            "observed": (both_good + both_fail) / len(subjects),
            "positive_agreement": 2 * both_good / (2 * both_good + disagree),
            "negative_agreement": 2 * both_fail / (2 * both_fail + disagree) if both_fail + disagree else None,
        }
    out["pairwise"] = pairs
    mean = lambda key: sum(p[key] for p in pairs.values()) / len(pairs)  # noqa: E731
    out["mean_pairwise_observed"] = mean("observed")
    out["mean_positive_agreement"] = mean("positive_agreement")
    out["mean_negative_agreement"] = mean("negative_agreement")
    out["pabak"] = 2 * out["mean_pairwise_observed"] - 1
    a600 = agreement["all_600"]
    _eq("unanimous", out["unanimous"], a600["unanimous_strict_binary"])
    _eq("mean pairwise binary", out["mean_pairwise_observed"], a600["mean_pairwise_strict_binary"])
    for rid in raters:
        _eq(f"flags {rid}", len(subjects) - out["flagged_failures_by_rater"][rid], a600["per_rater_strict_good"][rid])
    out["gwet_ac1_binary"] = a600["binary_strict"]["gwet_ac1"]
    out["fleiss_kappa_binary_not_for_text"] = a600["binary_strict"]["fleiss_kappa"]
    # Adjudication and the final labels.
    by_id = {f["review_id"]: f for f in final}
    adjudicated = [s for s in subjects if s not in unanimous]
    out["adjudicated"] = len(adjudicated)
    out["adjudicated_valid"] = sum(1 for s in adjudicated if by_id[s]["strict_good"])
    out["adjudicated_failures"] = out["adjudicated"] - out["adjudicated_valid"]
    out["adjudicated_failure_reasons"] = dict(Counter(by_id[s]["final_label"] for s in adjudicated if not by_id[s]["strict_good"]))
    for name, rows in (("safe", [f for f in final if f["in_v3_safe"]]), ("full", final)):
        n, k = len(rows), sum(1 for f in rows if f["strict_good"])
        block: dict[str, Any] = {"n": n, "good": k, "precision": k / n, "wilson95": wilson(k, n)}
        for side in ("F", "B"):
            sub = [f for f in rows if f["side"] == side]
            ks = sum(1 for f in sub if f["strict_good"])
            block[side] = {"n": len(sub), "good": ks, "precision": ks / len(sub), "wilson95": wilson(ks, len(sub))}
        block["failures"] = dict(Counter(f["final_label"] for f in rows if not f["strict_good"]))
        out[name] = block
    head = result["headline_v3_safe"]
    _eq("safe n", out["safe"]["n"], head["n"])
    _eq("safe good", out["safe"]["good"], head["strict_good"])
    _eq("full good", out["full"]["good"], result["secondary_v3_full_all_600"]["strict_good"])
    _eq("safe wilson low", out["safe"]["wilson95"][0], head["wilson95"][0], 1e-6)
    _eq("safe failures", out["safe"]["failures"], result["failure_breakdown_v3_safe"])
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def macros(c: dict[str, Any]) -> dict[str, str]:
    s, f = c["safe"], c["full"]
    flags = [c["flagged_failures_by_rater"][r] for r in c["raters"]]
    m = {
        "nPaperEvaluationMappings": f"{f['n']:,}",
        "nPaperEvaluationSafeMappings": f"{s['n']:,}",
        "nEvaluationStrictValid": f"{s['good']:,}",
        "pEvaluationPrecision": pct(s["precision"]),
        "pEvaluationWilsonLower": pct(s["wilson95"][0]),
        "pEvaluationWilsonUpper": pct(s["wilson95"][1]),
        "nEvaluationStrictValidFull": f"{f['good']:,}",
        "pEvaluationPrecisionFull": pct(f["precision"]),
        "pEvaluationWilsonLowerFull": pct(f["wilson95"][0]),
        "pEvaluationWilsonUpperFull": pct(f["wilson95"][1]),
        "nEvaluationSevereErrors": f"{s['n'] - s['good']:,}",
    }
    for side, word in (("F", "Front"), ("B", "Back")):
        m[f"nEvaluation{word}Valid"] = f"{s[side]['good']:,}"
        m[f"nEvaluation{word}Mappings"] = f"{s[side]['n']:,}"
        m[f"pEvaluation{word}Precision"] = pct(s[side]["precision"])
        m[f"pEvaluation{word}WilsonLower"] = pct(s[side]["wilson95"][0])
        m[f"pEvaluation{word}WilsonUpper"] = pct(s[side]["wilson95"][1])
    for label, name in FAILURE_GROUPS.items():
        key = "nEvaluationBareFailures" if name == "Bare" else f"nEvaluation{name}"
        m[key] = f"{s['failures'].get(label, 0):,}"
    m.update({
        "nEvaluationUnanimous": f"{c['unanimous']:,}",
        "pEvaluationUnanimous": pct(c["unanimous"] / c["subjects"]),
        "nEvaluationUnanimousFailures": f"{c['unanimous_failures']:,}",
        "pEvaluationMeanPairwiseAgreement": pct(c["mean_pairwise_observed"]),
        "fEvaluationGwetACOne": f"{c['gwet_ac1_binary']:.2f}",
        "fEvaluationPabak": f"{c['pabak']:.2f}",
        "fEvaluationPositiveAgreement": f"{c['mean_positive_agreement']:.2f}",
        "fEvaluationNegativeAgreement": f"{c['mean_negative_agreement']:.2f}",
        "nEvaluationRaterFlagsLow": f"{min(flags):,}",
        "nEvaluationRaterFlagsMid": f"{sorted(flags)[1]:,}",
        "nEvaluationRaterFlagsHigh": f"{max(flags):,}",
        "nEvaluationAdjudicated": f"{c['adjudicated']:,}",
        "nEvaluationAdjudicatedValid": f"{c['adjudicated_valid']:,}",
        "nEvaluationAdjudicatedFailures": f"{c['adjudicated_failures']:,}",
        "fEvaluationFleissKappaNotForText": f"{c['fleiss_kappa_binary_not_for_text']:.2f}",
    })
    return m


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    verified = verify_inputs(config["inputs"])
    request = {"schema_version": VERSION, "config_name": config["name"], "inputs": verified}

    def build(tmp: Path) -> dict[str, Any]:
        counts = compute(config["inputs"])
        write_json(tmp / "v3_eval.json", counts)
        write_macros(tmp / "numbers_v3_eval.tex", macros(counts), f"Generated by {VERSION}; do not edit by hand.")
        return {"code_revision": code_revision(Path(__file__).parent), "checks": "all passed"}

    print(json.dumps(promote(args.output, request, build), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
