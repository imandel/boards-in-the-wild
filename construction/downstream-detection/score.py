#!/usr/bin/env python3
"""Score paper-downstream predictions across the evaluation sets.

`smoke`: val12 AP30 per arm (pipeline check only; consumed development evidence).
`final`: once, over every available arm: primary T, dev-test anchors and FPIC test, with the
paired board bootstrap and the decision rule. Refuses to overwrite its output.

Matching/AP primitives are imported from the frozen Stage-8 scorer `run_evaluation.py`
(SHA-256 b6c6728c...). Because greedy one-to-one matching is per photo, each prediction's
TP/FP/neutral status depends only on higher-scored predictions of its own photo; it is
computed once per photo (in the scorer's stable descending-score order) and the global
ranked curve is re-weighted per bootstrap resample. `final` asserts that this reproduces the
scorer's `average_precision` on the full sets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RUNS = Path("/data/ecad-corpus-runs")
EVALSETS = RUNS / "paper-downstream-evalsets-v1"
SCORER = RUNS / "paper-downstream-evalsets-v1-inputs/scorer/run_evaluation.py"
SCORER_SHA256 = "b6c6728c24f5732795080cc32008aa17f37bd163541d2f5fb650ee7ddfbe34bc"
PREDICTIONS = Path(os.environ.get("PDD_PREDICTIONS_ROOT", str(RUNS / "paper-downstream-eval-v1")))  # override: synthetic dry-run only
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 20260929
PRECISION_LEVEL = 0.80


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scorer():
    if sha256(SCORER) != SCORER_SHA256:
        raise RuntimeError("frozen scorer drift")
    spec = importlib.util.spec_from_file_location("stage8_frozen_scorer", SCORER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load_scorer()


def load_set(name: str) -> dict:
    success = json.loads((EVALSETS / "success.json").read_text())
    truth_path = EVALSETS / f"{name}.truth.json"
    if sha256(truth_path) != success["outputs"][truth_path.name]:
        raise RuntimeError(f"truth drift {name}")
    return json.loads(truth_path.read_text())


def load_predictions(arm: str, name: str) -> list[dict]:
    root = PREDICTIONS / arm / name
    success = json.loads((root / "success.json").read_text())
    if sha256(root / "predictions.jsonl") != success["outputs"]["predictions.jsonl"]:
        raise RuntimeError(f"prediction drift {arm}/{name}")
    photos_path = EVALSETS / f"{name}.photos.json"
    if success["eval_set_sha256"] != sha256(photos_path):
        raise RuntimeError(f"prediction bound to another eval set {arm}/{name}")
    return [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines() if line]


def centre_inside(box, truth) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return truth[0] <= cx <= truth[2] and truth[1] <= cy <= truth[3]


def photo_status(boxes, scores, truths, ignores, rule: str, iou_threshold: float = 0.0):
    """Per-photo greedy one-to-one status in the scorer's stable descending-score order.

    Returns (scores, status, matched_truth_index) with status 1=TP, 0=FP, -1=neutral.
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    used: set[int] = set()
    out_scores, status, matched = [], [], []
    for i in order:
        box = boxes[i]
        best = None
        if rule == "iou":
            best_iou = iou_threshold
            for index, truth in enumerate(truths):
                if index in used:
                    continue
                overlap = S.iou(truth, box)
                if overlap >= best_iou:
                    best_iou, best = overlap, index
        else:  # centre-in-box, nearest truth centre among unmatched containing truths
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            best_d = math.inf
            for index, truth in enumerate(truths):
                if index in used or not centre_inside(box, truth):
                    continue
                d = (cx - (truth[0] + truth[2]) / 2) ** 2 + (cy - (truth[1] + truth[3]) / 2) ** 2
                if d < best_d:
                    best_d, best = d, index
        out_scores.append(scores[i])
        if best is None and S.ignored_prediction(box, ignores):
            status.append(-1)
            matched.append(-1)
        elif best is None:
            status.append(0)
            matched.append(-1)
        else:
            used.add(best)
            status.append(1)
            matched.append(best)
    return out_scores, status, matched


class Curve:
    """All predictions of a set in the scorer's global order, with per-photo statuses."""

    def __init__(self, predictions, truth_by_photo, ignore_by_photo, photo_ids, rule, iou_threshold=0.0):
        self.photo_ids = photo_ids
        index = {p: k for k, p in enumerate(photo_ids)}
        self.n_truth = np.array([len(truth_by_photo[p]) for p in photo_ids], dtype=np.float64)
        per_photo = {}
        for row in predictions:
            per_photo[row["photo_id"]] = photo_status(
                row["boxes_xyxy"], row["scores"], truth_by_photo[row["photo_id"]],
                ignore_by_photo[row["photo_id"]], rule, iou_threshold,
            )
        # global ranking exactly as the scorer: insertion order (prediction rows, boxes) then
        # stable sort by score descending
        ranked = []
        for row in predictions:
            pid = row["photo_id"]
            statuses = dict()
            sc, st, _ = per_photo[pid]
            # map back to original box order for insertion-order tie handling
            order = sorted(range(len(row["scores"])), key=lambda i: row["scores"][i], reverse=True)
            for k, i in enumerate(order):
                statuses[i] = st[k]
            for i, score in enumerate(row["scores"]):
                ranked.append((float(score), index[pid], statuses[i]))
        ranked.sort(key=lambda item: item[0], reverse=True)
        keep = [r for r in ranked if r[2] != -1]
        self.scores = np.array([r[0] for r in keep])
        self.photo = np.array([r[1] for r in keep], dtype=np.int64)
        self.tp = np.array([r[2] for r in keep], dtype=np.float64)
        self.per_photo = per_photo

    def arrays(self, weights):
        w = weights[self.photo]
        cum_tp = np.cumsum(w * self.tp)
        cum_fp = np.cumsum(w * (1 - self.tp))
        total = float(np.dot(weights, self.n_truth))
        recall = cum_tp / total if total else np.zeros_like(cum_tp)
        precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        return recall, precision, w

    def ap(self, weights):
        # 101-point interpolation identical to the frozen scorer: mean over levels of the max
        # precision at recall >= level. Zero-weight entries repeat the previous (recall,
        # precision) or sit at (0, 0) and cannot change either maximum.
        recall, precision, _ = self.arrays(weights)
        if recall.size == 0:
            return 0.0
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        positions = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
        values = np.where(positions < recall.size, envelope[np.minimum(positions, recall.size - 1)], 0.0)
        return float(values.mean())

    def recall_at_precision(self, weights, level=PRECISION_LEVEL):
        recall, precision, _ = self.arrays(weights)
        mask = precision >= level
        return float(recall[mask].max()) if mask.any() else 0.0

    def operating_threshold(self, level=PRECISION_LEVEL):
        weights = np.ones(len(self.photo_ids))
        recall, precision, _ = self.arrays(weights)
        ok = precision >= level
        if not ok.any():
            return None
        best = recall[ok].max()
        index = int(np.flatnonzero(ok & (recall == best))[0])
        return float(self.scores[index])


def truth_maps(content, rule_xyxy=True):
    truth_by_photo = {p["photo_id"]: [] for p in content["photos"]}
    ignore_by_photo = {p["photo_id"]: [] for p in content["photos"]}
    for t in content["truths"]:
        truth_by_photo[t["photo_id"]].append(S.xyxy(t["bbox_xywh"]))
    for r in content["ignores"]:
        ignore_by_photo[r["photo_id"]].append(S.xyxy(r["bbox_xywh"]))
    return truth_by_photo, ignore_by_photo


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def smoke(args) -> None:
    content = load_set("val12_smoke")
    truth_by_photo, ignore_by_photo = truth_maps(content)
    out = {}
    for arm in args.arms:
        preds = load_predictions(arm, "val12_smoke")
        ap30 = S.average_precision(preds, truth_by_photo, ignore_by_photo, 0.30)
        out[arm] = {"val12_ap30": ap30, "smoke_pass": ap30 > 0.05}
    print(json.dumps(out, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


def evaluate_set(name, arms, group_key=None):
    content = load_set(name)
    photo_ids = [p["photo_id"] for p in content["photos"]]
    truth_by_photo, ignore_by_photo = truth_maps(content)
    curves = {}
    for arm in arms:
        preds = load_predictions(arm, name)
        if {r["photo_id"] for r in preds} != set(photo_ids):
            raise RuntimeError(f"prediction photo closure mismatch {arm}/{name}")
        curves[arm] = {
            "iou30": Curve(preds, truth_by_photo, ignore_by_photo, photo_ids, "iou", 0.30),
            "iou50": Curve(preds, truth_by_photo, ignore_by_photo, photo_ids, "iou", 0.50),
            "centre": Curve(preds, truth_by_photo, ignore_by_photo, photo_ids, "centre"),
        }
        # reproduction check against the frozen scorer
        for key, thr in (("iou30", 0.30), ("iou50", 0.50)):
            reference = S.average_precision(preds, truth_by_photo, ignore_by_photo, thr)
            mine = curves[arm][key].ap(np.ones(len(photo_ids)))
            if abs(reference - mine) > 1e-9:
                raise RuntimeError(f"AP reproduction failed {arm}/{name}/{key}: {reference} vs {mine}")
    groups = [p.get(group_key) if group_key else p["photo_id"] for p in content["photos"]]
    return content, photo_ids, truth_by_photo, ignore_by_photo, curves, groups


def metric_table(curves, weights):
    return {
        "ap50": curves["iou50"].ap(weights),
        "ap30": curves["iou30"].ap(weights),
        "centre_r_at_p80": curves["centre"].recall_at_precision(weights),
        "centre_ap": curves["centre"].ap(weights),
        "iou30_r_at_p80": curves["iou30"].recall_at_precision(weights),
        "iou50_r_at_p80": curves["iou50"].recall_at_precision(weights),
    }


def bootstrap(curve_sets, groups, pairs, rng_seed=BOOTSTRAP_SEED):
    unique = sorted(set(groups))
    group_index = np.array([unique.index(g) for g in groups])
    rng = np.random.default_rng(rng_seed)
    draws = rng.integers(0, len(unique), size=(BOOTSTRAP_REPS, len(unique)))
    samples = defaultdict(lambda: defaultdict(list))
    for draw in draws:
        counts = np.bincount(draw, minlength=len(unique)).astype(np.float64)
        weights = counts[group_index]
        values = {arm: metric_table(curves, weights) for arm, curves in curve_sets.items()}
        for arm, table in values.items():
            for metric, value in table.items():
                samples[arm][metric].append(value)
    out = {"per_arm_ci": {}, "differences": {}}
    for arm in curve_sets:
        out["per_arm_ci"][arm] = {m: ci(v) for m, v in samples[arm].items()}
    for left, right in pairs:
        if left in curve_sets and right in curve_sets:
            key = f"{left}-{right}"
            out["differences"][key] = {}
            for metric in samples[left]:
                diff = np.array(samples[left][metric]) - np.array(samples[right][metric])
                out["differences"][key][metric] = {"ci95": ci(diff), "boot_mean": float(diff.mean())}
    return out


def final(args) -> None:
    out_dir = args.output
    if out_dir.exists():
        raise SystemExit(f"final scoring already exists: {out_dir}")
    arms = args.arms
    pairs = [("B-s0", "A-s0"), ("B-s1", "A-s1"), ("C-s0", "A-s0"), ("B-s0", "C-s0")]
    result = {
        "schema_version": "paper-downstream-score/v1",
        "protocol": "experiments/paper_downstream/PROTOCOL.md v1",
        "arms": arms,
        "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED, "unit": "photo=board=family (T, anchors); FPIC board"},
        "scorer_sha256": SCORER_SHA256,
        "evalsets_success_sha256": sha256(EVALSETS / "success.json"),
        "sets": {},
    }
    # primary T
    content, photo_ids, truth_by_photo, ignore_by_photo, curves, groups = evaluate_set("primary_T", arms)
    ones = np.ones(len(photo_ids))
    point = {arm: metric_table(c, ones) for arm, c in curves.items()}
    boot = bootstrap(curves, groups, pairs)
    # point differences
    point_diff = {}
    for left, right in pairs:
        if left in point and right in point:
            point_diff[f"{left}-{right}"] = {m: point[left][m] - point[right][m] for m in point[left]}
    # operating thresholds, size bins, per-class
    thresholds = {arm: c["iou30"].operating_threshold() for arm, c in curves.items()}
    size_recall, class_recall = {}, {}
    truths_flat = content["truths"]
    by_photo_truth_rows = defaultdict(list)
    for t in truths_flat:
        by_photo_truth_rows[t["photo_id"]].append(t)
    for arm, c in curves.items():
        thr = thresholds[arm]
        hit = Counter()
        tot_size, hit_size, tot_cls, hit_cls = Counter(), Counter(), Counter(), Counter()
        for pid in photo_ids:
            sc, st, matched = c["iou30"].per_photo[pid]
            matched_ok = {m for s, x, m in zip(sc, st, matched) if x == 1 and thr is not None and s >= thr}
            for index, t in enumerate(by_photo_truth_rows[pid]):
                sb = S.size_bin(S.xyxy(t["bbox_xywh"]))
                tot_size[sb] += 1
                cls = t["reference_prefix"]
                if cls:
                    tot_cls[cls] += 1
                if index in matched_ok:
                    hit_size[sb] += 1
                    if cls:
                        hit_cls[cls] += 1
        size_recall[arm] = {k: [hit_size[k], tot_size[k]] for k in sorted(tot_size)}
        class_recall[arm] = {k: [hit_cls[k], tot_cls[k]] for k in sorted(tot_cls) if tot_cls[k] >= 30}
    rule = decision(boot["differences"].get("B-s0-A-s0"), point_diff.get("B-s1-A-s1"))
    result["sets"]["primary_T"] = {
        "photos": len(photo_ids), "truths": len(truths_flat), "ignores": len(content["ignores"]),
        "point": point, "point_differences": point_diff, "bootstrap": boot,
        "operating_threshold_iou30_p80": thresholds,
        "recall_by_size_at_operating_point_iou30": size_recall,
        "recall_by_class_train36_at_operating_point_iou30": class_recall,
        "decision": rule,
    }
    # anchors: recall at the arm's T operating threshold
    acontent = load_set("anchors_devtest")
    a_ids = [p["photo_id"] for p in acontent["photos"]]
    a_truth, a_ignore = truth_maps(acontent)
    anchor = {"photos": len(a_ids), "truths": len(acontent["truths"]), "point": {}, "ci95": {}, "differences": {}}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(a_ids), size=(BOOTSTRAP_REPS, len(a_ids)))
    weight_draws = np.array([np.bincount(d, minlength=len(a_ids)) for d in draws], dtype=np.float64)
    per_arm_hits = {}
    for arm in arms:
        thr = thresholds[arm]
        preds = load_predictions(arm, "anchors_devtest")
        if {r["photo_id"] for r in preds} != set(a_ids):
            raise RuntimeError("anchor prediction closure mismatch")
        kept = [
            {"photo_id": r["photo_id"],
             "boxes_xyxy": [b for b, s in zip(r["boxes_xyxy"], r["scores"]) if thr is not None and s >= thr],
             "scores": [s for s in r["scores"] if thr is not None and s >= thr]}
            for r in preds
        ]
        hits = {}
        for key, rule_name, iou_thr in (("iou30", "iou", 0.30), ("iou50", "iou", 0.50), ("centre", "centre", 0.0)):
            per_photo = np.zeros(len(a_ids))
            for row in kept:
                _, st, _ = photo_status(row["boxes_xyxy"], row["scores"], a_truth[row["photo_id"]], [], rule_name, iou_thr)
                per_photo[a_ids.index(row["photo_id"])] = sum(x == 1 for x in st)
            hits[key] = per_photo
        n = np.array([len(a_truth[p]) for p in a_ids], dtype=np.float64)
        per_arm_hits[arm] = hits
        anchor["point"][arm] = {k: float(v.sum() / n.sum()) for k, v in hits.items()}
        anchor["ci95"][arm] = {k: ci((weight_draws @ v) / (weight_draws @ n)) for k, v in hits.items()}
        anchor["n"] = n.tolist()
    for left, right in pairs:
        if left in per_arm_hits and right in per_arm_hits:
            n = np.array(anchor["n"])
            anchor["differences"][f"{left}-{right}"] = {
                k: {"point": float((per_arm_hits[left][k].sum() - per_arm_hits[right][k].sum()) / n.sum()),
                    "ci95": ci((weight_draws @ per_arm_hits[left][k] - weight_draws @ per_arm_hits[right][k]) / (weight_draws @ n))}
                for k in per_arm_hits[left]
            }
    anchor["thresholds"] = thresholds
    result["sets"]["anchors_devtest"] = anchor
    # FPIC control, board bootstrap
    fcontent, f_ids, _, _, fcurves, fgroups = evaluate_set("fpic_test", arms, group_key="family_id")
    fones = np.ones(len(f_ids))
    fpoint = {arm: metric_table(c, fones) for arm, c in fcurves.items()}
    fboot = bootstrap(fcurves, fgroups, pairs)
    b_a = fboot["differences"].get("B-s0-A-s0")
    result["sets"]["fpic_test"] = {
        "photos": len(f_ids), "boards": len(set(fgroups)), "truths": len(fcontent["truths"]),
        "point": fpoint,
        "point_differences": {f"{l}-{r}": {m: fpoint[l][m] - fpoint[r][m] for m in fpoint[l]} for l, r in pairs if l in fpoint and r in fpoint},
        "bootstrap": fboot,
        "fpic_non_degradation_B0_vs_A0": (None if b_a is None else b_a["ap50"]["ci95"][0] >= -0.02),
    }
    out_dir.mkdir(parents=True)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out_dir / "success.json").write_text(json.dumps({"summary.json": sha256(out_dir / "summary.json"), "score_py_sha256": sha256(Path(__file__))}, indent=2) + "\n")
    print(json.dumps({"decision": rule, "primary_point": point, "primary_diff": boot["differences"]}, indent=2))


def decision(b_minus_a, seed1_point):
    if b_minus_a is None:
        return {"outcome": "no_result", "reason": "B-s0 or A-s0 missing"}
    ap30 = b_minus_a["ap30"]["ci95"]
    centre = b_minus_a["centre_r_at_p80"]["ci95"]
    above = [ap30[0] > 0, centre[0] > 0]
    below = [ap30[1] < 0, centre[1] < 0]
    if all(above):
        outcome = "improvement"
    elif all(below):
        outcome = "B_worse"
    elif any(above) or any(below):
        outcome = "mixed"
    else:
        outcome = "null"
    qualifier = None
    if seed1_point is not None and outcome in {"improvement", "B_worse"}:
        sign = 1 if outcome == "improvement" else -1
        if seed1_point["ap30"] * sign < 0 or seed1_point["centre_r_at_p80"] * sign < 0:
            qualifier = "not robust to seed"
    return {"outcome": outcome, "ap30_ci95": ap30, "centre_r_at_p80_ci95": centre, "seed_qualifier": qualifier,
            "seed1_available": seed1_point is not None}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--output", type=Path)
    f = sub.add_parser("final")
    f.add_argument("--arms", nargs="+", required=True)
    f.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o007)
    smoke(args) if args.command == "smoke" else final(args)


if __name__ == "__main__":
    main()
