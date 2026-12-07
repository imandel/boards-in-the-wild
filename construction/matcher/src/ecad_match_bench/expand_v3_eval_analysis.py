"""match-expand-v3 evaluation: progress, blinded adjudication queue, final precision.

Reads the three append-only reviewer decision roots (latest revision per subject), never
writes into them.

``progress``      labelled / 600 per reviewer.
``adjudication``  (all three complete) subjects whose three raw labels are not identical go
                  to a blinded adjudication queue: review_id, overview_uri, status, order only
                  (earlier votes hidden), deterministic order; unanimous subjects are final.
``precision``     final label = unanimous raw label, else the adjudicated label (latest
                  revision in the adjudication root). Primary endpoint (decision 0023, strict):
                  ``correct_populated_board_instance``; every other label, unclear included,
                  is a failure. Headline = v3-safe subsample (``in_v3_safe``; self-weighting),
                  secondary = all 600 (v3-full). Wilson 95% intervals; per format x side;
                  failure breakdown; raw agreement, Fleiss kappa and Gwet AC1 (binary strict
                  endpoint and 9-way labels) before adjudication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

GOOD = "correct_populated_board_instance"
REVIEWERS = ("im334_v3_eval_r1", "paper_reviewer_b", "paper_reviewer_c")
SEED = "match-expand-v3-adjudication-v1"


def latest(decisions_root: Path) -> dict[str, dict[str, Any]]:
    path = decisions_root / "decisions.jsonl"
    result: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        previous = result.get(row["subject_id"])
        if previous is None or int(row["revision"]) > int(previous["revision"]):
            result[row["subject_id"]] = row
    return result


def wilson(successes: int, total: int, z: float = 1.959964) -> list[float | None]:
    if not total:
        return [None, None]
    phat = successes / total
    denominator = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total))
    return [(centre - margin) / denominator, (centre + margin) / denominator]


def fleiss_and_gwet(ratings: list[list[str]]) -> dict[str, float | None]:
    categories = sorted({label for row in ratings for label in row})
    n_raters = len(ratings[0])
    subjects = len(ratings)
    p_bar = 0.0
    totals = Counter()
    for row in ratings:
        counts = Counter(row)
        totals.update(counts)
        p_bar += (sum(c * c for c in counts.values()) - n_raters) / (n_raters * (n_raters - 1))
    p_bar /= subjects
    p_j = {c: totals[c] / (subjects * n_raters) for c in categories}
    p_e_fleiss = sum(v * v for v in p_j.values())
    q = len(categories)
    p_e_gwet = sum(v * (1 - v) for v in p_j.values()) / (q - 1) if q > 1 else 0.0
    kappa = (p_bar - p_e_fleiss) / (1 - p_e_fleiss) if p_e_fleiss < 1 else None
    ac1 = (p_bar - p_e_gwet) / (1 - p_e_gwet) if p_e_gwet < 1 else None
    return {"observed_agreement": p_bar, "fleiss_kappa": kappa, "gwet_ac1": ac1, "categories": q}


def progress(reviews: Path) -> dict[str, Any]:
    return {reviewer: len(latest(reviews / reviewer / "decisions")) for reviewer in REVIEWERS}


def adjudication(*, cohort: Path, reviews: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        return json.loads((output_dir / "summary.json").read_text())
    assignment = pq.read_table(cohort / "reviewer1_assignment.parquet").to_pylist()
    subjects = [row["review_id"] for row in assignment]
    raw = {reviewer: latest(reviews / reviewer / "decisions") for reviewer in REVIEWERS}
    missing = {reviewer: len(set(subjects) - set(values)) for reviewer, values in raw.items()}
    if any(missing.values()):
        raise ValueError(f"reviews incomplete: {missing}")
    uri = {row["review_id"]: row["overview_uri"] for row in assignment}
    disagreements = sorted(
        (subject for subject in subjects if len({raw[r][subject]["label"] for r in REVIEWERS}) > 1),
        key=lambda subject: hashlib.sha256(f"{SEED}\0{subject}".encode()).hexdigest(),
    )
    output_dir.mkdir(parents=True)
    queue = [
        {"review_id": subject, "overview_uri": uri[subject], "review_status": "unresolved", "review_order": index}
        for index, subject in enumerate(disagreements, 1)
    ]
    pq.write_table(pa.Table.from_pylist(queue), output_dir / "adjudication_assignment.parquet")
    snapshot = []
    for reviewer in REVIEWERS:
        for subject, row in sorted(raw[reviewer].items()):
            snapshot.append({"reviewer_id": reviewer, "subject_id": subject, "label": row["label"], "revision": int(row["revision"]), "decision_id": row["decision_id"]})
    pq.write_table(pa.Table.from_pylist(snapshot), output_dir / "raw_labels_snapshot.parquet")
    summary = {
        "schema_version": "match-expand-v3-adjudication-queue/v1",
        "subjects": len(subjects),
        "unanimous": len(subjects) - len(disagreements),
        "to_adjudicate": len(disagreements),
        "blinding": "queue carries review_id, overview_uri, review_status, review_order only; earlier votes hidden",
        "raw_snapshot_sha256": hashlib.sha256((output_dir / "raw_labels_snapshot.parquet").read_bytes()).hexdigest(),
        "queue_sha256": hashlib.sha256((output_dir / "adjudication_assignment.parquet").read_bytes()).hexdigest(),
        "decision_logs_sha256": {r: hashlib.sha256((reviews / r / "decisions/decisions.jsonl").read_bytes()).hexdigest() for r in REVIEWERS},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def precision(*, cohort: Path, reviews: Path, adjudication_dir: Path, adjudicator_root: Path, output_dir: Path) -> dict[str, Any]:
    candidates = {row["review_id"]: row for row in pq.read_table(cohort / "evaluation_candidates.parquet").to_pylist()}
    raw_rows = pq.read_table(adjudication_dir / "raw_labels_snapshot.parquet").to_pylist()
    raw: dict[str, dict[str, str]] = {}
    for row in raw_rows:
        raw.setdefault(row["subject_id"], {})[row["reviewer_id"]] = row["label"]
    queue = {row["review_id"] for row in pq.read_table(adjudication_dir / "adjudication_assignment.parquet").to_pylist()}
    adjudicated = latest(adjudicator_root)
    missing = queue - set(adjudicated)
    if missing:
        raise ValueError(f"adjudication incomplete: {len(missing)} subjects")
    finals = []
    for subject, row in sorted(candidates.items()):
        labels = raw[subject]
        final = adjudicated[subject]["label"] if subject in queue else next(iter(set(labels.values())))
        finals.append(
            {
                "review_id": subject,
                "mapping_id": row["mapping_id"],
                "pair_id": row["pair_id"],
                "format_group": row["format_group"],
                "side": row["side"],
                "in_v3_safe": bool(row["in_v3_safe"]),
                "predicted_route": row["predicted_route"],
                "attempt_origin": row.get("attempt_origin"),
                "roma_gpu_model": row.get("roma_gpu_model"),
                **{f"label_{reviewer}": labels[reviewer] for reviewer in REVIEWERS},
                "raw_unanimous": subject not in queue,
                "final_label": final,
                "strict_good": final == GOOD,
            }
        )

    def rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        good = sum(row["strict_good"] for row in rows)
        low, high = wilson(good, len(rows))
        return {"n": len(rows), "strict_good": good, "precision": good / len(rows) if rows else None, "wilson95": [low, high]}

    safe = [row for row in finals if row["in_v3_safe"]]
    ratings_binary = [["good" if raw[s][r] == GOOD else "fail" for r in REVIEWERS] for s in sorted(raw)]
    ratings_full = [[raw[s][r] for r in REVIEWERS] for s in sorted(raw)]
    pairwise = {}
    for i, first in enumerate(REVIEWERS):
        for second in REVIEWERS[i + 1 :]:
            agree = sum(raw[s][first] == raw[s][second] for s in raw)
            agree_binary = sum((raw[s][first] == GOOD) == (raw[s][second] == GOOD) for s in raw)
            pairwise[f"{first}|{second}"] = {"exact": agree / len(raw), "strict_binary": agree_binary / len(raw)}
    result = {
        "schema_version": "match-expand-v3-evaluation-result/v1",
        "headline_v3_safe": rate(safe),
        "secondary_v3_full_all_600": rate(finals),
        "v3_safe_by_format_side": {f"{f}|{s}": rate([r for r in safe if r["format_group"] == f and r["side"] == s]) for f, s in sorted({(r["format_group"], r["side"]) for r in safe})},
        "v3_full_by_format_side": {f"{f}|{s}": rate([r for r in finals if r["format_group"] == f and r["side"] == s]) for f, s in sorted({(r["format_group"], r["side"]) for r in finals})},
        "failure_breakdown_v3_safe": dict(Counter(r["final_label"] for r in safe if not r["strict_good"])),
        "failure_breakdown_all": dict(Counter(r["final_label"] for r in finals if not r["strict_good"])),
        "by_attempt_origin": {k: rate([r for r in finals if r["attempt_origin"] == k]) for k in sorted({str(r["attempt_origin"]) for r in finals})},
        "by_roma_gpu_model": {k: rate([r for r in finals if r["roma_gpu_model"] == k]) for k in sorted({str(r["roma_gpu_model"]) for r in finals})},
        "raw_unanimous": sum(r["raw_unanimous"] for r in finals),
        "agreement_before_adjudication": {
            "pairwise": pairwise,
            "binary_strict": fleiss_and_gwet(ratings_binary),
            "nine_way": fleiss_and_gwet(ratings_full),
        },
        "estimator_note": "proportional allocation over v3-full format x side strata: every mapping had the same inclusion probability, so sample proportions are the corpus estimates without reweighting",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(finals), output_dir / "final_labels.parquet")
    (output_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def promote(*, cohort: Path, reviews: Path, adjudication_dir: Path, adjudicator_root: Path, output_dir: Path, code_revision: str) -> dict[str, Any]:
    """Compute the final result into a staging dir and promote it atomically with checksums."""
    import os
    import shutil

    if output_dir.exists():
        return json.loads((output_dir / "success.json").read_text())
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    result = precision(cohort=cohort, reviews=reviews, adjudication_dir=adjudication_dir, adjudicator_root=adjudicator_root, output_dir=stage)
    shutil.copyfile(adjudication_dir / "raw_agreement.json", stage / "raw_agreement.json")
    shutil.copyfile(adjudication_dir / "raw_labels_snapshot.parquet", stage / "raw_labels_snapshot.parquet")
    shutil.copyfile(adjudicator_root / "decisions.jsonl", stage / "adjudication_decisions.jsonl")

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    inputs = {
        "cohort_success": digest(cohort / "success.json"),
        "evaluation_candidates": digest(cohort / "evaluation_candidates.parquet"),
        **{f"decisions:{r}": digest(reviews / r / "decisions/decisions.jsonl") for r in REVIEWERS},
        "adjudication_queue": digest(adjudication_dir / "adjudication_assignment.parquet"),
        "adjudication_decisions": digest(adjudicator_root / "decisions.jsonl"),
    }
    names = ["final_labels.parquet", "result.json", "raw_agreement.json", "raw_labels_snapshot.parquet", "adjudication_decisions.jsonl"]
    success = {
        "schema_version": "match-expand-v3-evaluation-result/v1-success",
        "headline_v3_safe": result["headline_v3_safe"],
        "secondary_v3_full": result["secondary_v3_full_all_600"],
        "inputs": inputs,
        "code_revision": code_revision,
        "outputs": {name: digest(stage / name) for name in names},
    }
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("progress")
    one.add_argument("--reviews", type=Path, required=True)
    two = sub.add_parser("adjudication")
    three = sub.add_parser("precision")
    four = sub.add_parser("promote")
    four.add_argument("--cohort", type=Path, required=True)
    four.add_argument("--reviews", type=Path, required=True)
    four.add_argument("--adjudication-dir", type=Path, required=True)
    four.add_argument("--adjudicator-root", type=Path, required=True)
    four.add_argument("--output-dir", type=Path, required=True)
    four.add_argument("--code-revision", required=True)
    for item in (two, three):
        item.add_argument("--cohort", type=Path, required=True)
        item.add_argument("--reviews", type=Path, required=True)
        item.add_argument("--output-dir", type=Path, required=True)
    three.add_argument("--adjudication-dir", type=Path, required=True)
    three.add_argument("--adjudicator-root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "progress":
        result = progress(args.reviews)
    elif args.command == "promote":
        result = promote(
            cohort=args.cohort, reviews=args.reviews, adjudication_dir=args.adjudication_dir,
            adjudicator_root=args.adjudicator_root, output_dir=args.output_dir, code_revision=args.code_revision,
        )
    elif args.command == "adjudication":
        result = adjudication(cohort=args.cohort, reviews=args.reviews, output_dir=args.output_dir)
    else:
        result = precision(cohort=args.cohort, reviews=args.reviews, adjudication_dir=args.adjudication_dir, adjudicator_root=args.adjudicator_root, output_dir=args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
