"""Freeze three completed reviewer logs and compute pre-adjudication agreement."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "stage7-paper-agreement/v1"
TASK_ID = "stage7_paper_evaluation_v1"
STRICT_GOOD = "correct_populated_board_instance"
BOOTSTRAP_SEED = "stage7-paper-agreement-v1/stratified-bootstrap/v1"
DEFAULT_BOOTSTRAP_REPLICATES = 10_000
REVIEW_FILES = ("decisions.jsonl", "decisions.parquet", "session.json", "status.json")

IDENTITY_NONPRIMARY = frozenset(
    {
        "correct_identity_bare_or_unpopulated",
        "correct_identity_render_or_ecad_image",
        "correct_registration_population_unclear",
    }
)
IDENTITY_OR_REGISTRATION_FAILURE = frozenset(
    {
        "wrong_side",
        "wrong_board_or_revision",
        "bad_homography",
        "no_visible_candidate_board",
    }
)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return value


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _percentile(values: list[float], probability: float) -> float | None:
    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        return None
    position = probability * (len(finite) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return finite[lower]
    fraction = position - lower
    return finite[lower] * (1 - fraction) + finite[upper] * fraction


def _wilson_interval(successes: int, total: int) -> tuple[float | None, float | None]:
    if total < 1:
        return None, None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, center - half), min(1.0, center + half)


def _cohen_kappa(
    first: list[str], second: list[str], categories: tuple[str, ...]
) -> dict[str, float | None]:
    if len(first) != len(second) or not first:
        raise ValueError("Cohen's kappa requires equally sized nonempty ratings")
    total = len(first)
    observed = sum(left == right for left, right in zip(first, second, strict=True)) / total
    first_counts = Counter(first)
    second_counts = Counter(second)
    expected = sum(
        (first_counts[category] / total) * (second_counts[category] / total)
        for category in categories
    )
    return {
        "observed_agreement": observed,
        "chance_agreement": expected,
        "estimate": _safe_ratio(observed - expected, 1 - expected),
    }


def _gwet_ac1_pair(
    first: list[str], second: list[str], categories: tuple[str, ...]
) -> dict[str, float | None]:
    if len(first) != len(second) or not first:
        raise ValueError("Gwet's AC1 requires equally sized nonempty ratings")
    total = len(first)
    observed = sum(left == right for left, right in zip(first, second, strict=True)) / total
    pooled = Counter(first)
    pooled.update(second)
    category_count = len(categories)
    expected = 0.0
    if category_count > 1:
        expected = sum(
            (pooled[category] / (2 * total)) * (1 - pooled[category] / (2 * total))
            for category in categories
        ) / (category_count - 1)
    return {
        "observed_agreement": observed,
        "chance_agreement": expected,
        "estimate": _safe_ratio(observed - expected, 1 - expected),
    }


def _multi_rater_metrics(
    ratings: list[list[str]], categories: tuple[str, ...]
) -> dict[str, float | None]:
    if not ratings or not ratings[0]:
        raise ValueError("multi-rater agreement requires nonempty ratings")
    raters = len(ratings[0])
    if raters < 2 or any(len(row) != raters for row in ratings):
        raise ValueError("multi-rater agreement requires a fixed number of at least two raters")
    pair_denominator = raters * (raters - 1)
    item_agreements = []
    pooled: Counter[str] = Counter()
    unanimous = 0
    for row in ratings:
        counts = Counter(row)
        pooled.update(row)
        item_agreements.append(
            sum(count * (count - 1) for count in counts.values()) / pair_denominator
        )
        unanimous += len(counts) == 1
    observed = sum(item_agreements) / len(item_agreements)
    total_ratings = len(ratings) * raters
    fleiss_expected = sum((pooled[category] / total_ratings) ** 2 for category in categories)
    category_count = len(categories)
    gwet_expected = 0.0
    if category_count > 1:
        gwet_expected = sum(
            (pooled[category] / total_ratings) * (1 - pooled[category] / total_ratings)
            for category in categories
        ) / (category_count - 1)
    expected_disagreement = 1 - sum(
        pooled[category] * (pooled[category] - 1)
        for category in categories
    ) / (total_ratings * (total_ratings - 1))
    observed_disagreement = 1 - observed
    return {
        "mean_pairwise_observed_agreement": observed,
        "fleiss_kappa": _safe_ratio(observed - fleiss_expected, 1 - fleiss_expected),
        "gwet_ac1": _safe_ratio(observed - gwet_expected, 1 - gwet_expected),
        "krippendorff_alpha_nominal": (
            1 - observed_disagreement / expected_disagreement
            if expected_disagreement != 0
            else None
        ),
        "unanimous_fraction": unanimous / len(ratings),
        "fleiss_chance_agreement": fleiss_expected,
        "gwet_chance_agreement": gwet_expected,
    }


def _endpoint_label(label: str) -> str:
    return "strict_good" if label == STRICT_GOOD else "conservative_failure"


def _family_label(label: str) -> str:
    if label == STRICT_GOOD:
        return "strict_good"
    if label in IDENTITY_NONPRIMARY:
        return "correct_identity_nonprimary"
    if label in IDENTITY_OR_REGISTRATION_FAILURE:
        return "identity_side_or_registration_failure"
    if label == "unclear":
        return "unclear"
    raise ValueError(f"label is not covered by the family collapse: {label}")


def _load_review_spec(path: Path) -> tuple[str, ...]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("spec_id") != "stage7-paper-evaluation-v1":
        raise ValueError("unexpected paper-evaluation review spec")
    labels = tuple(str(row["value"]) for row in value["labels"])
    if len(labels) != len(set(labels)) or STRICT_GOOD not in labels:
        raise ValueError("paper-evaluation review labels are invalid")
    required = {STRICT_GOOD, *IDENTITY_NONPRIMARY, *IDENTITY_OR_REGISTRATION_FAILURE, "unclear"}
    if set(labels) != required:
        raise ValueError("paper-evaluation ontology differs from the frozen nine-label ontology")
    return labels


def _read_final_decisions(
    *,
    alias: str,
    decisions_root: Path,
    expected_subjects: set[str],
    allowed_labels: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    for name in REVIEW_FILES:
        if not (decisions_root / name).is_file():
            raise FileNotFoundError(decisions_root / name)
    records = []
    seen_ids = set()
    reviewer_ids = set()
    with (decisions_root / "decisions.jsonl").open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank decision event at {alias}:{line_number}")
            row = json.loads(line)
            decision_id = str(row["decision_id"])
            if decision_id in seen_ids:
                raise ValueError(f"duplicate decision ID in {alias}: {decision_id}")
            seen_ids.add(decision_id)
            reviewer_ids.add(str(row["reviewer_id"]))
            if row.get("schema_version") != "review-decision/v1":
                raise ValueError(f"unexpected decision schema in {alias}")
            if row.get("task_id") != TASK_ID:
                raise ValueError(f"unexpected task in {alias}")
            if str(row["label"]) not in allowed_labels:
                raise ValueError(f"unknown label in {alias}: {row['label']}")
            if row.get("conflict_status") == "open":
                raise ValueError(f"unresolved within-reviewer conflict in {alias}")
            records.append(row)
    if len(reviewer_ids) != 1:
        raise ValueError(f"{alias} does not contain exactly one reviewer identity")

    by_subject: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_subject[str(row["subject_id"])].append(row)
    if set(by_subject) != expected_subjects:
        raise ValueError(f"{alias} decision subject closure failed")
    final = {}
    for subject_id, events in by_subject.items():
        by_revision: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        for event in events:
            revision = int(event["revision"])
            if int(event["base_revision"]) != revision - 1:
                raise ValueError(f"invalid base revision in {alias}:{subject_id}")
            by_revision[revision].append(event)
        revisions = sorted(by_revision)
        if revisions != list(range(1, max(revisions) + 1)):
            raise ValueError(f"noncontiguous revision history in {alias}:{subject_id}")
        if any(len(branch) != 1 for branch in by_revision.values()):
            raise ValueError(f"branched revision history in {alias}:{subject_id}")
        final[subject_id] = by_revision[max(revisions)][0]

    parquet_rows = pq.read_table(decisions_root / "decisions.parquet").to_pylist()
    parquet_projection = {
        (
            str(row["decision_id"]),
            str(row["subject_id"]),
            str(row["label"]),
            int(row["revision"]),
        )
        for row in parquet_rows
    }
    jsonl_projection = {
        (
            str(row["decision_id"]),
            str(row["subject_id"]),
            str(row["label"]),
            int(row["revision"]),
        )
        for row in records
    }
    if parquet_projection != jsonl_projection or len(parquet_rows) != len(records):
        raise ValueError(f"{alias} Parquet projection differs from JSONL authority")

    session = json.loads((decisions_root / "session.json").read_text(encoding="utf-8"))
    status = json.loads((decisions_root / "status.json").read_text(encoding="utf-8"))
    if set(map(str, session.get("subjects", []))) != expected_subjects:
        raise ValueError(f"{alias} session subject closure failed")
    if session.get("task_id") != TASK_ID or status.get("task_id") != TASK_ID:
        raise ValueError(f"{alias} session/status task mismatch")
    if int(status.get("total", -1)) != len(expected_subjects):
        raise ValueError(f"{alias} status total mismatch")
    if int(status.get("labeled", -1)) != len(expected_subjects) or int(
        status.get("unresolved", -1)
    ) != 0:
        raise ValueError(f"{alias} review is not complete")
    final_counts = Counter(str(row["label"]) for row in final.values())
    if {str(key): int(value) for key, value in status.get("by_label", {}).items()} != dict(
        final_counts
    ):
        raise ValueError(f"{alias} status label counts differ from JSONL replay")
    return final, {
        "alias": alias,
        "reviewer_id": next(iter(reviewer_ids)),
        "decision_events": len(records),
        "final_subjects": len(final),
        "revised_subjects": sum(len(events) > 1 for events in by_subject.values()),
        "maximum_revision": max(int(row["revision"]) for row in records),
        "final_label_counts": dict(sorted(final_counts.items())),
        "status_updated_at": status.get("updated_at"),
    }


def _confusion_rows(
    *,
    scheme: str,
    categories: tuple[str, ...],
    aliases: tuple[str, ...],
    labels: dict[str, list[str]],
) -> list[dict[str, Any]]:
    rows = []
    for first_index, first_alias in enumerate(aliases):
        for second_alias in aliases[first_index + 1 :]:
            counts = Counter(zip(labels[first_alias], labels[second_alias], strict=True))
            for first_label in categories:
                for second_label in categories:
                    rows.append(
                        {
                            "label_scheme": scheme,
                            "reviewer_a": first_alias,
                            "reviewer_b": second_alias,
                            "label_a": first_label,
                            "label_b": second_label,
                            "count": counts[(first_label, second_label)],
                        }
                    )
    return rows


def _bootstrap_indices(
    strata: dict[tuple[str, str], list[int]], *, replicates: int, seed: str
) -> list[list[int]]:
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16))
    samples = []
    ordered_groups = [strata[key] for key in sorted(strata)]
    for _ in range(replicates):
        sample = []
        for group in ordered_groups:
            sample.extend(rng.choices(group, k=len(group)))
        samples.append(sample)
    return samples


def _metric_ci(
    indices: list[list[int]], metric: Callable[[list[int]], float | None]
) -> tuple[float | None, float | None, int]:
    values = []
    for sample in indices:
        value = metric(sample)
        if value is not None and math.isfinite(value):
            values.append(value)
    return _percentile(values, 0.025), _percentile(values, 0.975), len(values)


def _agreement_results(
    *,
    aliases: tuple[str, ...],
    schemes: dict[str, tuple[tuple[str, ...], dict[str, list[str]]]],
    bootstrap_indices: list[list[int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metric_rows = []
    summary = {}
    all_indices = list(range(len(next(iter(schemes.values()))[1][aliases[0]])))
    for scheme, (categories, labels) in schemes.items():
        scheme_summary: dict[str, Any] = {"declared_categories": list(categories), "pairwise": {}}
        for first_index, first_alias in enumerate(aliases):
            for second_alias in aliases[first_index + 1 :]:
                pair_key = f"{first_alias}__{second_alias}"
                first = labels[first_alias]
                second = labels[second_alias]
                cohen = _cohen_kappa(first, second, categories)
                ac1 = _gwet_ac1_pair(first, second, categories)
                pair_summary = {
                    "subjects": len(first),
                    "observed_agreement": cohen["observed_agreement"],
                    "cohen_kappa": cohen["estimate"],
                    "cohen_chance_agreement": cohen["chance_agreement"],
                    "gwet_ac1": ac1["estimate"],
                    "gwet_chance_agreement": ac1["chance_agreement"],
                }
                pair_metrics = {
                    "observed_agreement": lambda sample, a=first, b=second: sum(
                        a[index] == b[index] for index in sample
                    )
                    / len(sample),
                    "cohen_kappa": lambda sample, a=first, b=second: _cohen_kappa(
                        [a[index] for index in sample],
                        [b[index] for index in sample],
                        categories,
                    )["estimate"],
                    "gwet_ac1": lambda sample, a=first, b=second: _gwet_ac1_pair(
                        [a[index] for index in sample],
                        [b[index] for index in sample],
                        categories,
                    )["estimate"],
                }
                for metric_name, function in pair_metrics.items():
                    lower, upper, valid = _metric_ci(bootstrap_indices, function)
                    estimate = (
                        pair_summary[metric_name]
                        if metric_name in pair_summary
                        else function(all_indices)
                    )
                    metric_rows.append(
                        {
                            "label_scheme": scheme,
                            "scope": "pairwise",
                            "reviewers": pair_key,
                            "metric": metric_name,
                            "estimate": _finite(estimate),
                            "ci_95_lower": _finite(lower),
                            "ci_95_upper": _finite(upper),
                            "bootstrap_valid_replicates": valid,
                            "subjects": len(first),
                        }
                    )
                    pair_summary[f"{metric_name}_ci_95"] = [lower, upper]
                scheme_summary["pairwise"][pair_key] = pair_summary

        ratings = [
            [labels[alias][index] for alias in aliases] for index in range(len(all_indices))
        ]
        multi = _multi_rater_metrics(ratings, categories)
        multi_summary = {"subjects": len(ratings), "raters": len(aliases), **multi}
        multi_metric_names = (
            "mean_pairwise_observed_agreement",
            "fleiss_kappa",
            "gwet_ac1",
            "krippendorff_alpha_nominal",
            "unanimous_fraction",
        )
        for metric_name in multi_metric_names:
            def function(sample: list[int], name: str = metric_name) -> float | None:
                sampled = [ratings[index] for index in sample]
                return _multi_rater_metrics(sampled, categories)[name]

            lower, upper, valid = _metric_ci(bootstrap_indices, function)
            metric_rows.append(
                {
                    "label_scheme": scheme,
                    "scope": "multi_rater",
                    "reviewers": "__".join(aliases),
                    "metric": metric_name,
                    "estimate": _finite(multi[metric_name]),
                    "ci_95_lower": _finite(lower),
                    "ci_95_upper": _finite(upper),
                    "bootstrap_valid_replicates": valid,
                    "subjects": len(ratings),
                }
            )
            multi_summary[f"{metric_name}_ci_95"] = [lower, upper]
        scheme_summary["multi_rater"] = multi_summary
        summary[scheme] = scheme_summary
    return metric_rows, summary


def _rate_results(
    *,
    aliases: tuple[str, ...],
    raw_labels: dict[str, list[str]],
    evaluation_rows: list[dict[str, Any]],
    stratum_sizes: dict[tuple[str, str], int],
    bootstrap_indices: list[list[int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    count_rows = []
    summary = {}
    strata: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(evaluation_rows):
        strata[(str(row["source_format"]), str(row["side"]))].append(index)
    population_total = sum(stratum_sizes.values())
    for alias in aliases:
        labels = raw_labels[alias]
        strict = [label == STRICT_GOOD for label in labels]
        successes = sum(strict)
        lower, upper = _wilson_interval(successes, len(strict))
        reviewer_summary: dict[str, Any] = {
            "sample_strict_good": successes,
            "sample_total": len(strict),
            "sample_rate": successes / len(strict),
            "sample_wilson_95": [lower, upper],
            "by_format_side": {},
        }
        weighted = 0.0
        for stratum in sorted(strata):
            indices = strata[stratum]
            stratum_successes = sum(strict[index] for index in indices)
            stratum_lower, stratum_upper = _wilson_interval(stratum_successes, len(indices))
            rate = stratum_successes / len(indices)
            population = stratum_sizes[stratum]
            weighted += population / population_total * rate
            key = f"{stratum[0]}:{stratum[1]}"
            reviewer_summary["by_format_side"][key] = {
                "strict_good": stratum_successes,
                "sample_total": len(indices),
                "sample_rate": rate,
                "wilson_95": [stratum_lower, stratum_upper],
                "sampling_frame_size": population,
                "inclusion_probability": len(indices) / population,
            }
            count_rows.append(
                {
                    "reviewer": alias,
                    "aggregation": "format_side",
                    "source_format": stratum[0],
                    "side": stratum[1],
                    "label_scheme": "primary_endpoint_binary",
                    "label": "strict_good",
                    "count": stratum_successes,
                    "total": len(indices),
                    "rate": rate,
                    "wilson_95_lower": stratum_lower,
                    "wilson_95_upper": stratum_upper,
                    "sampling_frame_size": population,
                }
            )

        def weighted_rate(sample: list[int]) -> float:
            sampled_by_stratum: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
            for index in sample:
                row = evaluation_rows[index]
                sampled_by_stratum[(str(row["source_format"]), str(row["side"]))].append(index)
            return sum(
                stratum_sizes[stratum]
                / population_total
                * sum(strict[index] for index in indices)
                / len(indices)
                for stratum, indices in sampled_by_stratum.items()
            )

        weighted_lower, weighted_upper, valid = _metric_ci(
            bootstrap_indices, weighted_rate
        )
        reviewer_summary["sampling_frame_weighted_rate"] = weighted
        reviewer_summary["sampling_frame_weighted_bootstrap_95"] = [
            weighted_lower,
            weighted_upper,
        ]
        reviewer_summary["bootstrap_valid_replicates"] = valid
        summary[alias] = reviewer_summary
        count_rows.append(
            {
                "reviewer": alias,
                "aggregation": "overall_sample",
                "source_format": None,
                "side": None,
                "label_scheme": "primary_endpoint_binary",
                "label": "strict_good",
                "count": successes,
                "total": len(strict),
                "rate": successes / len(strict),
                "wilson_95_lower": lower,
                "wilson_95_upper": upper,
                "sampling_frame_size": population_total,
            }
        )
    return count_rows, summary


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete Stage 7 agreement output exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed Stage 7 agreement output has another fingerprint")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"agreement output checksum mismatch: {path}")
    return success


def run(
    *,
    evaluation_candidates_path: Path,
    sampling_frame_path: Path,
    evaluation_success_path: Path,
    reviewer_extension_success_path: Path,
    review_spec_path: Path,
    reviewer_roots: dict[str, Path],
    output_dir: Path,
    code_revision: str,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    if len(reviewer_roots) != 3:
        raise ValueError("agreement analysis requires exactly three reviewer roots")
    aliases = tuple(sorted(reviewer_roots))
    if any(not alias or any(character in alias for character in "\r\n\0") for alias in aliases):
        raise ValueError("reviewer aliases must be nonempty single-line strings")
    if len(set(reviewer_roots.values())) != 3:
        raise ValueError("reviewer decision roots must be distinct")
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    if bootstrap_replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")

    input_paths = {
        "evaluation_candidates": evaluation_candidates_path,
        "sampling_frame": sampling_frame_path,
        "evaluation_success": evaluation_success_path,
        "reviewer_extension_success": reviewer_extension_success_path,
        "review_spec": review_spec_path,
    }
    for alias, root in reviewer_roots.items():
        for name in REVIEW_FILES:
            input_paths[f"{alias}/{name}"] = root / name
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    config = {
        "reviewer_aliases": list(aliases),
        "task_id": TASK_ID,
        "label_schemes": {
            "raw_ontology": "frozen nine-label review ontology",
            "primary_endpoint_binary": {
                "strict_good": STRICT_GOOD,
                "conservative_failure": "all other labels, including unclear",
            },
            "error_family": {
                "strict_good": [STRICT_GOOD],
                "correct_identity_nonprimary": sorted(IDENTITY_NONPRIMARY),
                "identity_side_or_registration_failure": sorted(
                    IDENTITY_OR_REGISTRATION_FAILURE
                ),
                "unclear": ["unclear"],
            },
        },
        "bootstrap": {
            "method": "nonparametric resampling with replacement within eight frozen format-side strata",
            "replicates": bootstrap_replicates,
            "seed": BOOTSTRAP_SEED,
            "interval": "percentile_95",
        },
        "code_revision": code_revision,
    }
    fingerprint_payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    raw_categories = _load_review_spec(review_spec_path)
    evaluation_rows = pq.read_table(evaluation_candidates_path).to_pylist()
    evaluation_rows.sort(key=lambda row: str(row["review_id"]))
    expected_subjects = {str(row["review_id"]) for row in evaluation_rows}
    if len(evaluation_rows) != 600 or len(expected_subjects) != 600:
        raise ValueError("agreement analysis expects 600 unique evaluation subjects")
    if len({str(row["pair_id"]) for row in evaluation_rows}) != 600:
        raise ValueError("evaluation candidates repeat pair IDs")

    selected_frame = [
        row for row in pq.read_table(sampling_frame_path).to_pylist() if bool(row["selected"])
    ]
    frame_by_pair = {str(row["pair_id"]): row for row in selected_frame}
    if set(frame_by_pair) != {str(row["pair_id"]) for row in evaluation_rows}:
        raise ValueError("sampling-frame selection differs from evaluation candidates")
    stratum_sizes: dict[tuple[str, str], int] = {}
    strata: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(evaluation_rows):
        pair_id = str(row["pair_id"])
        frame_row = frame_by_pair[pair_id]
        stratum = (str(row["source_format"]), str(row["side"]))
        if stratum != (str(frame_row["source_format"]), str(frame_row["side"])):
            raise ValueError("sampling-frame stratum differs from evaluation candidate")
        size = int(frame_row["stratum_size"])
        previous = stratum_sizes.setdefault(stratum, size)
        if previous != size:
            raise ValueError("inconsistent sampling-frame stratum size")
        strata[stratum].append(index)
    if len(strata) != 8 or sorted(map(len, strata.values())) != [50, 50, 50, 50, 100, 100, 100, 100]:
        raise ValueError("evaluation format-side allocation differs from the frozen protocol")

    finals = {}
    reviewer_summaries = {}
    for alias in aliases:
        final, reviewer_summary = _read_final_decisions(
            alias=alias,
            decisions_root=reviewer_roots[alias],
            expected_subjects=expected_subjects,
            allowed_labels=set(raw_categories),
        )
        finals[alias] = final
        reviewer_summaries[alias] = reviewer_summary
    if len({summary["reviewer_id"] for summary in reviewer_summaries.values()}) != 3:
        raise ValueError("reviewer identities are not independent")

    raw_labels = {
        alias: [str(finals[alias][str(row["review_id"])]["label"]) for row in evaluation_rows]
        for alias in aliases
    }
    binary_categories = ("strict_good", "conservative_failure")
    family_categories = (
        "strict_good",
        "correct_identity_nonprimary",
        "identity_side_or_registration_failure",
        "unclear",
    )
    binary_labels = {
        alias: [_endpoint_label(label) for label in raw_labels[alias]] for alias in aliases
    }
    family_labels = {
        alias: [_family_label(label) for label in raw_labels[alias]] for alias in aliases
    }
    schemes = {
        "raw_ontology": (raw_categories, raw_labels),
        "primary_endpoint_binary": (binary_categories, binary_labels),
        "error_family": (family_categories, family_labels),
    }
    bootstrap = _bootstrap_indices(
        dict(strata), replicates=bootstrap_replicates, seed=BOOTSTRAP_SEED
    )
    metric_rows, agreement_summary = _agreement_results(
        aliases=aliases, schemes=schemes, bootstrap_indices=bootstrap
    )
    rate_rows, rate_summary = _rate_results(
        aliases=aliases,
        raw_labels=raw_labels,
        evaluation_rows=evaluation_rows,
        stratum_sizes=stratum_sizes,
        bootstrap_indices=bootstrap,
    )

    confusion_rows = []
    for scheme, (categories, labels) in schemes.items():
        confusion_rows.extend(
            _confusion_rows(
                scheme=scheme, categories=categories, aliases=aliases, labels=labels
            )
        )

    joined_rows = []
    disagreement_rows = []
    raw_unanimous = 0
    binary_unanimous = 0
    all_strict_good = 0
    majority_strict_good = 0
    all_conservative_failure = 0
    for index, candidate in enumerate(evaluation_rows):
        raw = [raw_labels[alias][index] for alias in aliases]
        binary = [binary_labels[alias][index] for alias in aliases]
        raw_is_unanimous = len(set(raw)) == 1
        binary_is_unanimous = len(set(binary)) == 1
        raw_unanimous += raw_is_unanimous
        binary_unanimous += binary_is_unanimous
        strict_good_votes = sum(label == "strict_good" for label in binary)
        all_strict_good += strict_good_votes == 3
        majority_strict_good += strict_good_votes >= 2
        all_conservative_failure += strict_good_votes == 0
        joined = {
            "review_id": str(candidate["review_id"]),
            "pair_id": str(candidate["pair_id"]),
            "normalized_subject_id": str(candidate["normalized_subject_id"]),
            "source_format": str(candidate["source_format"]),
            "side": str(candidate["side"]),
            "raw_unanimous": raw_is_unanimous,
            "primary_endpoint_unanimous": binary_is_unanimous,
            "strict_good_votes": strict_good_votes,
        }
        for alias in aliases:
            event = finals[alias][str(candidate["review_id"])]
            joined[f"{alias}_label"] = str(event["label"])
            joined[f"{alias}_endpoint"] = _endpoint_label(str(event["label"]))
            joined[f"{alias}_family"] = _family_label(str(event["label"]))
            joined[f"{alias}_decision_id"] = str(event["decision_id"])
            joined[f"{alias}_revision"] = int(event["revision"])
        joined_rows.append(joined)
        if not raw_is_unanimous:
            disagreement_rows.append(joined)

    vote_summary = {
        "subjects": len(joined_rows),
        "raw_unanimous": raw_unanimous,
        "raw_disagreement": len(joined_rows) - raw_unanimous,
        "primary_endpoint_unanimous": binary_unanimous,
        "primary_endpoint_disagreement": len(joined_rows) - binary_unanimous,
        "all_three_strict_good": all_strict_good,
        "at_least_two_strict_good": majority_strict_good,
        "all_three_conservative_failure": all_conservative_failure,
        "majority_is_not_adjudication": True,
    }

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    snapshot_outputs = []
    for alias in aliases:
        destination = stage / "raw_decisions" / alias
        destination.mkdir(parents=True)
        for name in REVIEW_FILES:
            target = destination / name
            shutil.copyfile(reviewer_roots[alias] / name, target)
            snapshot_outputs.append(target.relative_to(stage).as_posix())

    pq.write_table(
        pa.Table.from_pylist(joined_rows), stage / "joined_final_decisions.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(disagreement_rows),
        stage / "raw_disagreements.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(confusion_rows), stage / "confusion_matrices.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(metric_rows), stage / "agreement_metrics.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(rate_rows), stage / "reviewer_endpoint_rates.parquet", compression="zstd"
    )

    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "evaluation_subjects": len(evaluation_rows),
        "sampling_frame_subjects": sum(stratum_sizes.values()),
        "reviewer_event_summaries": reviewer_summaries,
        "agreement": agreement_summary,
        "primary_endpoint_vote_summary": vote_summary,
        "pre_adjudication_reviewer_endpoint_rates": rate_summary,
        "interpretation": {
            "status": "pre_adjudication_only",
            "cohen_prevalence_note": (
                "Cohen's kappa is depressed by the dominant strict-good category and divergent "
                "reviewer failure marginals; report observed agreement and Gwet's AC1 alongside it."
            ),
            "precision_status": (
                "Reviewer-specific and vote rates are diagnostic, not final policy precision. "
                "Separate blinded adjudication is required."
            ),
            "recall_status": "not_estimated_by_this_evaluation",
            "paper_policy_membership_changed": False,
        },
        "inputs": inputs,
        "config": config,
    }
    _write_json(stage / "summary.json", summary)

    pair_lines = []
    for pair, values in agreement_summary["primary_endpoint_binary"]["pairwise"].items():
        pair_lines.append(
            f"| {pair} | {values['observed_agreement']:.3f} | "
            f"{values['cohen_kappa']:.3f} | {values['gwet_ac1']:.3f} |"
        )
    multi = agreement_summary["primary_endpoint_binary"]["multi_rater"]
    reviewer_lines = []
    for alias in aliases:
        values = reviewer_summaries[alias]["final_label_counts"]
        reviewer_lines.append(
            f"| {alias} | {values.get(STRICT_GOOD, 0)} | "
            f"{values.get('correct_identity_bare_or_unpopulated', 0)} | "
            f"{600 - values.get(STRICT_GOOD, 0)} |"
        )
    report = "\n".join(
        [
            "# Stage 7 paper evaluation: pre-adjudication agreement",
            "",
            "All three isolated reviewer logs are complete at 600/600 and are copied into this "
            "checksum-bound output. Results below are pre-adjudication; they do not change the "
            "4,319-relation accepted set and are not final precision estimates.",
            "",
            "## Reviewer marginals",
            "",
            "| Reviewer alias | Strict good | Bare/unpopulated | All conservative failures |",
            "|---|---:|---:|---:|",
            *reviewer_lines,
            "",
            "## Pairwise primary-endpoint agreement",
            "",
            "| Pair | Observed agreement | Cohen's kappa | Gwet's AC1 |",
            "|---|---:|---:|---:|",
            *pair_lines,
            "",
            "The binary primary endpoint maps only `correct_populated_board_instance` to strict "
            "good; every other label, including unclear, is a conservative failure.",
            "",
            "## Three-reviewer agreement",
            "",
            f"- Binary unanimous agreement: {binary_unanimous}/600 "
            f"({binary_unanimous / 600:.1%}).",
            f"- Raw nine-label unanimous agreement: {raw_unanimous}/600 "
            f"({raw_unanimous / 600:.1%}).",
            f"- Mean pairwise binary agreement: "
            f"{multi['mean_pairwise_observed_agreement']:.3f}.",
            f"- Multi-rater Fleiss kappa: {multi['fleiss_kappa']:.3f}.",
            f"- Multi-rater Gwet AC1: {multi['gwet_ac1']:.3f}.",
            f"- Krippendorff nominal alpha: {multi['krippendorff_alpha_nominal']:.3f}.",
            f"- All three strict good: {all_strict_good}; at least two strict good: "
            f"{majority_strict_good}; all three conservative failure: "
            f"{all_conservative_failure}.",
            "",
            "Cohen/Fleiss kappa is sensitive to the very high strict-good prevalence and the "
            "different reviewer failure marginals. Gwet AC1 and observed agreement are therefore "
            "reported alongside kappa rather than replacing it.",
            "",
            "## Next boundary",
            "",
            f"Separate adjudication is required for {len(joined_rows) - binary_unanimous} binary "
            f"endpoint disagreements ({len(joined_rows) - raw_unanimous} raw-label disagreements). "
            "A majority vote is not adjudication. No paper source was edited.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    request = {
        "schema_version": "stage7-paper-agreement-request/v1",
        **fingerprint_payload,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)

    output_names = [
        "joined_final_decisions.parquet",
        "raw_disagreements.parquet",
        "confusion_matrices.parquet",
        "agreement_metrics.parquet",
        "reviewer_endpoint_rates.parquet",
        "summary.json",
        "report.md",
        "request.json",
        *snapshot_outputs,
    ]
    outputs = {name: sha256_file(stage / name) for name in sorted(output_names)}
    success = {
        "schema_version": "stage7-paper-agreement-success/v1",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
        "reviewers": len(aliases),
        "subjects_per_reviewer": len(evaluation_rows),
        "raw_disagreement_subjects": len(disagreement_rows),
        "primary_endpoint_disagreement_subjects": len(joined_rows) - binary_unanimous,
        "bootstrap_replicates": bootstrap_replicates,
        "paper_files_modified": False,
    }
    _write_json(stage / "success.json", success)
    for path in stage.rglob("*"):
        os.chmod(path, 0o770 if path.is_dir() else 0o660)
    os.chmod(stage, 0o770)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def _reviewer_root(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("reviewer must be ALIAS=DECISIONS_ROOT")
    alias, path = value.split("=", 1)
    if not alias or not path:
        raise argparse.ArgumentTypeError("reviewer must be ALIAS=DECISIONS_ROOT")
    return alias, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-candidates", type=Path, required=True)
    parser.add_argument("--sampling-frame", type=Path, required=True)
    parser.add_argument("--evaluation-success", type=Path, required=True)
    parser.add_argument("--reviewer-extension-success", type=Path, required=True)
    parser.add_argument("--review-spec", type=Path, required=True)
    parser.add_argument("--reviewer", action="append", type=_reviewer_root, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument(
        "--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES
    )
    args = parser.parse_args()
    reviewers = dict(args.reviewer)
    if len(reviewers) != len(args.reviewer):
        parser.error("reviewer aliases must be unique")
    print(
        json.dumps(
            run(
                evaluation_candidates_path=args.evaluation_candidates,
                sampling_frame_path=args.sampling_frame,
                evaluation_success_path=args.evaluation_success,
                reviewer_extension_success_path=args.reviewer_extension_success,
                review_spec_path=args.review_spec,
                reviewer_roots=reviewers,
                output_dir=args.output_dir,
                code_revision=args.code_revision,
                bootstrap_replicates=args.bootstrap_replicates,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
