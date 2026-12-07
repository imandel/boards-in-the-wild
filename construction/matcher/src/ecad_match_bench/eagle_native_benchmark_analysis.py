"""Analyze native-Eagle benchmark outputs and build a focused review subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ANALYSIS_SCHEMA_VERSION = "eagle-native-benchmark-analysis/v9"
USER_REPORTED_SUBJECTS = {
    "normalized_object_1150d25f617a56e9756777d7:F",
    "normalized_object_5247a1676c8335536d3f93d3:B",
    "normalized_object_0a85f64b8700ea72c98038cf:F",
    "normalized_object_7f552db2e6e48c01a3d1fa13:B",
    "normalized_object_9cef27bdba8574e8a66d9da7:F",
    "normalized_object_a1d8270a63e518b5bf55aebe:F",
    "normalized_object_bf03d893e787e70f5200f8d1:F",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_key(value: str) -> str:
    return hashlib.sha256(f"eagle-native-review-v1\0{value}".encode()).hexdigest()


def _overlay(photo: np.ndarray, render: np.ndarray, homography_json: str) -> np.ndarray:
    homography = np.asarray(json.loads(homography_json), dtype=np.float64)
    mask = cv2.warpPerspective(render, homography, (photo.shape[1], photo.shape[0]))
    alpha = np.clip(mask.astype(np.float32) / 170.0, 0, 0.72)[..., None]
    magenta = np.empty_like(photo, dtype=np.float32)
    magenta[:] = (230, 20, 235)
    return np.clip(photo * (1 - alpha) + magenta * alpha, 0, 255).astype(np.uint8)


def _board_crop(
    photo: np.ndarray, baseline: np.ndarray, homography_json: str
) -> tuple[int, int, int, int]:
    homography = np.asarray(json.loads(homography_json), dtype=np.float64)
    warped = cv2.warpPerspective(
        baseline, homography, (photo.shape[1], photo.shape[0])
    )
    points = cv2.findNonZero((warped > 8).astype(np.uint8))
    if points is None:
        return (0, 0, photo.shape[1], photo.shape[0])
    x, y, width, height = cv2.boundingRect(points)
    padding = max(20, round(0.08 * max(width, height)))
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(photo.shape[1], x + width + padding)
    y2 = min(photo.shape[0], y + height + padding)
    return (x1, y1, x2, y2)


def _mask_crop(*masks: np.ndarray) -> tuple[int, int, int, int]:
    union = np.maximum.reduce(masks)
    points = cv2.findNonZero((union > 8).astype(np.uint8))
    if points is None:
        return (0, 0, union.shape[1], union.shape[0])
    x, y, width, height = cv2.boundingRect(points)
    padding = max(12, round(0.04 * max(width, height)))
    return (
        max(0, x - padding),
        max(0, y - padding),
        min(union.shape[1], x + width + padding),
        min(union.shape[0], y + height + padding),
    )


def _encode_hashed_image(
    media: Path, stem: str, role: str, image: np.ndarray
) -> tuple[str, str]:
    is_mask = role.endswith("_mask")
    suffix = ".png" if is_mask else ".jpg"
    parameters = (
        [cv2.IMWRITE_PNG_COMPRESSION, 3]
        if is_mask
        else [cv2.IMWRITE_JPEG_QUALITY, 95]
    )
    ok, encoded = cv2.imencode(suffix, image, parameters)
    if not ok:
        raise ValueError(f"failed to encode review media: {stem} {role}")
    payload = encoded.tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    path = media / f"{stem}_{role}_{digest[:16]}{suffix}"
    path.write_bytes(payload)
    return str(path), digest


def _select_review(rows: list[dict[str, Any]], count: int) -> dict[str, list[str]]:
    reasons: dict[str, list[str]] = {}

    def add(row: dict[str, Any], reason: str) -> None:
        reasons.setdefault(row["normalized_subject_id"], []).append(reason)

    for row in rows:
        if row["declared_text_pixels"] == 0:
            add(row, "no_emitted_native_text")
    for row in rows:
        if row["normalized_subject_id"] in USER_REPORTED_SUBJECTS:
            add(row, "user_reported_renderer_regression")
    for row in sorted(rows, key=lambda item: item["edge_boundary_support_within_3px"])[
        :12
    ]:
        add(row, "low_native_import_edge_support")
    with_alternate = [row for row in rows if row["alternate_face"]]
    for row in sorted(
        with_alternate,
        key=lambda item: item[
            "photo_text_contrast_delta_alternate_minus_declared"
        ],
        reverse=True,
    )[:10]:
        add(row, "heuristic_alternate_face_advantage")
    for row in sorted(
        with_alternate,
        key=lambda item: item[
            "photo_text_contrast_delta_alternate_minus_declared"
        ],
    )[:10]:
        add(row, "heuristic_declared_face_advantage")

    # Add deterministic high-geometry-support controls from every face bucket.
    for bucket in sorted({row["face_bucket"] for row in rows}):
        controls = sorted(
            [
                row
                for row in rows
                if row["face_bucket"] == bucket
                and row["edge_boundary_support_within_3px"] >= 0.8
            ],
            key=lambda item: _stable_key(item["normalized_subject_id"]),
        )
        for row in controls[:2]:
            add(row, "stratified_control")

    # Guarantee examples of the semantics most likely to expose transform bugs.
    for tag in ("spin", "multiline", "custom_layer", "mirror"):
        candidates = sorted(
            [row for row in rows if tag in row["stress_tags"]],
            key=lambda item: (
                item["edge_boundary_support_within_3px"],
                _stable_key(item["normalized_subject_id"]),
            ),
        )
        if candidates:
            add(candidates[0], f"stress_{tag}")

    if len(reasons) < count:
        for row in sorted(rows, key=lambda item: _stable_key(item["normalized_subject_id"])):
            add(row, "deterministic_fill")
            if len(reasons) == count:
                break
    if len(reasons) > count:
        mandatory = {
            subject
            for subject, subject_reasons in reasons.items()
            if any(
                reason
                in {
                    "user_reported_renderer_regression",
                    "no_emitted_native_text",
                    "low_native_import_edge_support",
                    "heuristic_alternate_face_advantage",
                    "heuristic_declared_face_advantage",
                }
                for reason in subject_reasons
            )
        }
        ordered = sorted(
            reasons,
            key=lambda subject: (
                subject not in mandatory,
                _stable_key(subject),
            ),
        )
        keep = set(ordered[: max(count, len(mandatory))])
        reasons = {subject: value for subject, value in reasons.items() if subject in keep}
    return reasons


def analyze(
    *,
    plan_path: Path,
    results_path: Path,
    output: Path,
    review_count: int,
) -> dict[str, Any]:
    if output.exists():
        summary_path = output / "summary.json"
        success_path = output / "success.json"
        if summary_path.is_file() and success_path.is_file():
            summary = json.loads(summary_path.read_text())
            inputs = summary.get("inputs", {})
            if (
                summary.get("schema_version") == ANALYSIS_SCHEMA_VERSION
                and inputs.get("plan_path") == str(plan_path)
                and inputs.get("plan_sha256") == _sha256(plan_path)
                and inputs.get("results_path") == str(results_path)
                and inputs.get("results_sha256") == _sha256(results_path)
                and summary.get("review_subjects") == review_count
            ):
                return {**summary, "no_op": True}
        raise FileExistsError(f"existing analysis has a different fingerprint: {output}")
    stage = output.with_name(f"{output.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    try:
        plans = {
            row["normalized_subject_id"]: row
            for row in pq.read_table(plan_path).to_pylist()
        }
        results = pq.read_table(results_path).to_pylist()
        if len(results) != len(plans) or {
            row["normalized_subject_id"] for row in results
        } != set(plans):
            raise ValueError("render results do not close over the selected plan")
        recipes = {row.get("recipe_version") for row in results}
        if recipes != {"native-eagle-full-silk-declared-alternate/v11"}:
            raise ValueError(
                f"analysis v9 requires robust CAD-mask-registered full-silk recipe v11: {recipes}"
            )
        rows = [{**plans[result["normalized_subject_id"]], **result} for result in results]
        reasons = _select_review(rows, review_count)
        for row in rows:
            row["review_selected"] = row["normalized_subject_id"] in reasons
            row["review_reasons"] = reasons.get(row["normalized_subject_id"], [])
        rows.sort(key=lambda row: row["normalized_subject_id"])
        pq.write_table(pa.Table.from_pylist(rows), stage / "analysis.parquet")

        review_root = stage / "review"
        media = review_root / "media"
        media.mkdir(parents=True)
        items = []
        selected = [row for row in rows if row["review_selected"]]
        selected.sort(
            key=lambda row: (
                min(
                    (
                        "user_reported_renderer_regression",
                        "no_emitted_native_text",
                        "low_native_import_edge_support",
                        "heuristic_alternate_face_advantage",
                        "heuristic_declared_face_advantage",
                        "stratified_control",
                    ).index(reason)
                    if reason
                    in {
                        "user_reported_renderer_regression",
                        "no_emitted_native_text",
                        "low_native_import_edge_support",
                        "heuristic_alternate_face_advantage",
                        "heuristic_declared_face_advantage",
                        "stratified_control",
                    }
                    else 99
                    for reason in row["review_reasons"]
                ),
                row["normalized_subject_id"],
            )
        )
        for row in selected:
            subject = row["normalized_subject_id"]
            baseline = cv2.imread(row["baseline_render_path"], cv2.IMREAD_GRAYSCALE)
            canonical = cv2.imread(row["canonical_render"], cv2.IMREAD_GRAYSCALE)
            normalized_mask = cv2.imread(
                row["normalized_mask_render"], cv2.IMREAD_GRAYSCALE
            )
            declared_silk = cv2.imread(
                row["native_declared_silk_render"], cv2.IMREAD_GRAYSCALE
            )
            textless = cv2.imread(
                row["text_suppressed_render"], cv2.IMREAD_GRAYSCALE
            )
            photo = cv2.imread(row["photo_path"], cv2.IMREAD_COLOR)
            if any(
                image is None
                for image in (
                    baseline,
                    canonical,
                    normalized_mask,
                    declared_silk,
                    textless,
                    photo,
                )
            ):
                raise ValueError(f"failed to decode review input for {subject}")
            x1, y1, x2, y2 = _board_crop(
                photo, baseline, row["q75_homography_json"]
            )
            photo_crop = (x1, y1, x2, y2)
            mask_inputs = [
                baseline,
                normalized_mask,
                declared_silk,
                canonical,
                textless,
            ]
            images: list[tuple[str, np.ndarray, tuple[int, int, int, int]]] = [
                ("photo", photo, photo_crop),
                (
                    "imported_baseline_mask",
                    cv2.cvtColor(baseline, cv2.COLOR_GRAY2BGR),
                    (0, 0, 0, 0),
                ),
                (
                    "baseline_overlay",
                    _overlay(photo, baseline, row["q75_homography_json"]),
                    photo_crop,
                ),
                (
                    "normalized_mask_only_mask",
                    cv2.cvtColor(normalized_mask, cv2.COLOR_GRAY2BGR),
                    (0, 0, 0, 0),
                ),
                (
                    "canonical_native_silk_mask",
                    cv2.cvtColor(declared_silk, cv2.COLOR_GRAY2BGR),
                    (0, 0, 0, 0),
                ),
                (
                    "canonical_declared_mask",
                    cv2.cvtColor(canonical, cv2.COLOR_GRAY2BGR),
                    (0, 0, 0, 0),
                ),
                (
                    "canonical_declared_overlay",
                    _overlay(photo, canonical, row["q75_homography_json"]),
                    photo_crop,
                ),
            ]
            alternate_path = row["alternate_render"]
            if alternate_path:
                alternate = cv2.imread(alternate_path, cv2.IMREAD_GRAYSCALE)
                if alternate is None:
                    raise ValueError(f"failed to decode alternate render for {subject}")
                mask_inputs.append(alternate)
                images.append(
                    (
                        "alternate_registration_mask",
                        cv2.cvtColor(alternate, cv2.COLOR_GRAY2BGR),
                        (0, 0, 0, 0),
                    )
                )
                images.append(
                    (
                        "alternate_registration_overlay",
                        _overlay(photo, alternate, row["q75_homography_json"]),
                        photo_crop,
                    )
                )
            images.extend(
                [
                    (
                        "text_suppressed_mask",
                        cv2.cvtColor(textless, cv2.COLOR_GRAY2BGR),
                        (0, 0, 0, 0),
                    ),
                    (
                        "text_suppressed_overlay",
                        _overlay(photo, textless, row["q75_homography_json"]),
                        photo_crop,
                    ),
                ]
            )
            mask_crop = _mask_crop(*mask_inputs)
            stem = subject.replace(":", "_")
            item_media: dict[str, str] = {}
            media_hashes: dict[str, str] = {}
            for index, (role, image, crop) in enumerate(images, start=1):
                crop = mask_crop if role.endswith("_mask") else crop
                crop_x1, crop_y1, crop_x2, crop_y2 = crop
                cropped = image[crop_y1:crop_y2, crop_x1:crop_x2]
                if max(cropped.shape[:2]) < 900:
                    scale = min(2.0, 900 / max(cropped.shape[:2]))
                    cropped = cv2.resize(
                        cropped,
                        (
                            round(cropped.shape[1] * scale),
                            round(cropped.shape[0] * scale),
                        ),
                        interpolation=(
                            cv2.INTER_NEAREST
                            if role.endswith("_mask")
                            else cv2.INTER_LANCZOS4
                        ),
                    )
                path, digest = _encode_hashed_image(media, stem, role, cropped)
                item_media[f"{index:02d}_{role}"] = str(
                    output / Path(path).relative_to(stage)
                )
                media_hashes[role] = digest
            items.append(
                {
                    "id": subject,
                    "media": item_media,
                    "metadata": {
                        "instruction": (
                            "The imported baseline is historical. The corrected canonical mask "
                            "combines normalized mask openings with Eagle's native full silk; "
                            "the alternate changes only Eagle's native face. If all corrected "
                            "variants are acceptable and visibly equivalent, choose no visible "
                            "difference. If every corrected variant is unusable, choose renderer "
                            "defect. Never promote an alternate as source-canonical."
                        ),
                        "source_relative_path": row["source_relative_path"],
                        "eagle_version": row["eagle_version"],
                        "declared_face": row["declared_face"],
                        "alternate_face": row["alternate_face"],
                        "side": row["side"],
                        "face_bucket": row["face_bucket"],
                        "stress_tags": row["stress_tags"],
                        "review_reasons": row["review_reasons"],
                        "edge_boundary_support_within_3px": row[
                            "edge_boundary_support_within_3px"
                        ],
                        "photo_text_contrast_delta_alternate_minus_declared": row[
                            "photo_text_contrast_delta_alternate_minus_declared"
                        ],
                        "declared_text_pixels": row["declared_text_pixels"],
                        "declared_silk_pixels": row["declared_silk_pixels"],
                        "native_artwork_pixels": row["native_artwork_pixels"],
                        "declared_silk_decomposition_diff_pixels": row[
                            "declared_silk_decomposition_diff_pixels"
                        ],
                        "same_frozen_q75_homography": True,
                        "photo_pixels_used_by_renderer": False,
                        "media_sha256": media_hashes,
                    },
                }
            )
        manifest = {
            "schema_version": "review-quick/v1",
            "task_id": "eagle_native_full_silk_benchmark_v9",
            "spec_id": "eagle-native-full-silk-benchmark-v9",
            "title": "Native Eagle full-silk benchmark — robust normalized CAD-mask registration",
            "subject_type": "normalized_board_side",
            "layout_mode": "side_by_side",
            "labels": [
                {"value": "canonical_matches", "title": "Canonical native matches", "hotkey": "c"},
                {"value": "alternate_face_closer", "title": "Alternate face closer (provenance mismatch)", "hotkey": "a"},
                {"value": "text_layout_revision_mismatch", "title": "Text layout/revision mismatch", "hotkey": "r"},
                {"value": "textless_registration", "title": "Use textless for registration", "hotkey": "t"},
                {"value": "non_text_geometry_issue", "title": "Non-text geometry issue", "hotkey": "g"},
                {"value": "orientation_issue", "title": "Orientation issue", "hotkey": "o"},
                {"value": "no_emitted_text", "title": "No emitted native text", "hotkey": "n"},
                {"value": "no_visible_difference", "title": "No visible difference / all acceptable", "hotkey": "e"},
                {"value": "renderer_defect", "title": "All variants bad / renderer defect", "hotkey": "x"},
                {"value": "unclear", "title": "Unclear", "hotkey": "q"},
            ],
            "items": items,
        }
        (review_root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )

        alternate_rows = [row for row in rows if row["alternate_face"]]
        edge_support = np.asarray(
            [row["edge_boundary_support_within_3px"] for row in rows], dtype=float
        )
        alternate_delta = np.asarray(
            [
                row["photo_text_contrast_delta_alternate_minus_declared"]
                for row in alternate_rows
            ],
            dtype=float,
        )
        decomposition_delta = np.asarray(
            [row["declared_silk_decomposition_diff_pixels"] for row in rows],
            dtype=np.int64,
        )
        summary = {
            "schema_version": ANALYSIS_SCHEMA_VERSION,
            "subjects": len(rows),
            "render_successes": len(rows),
            "native_mask_alignment_status_counts": dict(
                sorted(Counter(row["native_mask_alignment_status"] for row in rows).items())
            ),
            "render_recipe_version": "native-eagle-full-silk-declared-alternate/v11",
            "native_full_silk_nonempty": sum(
                row["declared_silk_pixels"] > 0 for row in rows
            ),
            "silk_decomposition_nonzero": int((decomposition_delta > 0).sum()),
            "silk_decomposition_max_pixels": int(decomposition_delta.max()),
            "canonical_face_counts": dict(sorted(Counter(row["canonical_face"] for row in rows).items())),
            "face_bucket_counts": dict(sorted(Counter(row["face_bucket"] for row in rows).items())),
            "native_text_emitted": sum(row["declared_text_pixels"] > 0 for row in rows),
            "no_native_text_emitted": sum(row["declared_text_pixels"] == 0 for row in rows),
            "edge_support_within_3px_quantiles": {
                str(quantile): float(np.quantile(edge_support, quantile))
                for quantile in (0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1)
            },
            "edge_support_below_0_5": int((edge_support < 0.5).sum()),
            "edge_support_below_0_7": int((edge_support < 0.7).sum()),
            "alternate_subjects": len(alternate_rows),
            "heuristic_alternate_contrast_positive": int((alternate_delta > 0).sum()),
            "heuristic_alternate_contrast_gt_2": int((alternate_delta > 2).sum()),
            "heuristic_declared_contrast_gt_2": int((alternate_delta < -2).sum()),
            "review_subjects": len(items),
            "review_reason_counts": dict(sorted(Counter(reason for value in reasons.values() for reason in value).items())),
            "interpretation": (
                "Photo contrast is a review-prioritization heuristic, not an automatic face "
                "selector. CAD settings remain canonical; review labels estimate fabrication/"
                "revision mismatch prevalence and textless-registration need."
            ),
            "inputs": {
                "plan_path": str(plan_path),
                "plan_sha256": _sha256(plan_path),
                "results_path": str(results_path),
                "results_sha256": _sha256(results_path),
            },
        }
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        (stage / "success.json").write_text(
            json.dumps(
                {
                    "schema_version": ANALYSIS_SCHEMA_VERSION,
                    "status": "succeeded",
                    "summary_sha256": _sha256(stage / "summary.json"),
                    "analysis_sha256": _sha256(stage / "analysis.parquet"),
                    "review_manifest_sha256": _sha256(review_root / "manifest.json"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        os.replace(stage, output)
        return summary
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-count", type=int, default=40)
    arguments = parser.parse_args()
    summary = analyze(
        plan_path=arguments.plan,
        results_path=arguments.results,
        output=arguments.output,
        review_count=arguments.review_count,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
