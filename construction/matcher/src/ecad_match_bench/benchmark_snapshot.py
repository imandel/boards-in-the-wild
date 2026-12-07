"""Freeze reviewed Stage 4A labels into task-separated experimental rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SNAPSHOT_VERSION = "stage4a-reviewed-near-miss-snapshot/v2"

_TASK_BY_LABEL = {
    "good": "accepted_registration",
    "correct_needs_refinement": "transform_recovery",
    "wrong_homography": "transform_recovery",
    "wrong_side": "reject_exact_side_or_revision",
    "wrong_board_or_version": "reject_exact_side_or_revision",
    "bare_or_unpopulated": "system_population_reject",
    "not_board_photo": "system_media_reject",
    "unclear": "unresolved",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_split(group: str) -> str:
    """Assign whole design groups to calibration or held-out test."""

    bucket = int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "calibration" if bucket < 35 else "test"


def _latest_decisions(path: Path) -> dict[str, dict[str, Any]]:
    rows = pq.read_table(path).to_pylist()
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        subject = str(row["subject_id"])
        current = latest.get(subject)
        key = (int(row["revision"]), str(row["created_at"]), str(row["decision_id"]))
        if current is None or key > (
            int(current["revision"]),
            str(current["created_at"]),
            str(current["decision_id"]),
        ):
            latest[subject] = row
    return latest


def build_snapshot(
    *,
    corpus_root: Path,
    manifest_path: Path,
    decisions_path: Path,
    cached_candidates_path: Path,
    output_dir: Path,
    protected_prefixes: tuple[str, ...],
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["items"]
    attempts = {
        row["attempt_id"]: row
        for row in pq.read_table(corpus_root / "attempts.parquet").to_pylist()
    }
    decisions = _latest_decisions(decisions_path)
    cached_by_legacy = {
        row["match_candidate_id"]: row
        for row in pq.read_table(
            cached_candidates_path,
            columns=[
                "match_candidate_id",
                "image_path",
                "render_path",
                "photo_feature_path",
                "render_feature_path",
                "photo_keypoint_count",
                "render_keypoint_count",
                "H_raw_json",
                "H_padded_json",
            ],
        ).to_pylist()
    }

    rows: list[dict[str, Any]] = []
    for item in items:
        attempt_id = str(item["id"])
        if attempt_id not in attempts:
            raise ValueError(f"manifest attempt missing from corpus: {attempt_id}")
        if attempt_id not in decisions:
            raise ValueError(f"review decision missing for attempt: {attempt_id}")
        attempt = attempts[attempt_id]
        decision = decisions[attempt_id]
        label = str(decision["label"])
        if label not in _TASK_BY_LABEL:
            raise ValueError(f"unknown review label: {label}")
        cached = cached_by_legacy.get(attempt["legacy_match_candidate_id"])
        design_group = str(attempt["design_id"] or attempt["cad_content_sha256"])
        image_path = str(cached["image_path"]) if cached else ""
        rows.append(
            {
                "attempt_id": attempt_id,
                "pair_id": str(attempt["pair_id"]),
                "legacy_match_candidate_id": str(attempt["legacy_match_candidate_id"]),
                "design_id": str(attempt["design_id"]),
                "cad_content_sha256": str(attempt["cad_content_sha256"]),
                "photo_file_location_id": str(attempt["photo_file_location_id"]),
                "side": str(attempt["side"]),
                "source_format": str(attempt["source_format"]),
                "implementation": str(attempt["implementation"]),
                "render_variant": str(attempt["render_variant"]),
                "legacy_score": float(attempt["score"]),
                "legacy_inliers": int(attempt["inliers"]),
                "legacy_spread": float(attempt["spread"]),
                "legacy_h_raw_json": str(attempt["h_raw_json"]),
                "review_label": label,
                "derived_task": _TASK_BY_LABEL[label],
                "decision_id": str(decision["decision_id"]),
                "decision_revision": int(decision["revision"]),
                "decision_created_at": str(decision["created_at"]),
                "decision_comment": str(decision["comment"] or ""),
                "split": stable_split(design_group),
                "same_pair_attempts": int(item["metadata"]["same_pair_attempts"]),
                "reviewed_media_path": str(next(iter(item["media"].values()))),
                "cached_features_available": cached is not None,
                "photo_feature_path": str(cached["photo_feature_path"]) if cached else "",
                "render_feature_path": str(cached["render_feature_path"]) if cached else "",
                "render_path": str(cached["render_path"]) if cached else "",
                "protected_source_image_path": image_path,
                "protected_source_image": image_path.startswith(protected_prefixes),
                "photo_keypoint_count": int(cached["photo_keypoint_count"]) if cached else 0,
                "render_keypoint_count": int(cached["render_keypoint_count"]) if cached else 0,
            }
        )

    rows.sort(key=lambda row: row["attempt_id"])
    if len(rows) != 756:
        raise ValueError(f"expected 756 reviewed rows, got {len(rows)}")
    if any(not row["protected_source_image"] for row in rows if row["cached_features_available"]):
        raise ValueError("unexpected unprotected raw image path; audit path policy before use")

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    table_path = stage / "reviewed_attempts.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table_path, compression="zstd")

    counts: dict[str, int] = {}
    task_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    for row in rows:
        counts[row["review_label"]] = counts.get(row["review_label"], 0) + 1
        task_counts[row["derived_task"]] = task_counts.get(row["derived_task"], 0) + 1
        split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1
    summary = {
        "schema_version": SNAPSHOT_VERSION,
        "rows": len(rows),
        "counts_by_label": dict(sorted(counts.items())),
        "counts_by_task": dict(sorted(task_counts.items())),
        "counts_by_split": dict(sorted(split_counts.items())),
        "cached_feature_rows": sum(bool(row["cached_features_available"]) for row in rows),
        "protected_raw_image_rows": sum(bool(row["protected_source_image"]) for row in rows),
        "task_semantics": {
            "wrong_side": "exact candidate rejected; side versus revision cause remains ambiguous",
            "wrong_homography": "transform recovery candidate; CAD relation is not asserted as gold",
            "bare_or_unpopulated": "system-level population outcome, not matcher geometry truth",
            "not_board_photo": "system-level media outcome, not matcher geometry truth",
        },
        "inputs": {
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "decisions": str(decisions_path),
            "decisions_sha256": sha256_file(decisions_path),
            "attempts_sha256": sha256_file(corpus_root / "attempts.parquet"),
            "cached_candidates": str(cached_candidates_path),
            "cached_candidates_sha256": sha256_file(cached_candidates_path),
        },
        "safety": {
            "legacy_roots_read": False,
            "raw_paths_metadata_only": True,
            "reviewed_attempt_only": True,
            "experiment_not_promoted": True,
        },
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "stage4a-reviewed-near-miss-success/v2",
        "rows": len(rows),
        "table_sha256": sha256_file(table_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--cached-candidates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protected-prefix", action="append", required=True)
    args = parser.parse_args()
    result = build_snapshot(
        corpus_root=args.corpus_root,
        manifest_path=args.manifest,
        decisions_path=args.decisions,
        cached_candidates_path=args.cached_candidates,
        output_dir=args.output_dir,
        protected_prefixes=tuple(args.protected_prefix),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
