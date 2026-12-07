"""Verify and finalize the unified matcher pipeline with explicit supersession evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ecad_match_bench.benchmark_snapshot import sha256_file


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verified_success(directory: Path) -> dict[str, Any]:
    success_path = directory / "success.json"
    if not success_path.is_file():
        raise FileNotFoundError(f"missing success marker: {directory}")
    return {
        "path": str(directory),
        "success_sha256": sha256_file(success_path),
        "success": json.loads(success_path.read_text(encoding="utf-8")),
    }


def run(*, pipeline_root: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    stage_names = [
        "subject_snapshot_v2",
        "photo_candidate_plan_v3",
        "render_plan_v2",
        "render_bank_v1",
        "pair_manifest_v1",
    ]
    for batch in range(1, 6):
        stage_names.extend(
            [
                f"loma_attempts_batch{batch}_v1_merged",
                f"loma_shortlist_batch{batch}_v1",
                f"roma_attempts_batch{batch}_v1_merged",
                f"cascade_selection_batch{batch}_v1",
                f"joint_selection_batch{batch}_v1",
                f"window_state_batch{batch}_v1",
            ]
        )
    stage_names.append("downstream_analysis_v1")
    evidence = [_verified_success(pipeline_root / name) for name in stage_names]
    launch_candidates = sorted(
        pipeline_root.glob("pipeline_launch_v*.json"),
        key=lambda path: int(path.stem.rsplit("v", 1)[1]),
    )
    if not launch_candidates:
        raise FileNotFoundError("no pipeline launch receipt")
    launch_path = launch_candidates[-1]

    render = json.loads((pipeline_root / "render_bank_v1/summary.json").read_text())
    pairs = json.loads((pipeline_root / "pair_manifest_v1/summary.json").read_text())
    final_window = json.loads((pipeline_root / "window_state_batch5_v1/summary.json").read_text())
    downstream = json.loads((pipeline_root / "downstream_analysis_v1/summary.json").read_text())
    supersession = {
        "schema_version": "unified-pipeline-supersession/v1",
        "canonical_pipeline_root": str(pipeline_root),
        "production_inputs": {
            "normalization": "/data/ecad-corpus/runs/normalization_v2",
            "subject_snapshot": str(pipeline_root / "subject_snapshot_v2"),
            "photo_candidate_plan": str(pipeline_root / "photo_candidate_plan_v3"),
            "render_bank": str(pipeline_root / "render_bank_v1"),
            "pair_manifest": str(pipeline_root / "pair_manifest_v1"),
            "final_match_selection": str(pipeline_root / "joint_selection_batch5_v1"),
            "downstream_analysis": str(pipeline_root / "downstream_analysis_v1"),
        },
        "superseded_for_production_not_deleted": [
            str(pipeline_root / "subject_snapshot_v1"),
            str(pipeline_root / "photo_candidate_plan_v2"),
            str(pipeline_root / "render_plan_v1"),
            "/data/ecad-corpus/artifacts/photo_candidate_plan_v1",
            "/data/ecad-corpus/runs/set_level_matching_benchmark_v1/legacy_overlap_joint_selection_v8",
            "/data/ecad-corpus/runs/set_level_matching_benchmark_v1/legacy_overlap_joint_human_overlay_v3",
            "/data/ecad-corpus/runs/set_level_matching_benchmark_v1/legacy_overlap_render_bank_merge_v2",
        ],
        "retained_role": "historical calibration, evaluation, and provenance evidence",
        "exact_equivalent_reuse": [
            "normalization_v2 selected materializations with verified upstream checksums",
            "SAM/Gemini/multiplicity observations after exact checksum verification",
            "manifested photo locations after lexical/type/stat preflight",
            "LoMa k4096 features only through the content-addressed model/config cache",
            "frozen RoMaV2 weights and model commit",
        ],
        "explicitly_not_reused": [
            "historical render banks without exact recipe/projection/content equivalence",
            "historical LoMa or RoMa pair attempts",
            "historical selections, homographies, statuses, or human overlays as truth",
            "content_media_sha256_768 as raw photo identity",
        ],
        "mutation_policy": "no superseded canonical or historical product was modified or deleted",
    }
    summary = {
        "schema_version": "unified-match-pipeline-completion/v1",
        "verified_stage_success_markers": len(evidence),
        "render_plan_items": render["planned"],
        "render_succeeded": render["succeeded"],
        "render_failed": render["failed"],
        "matcher_pairs": pairs["pairs"],
        "matcher_batch1_pairs": pairs["batch1_pairs"],
        "final_window_status_counts": final_window["status_counts"],
        "accepted_registration_relations": downstream["accepted_registration_relations"],
        "stage7_primary_candidates": downstream["stage7_primary_candidates"],
        "boards_with_primary_relation": downstream["boards_with_primary_relation"],
        "boards_with_both_primary_sides": downstream["boards_with_both_primary_sides"],
        "threshold_calibration": downstream["threshold_calibration"],
        "launch_receipt_sha256": sha256_file(launch_path),
        "completion_semantics": (
            "matcher and post-matcher analysis complete; Stage 7 population/instance "
            "validation and component projection remain separate downstream work"
        ),
    }
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    evidence_path = stage / "stage_success_evidence.json"
    supersession_path = stage / "supersession_manifest.json"
    summary_path = stage / "summary.json"
    _write_json(evidence_path, {"stages": evidence})
    _write_json(supersession_path, supersession)
    _write_json(summary_path, summary)
    report = "\n".join(
        [
            "# Unified normalization-v2 matcher completion",
            "",
            f"- Registration renders: {render['succeeded']:,} succeeded; {render['failed']:,} structured failures.",
            f"- Matcher pair universe: {pairs['pairs']:,}; batch 1: {pairs['batch1_pairs']:,}.",
            f"- Accepted registration relations: {downstream['accepted_registration_relations']:,}.",
            f"- Accepted PRIMARY candidates forwarded to Stage 7: {downstream['stage7_primary_candidates']:,}.",
            f"- Boards with at least one PRIMARY relation: {downstream['boards_with_primary_relation']:,}.",
            f"- Boards with both PRIMARY sides: {downstream['boards_with_both_primary_sides']:,}.",
            "",
            "Historical products remain immutable and retained as calibration/evidence; the supersession manifest identifies the canonical replacements.",
            "Population, board-instance validation, and component projection are not asserted by this completion marker.",
            "",
        ]
    )
    report_path = stage / "report.md"
    report_path.write_text(report, encoding="utf-8")
    success = {
        "schema_version": "unified-match-pipeline-completion-success/v1",
        "stage_success_evidence_sha256": sha256_file(evidence_path),
        "supersession_manifest_sha256": sha256_file(supersession_path),
        "summary_sha256": sha256_file(summary_path),
        "report_sha256": sha256_file(report_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(pipeline_root=args.pipeline_root, output_dir=args.output_dir),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
