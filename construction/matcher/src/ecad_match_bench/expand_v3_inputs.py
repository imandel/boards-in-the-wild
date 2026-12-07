"""Mirror the frozen unified-matcher receipts that match-expand-v3 consumes.

The frozen production run lives on degraded storage. This builder copies an explicit,
bounded list of exact files (no directory walk) into an immutable project namespace and
proves each copy against the producing stage's own success receipt:

* every copied file's SHA-256 must appear among the values of its stage's
  ``success.json`` (``success.json`` itself and receipts without a declared digest are
  recorded as ``undeclared`` and bound only by the chain below);
* every pipeline stage's ``success.json`` must match the digest recorded in
  ``pipeline_completion_v1/stage_success_evidence.json``, whose own digest is declared by
  ``pipeline_completion_v1/success.json``.

No legacy source root is read. Paths are provenance only and never enter an identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

VERSION = "match-expand-v3-frozen-inputs/v1"

PIPELINE_STAGE_FILES: dict[str, list[str]] = {
    "subject_snapshot_v2": ["objects.parquet", "subjects.parquet", "summary.json", "success.json"],
    "photo_candidate_plan_v3": [
        "photo_candidate_plan.parquet",
        "candidate_plan_subjects.parquet",
        "summary.json",
        "success.json",
    ],
    "render_bank_v1": ["renders.parquet", "failures.parquet", "summary.json", "success.json"],
    "pair_manifest_v1": ["pairs.parquet", "subjects.parquet", "summary.json", "success.json"],
    "downstream_analysis_v1": [
        "board_outcomes.parquet",
        "calibration_rows.parquet",
        "registration_relations.parquet",
        "review_sample.parquet",
        "stage7_candidates.parquet",
        "subject_outcomes.parquet",
        "summary.json",
        "success.json",
    ],
    "pipeline_completion_v1": [
        "report.md",
        "stage_success_evidence.json",
        "summary.json",
        "supersession_manifest.json",
        "success.json",
    ],
    "joint_selection_batch5_v1": [
        "rankings.parquet",
        "selections.parquet",
        "cross_side_conflicts.parquet",
        "directness_changes.parquet",
        "summary.json",
        "success.json",
    ],
}
for _batch in range(1, 6):
    PIPELINE_STAGE_FILES[f"loma_attempts_batch{_batch}_v1_merged"] = [
        "attempts.parquet",
        "summary.json",
        "success.json",
    ]
    PIPELINE_STAGE_FILES[f"loma_shortlist_batch{_batch}_v1"] = [
        "summary.json",
        "success.json",
    ]
    PIPELINE_STAGE_FILES[f"roma_attempts_batch{_batch}_v1_merged"] = [
        "attempts.parquet",
        "input_hashes.parquet",
        "summary.json",
        "success.json",
    ]
    PIPELINE_STAGE_FILES[f"window_state_batch{_batch}_v1"] = [
        "subject_window_status.parquet",
        "summary.json",
        "success.json",
    ]
    PIPELINE_STAGE_FILES.setdefault(f"joint_selection_batch{_batch}_v1", ["summary.json", "success.json"])
    PIPELINE_STAGE_FILES[f"cascade_selection_batch{_batch}_v1"] = ["summary.json", "success.json"]

# Per-shard execution summaries are the frozen run's own unit-cost evidence.
SHARD_FILES: dict[str, list[str]] = {}
for _batch in range(1, 6):
    for _kind in ("loma_features", "loma_attempts", "roma_attempts"):
        for _shard in range(8):
            names = ["summary.json", "success.json"]
            if _kind == "loma_features":
                names.append("records.parquet")
            SHARD_FILES[f"{_kind}_batch{_batch}_v1/shard_{_shard:04d}"] = names

STAGE7_FILES: dict[str, list[str]] = {
    "stage7_pre_coco_freeze_plan_v1": [
        "candidate_instance_clusters.parquet",
        "geometry_failures.parquet",
        "high_quality_instances.parquet",
        "high_quality_relations.parquet",
        "mapping_conflicts.parquet",
        "relation_cluster_crosswalk.parquet",
        "relation_dispositions.parquet",
        "within_photo_overlap_evidence.parquet",
        "report.md",
        "request.json",
        "summary.json",
        "success.json",
    ],
    "stage7_accepted_mappings_v2": [
        "accepted_mappings.parquet",
        "reviewed_nonpromoted_mappings.parquet",
        "request.json",
        "summary.json",
        "success.json",
    ],
    "stage7_multiboard_candidate_evaluation_v1": [
        "evaluation_candidates.parquet",
        "media_manifest.parquet",
        "review_assignment.parquet",
        "review_guidelines.md",
        "review_spec.json",
        "source_preflight.parquet",
        "report.md",
        "request.json",
        "summary.json",
        "success.json",
    ],
    "stage7_multiboard_candidate_evaluation_completion_v1": ["summary.json", "success.json"],
    "stage7_paper_evaluation_v1": [
        "evaluation_candidates.parquet",
        "media_manifest.parquet",
        "policy.json",
        "reviewer1_assignment.parquet",
        "reviewer2_assignment.parquet",
        "review_guidelines.md",
        "review_spec.json",
        "sampling_frame.parquet",
        "source_preflight.parquet",
        "report.md",
        "request.json",
        "summary.json",
        "success.json",
    ],
    "stage7_paper_final_adjudication_v1": [
        "final_adjudicated_labels.parquet",
        "precision_metrics.parquet",
        "report.md",
        "request.json",
        "summary.json",
        "success.json",
    ],
}

TOP_LEVEL_PATTERNS = [f"pipeline_launch_v{index}.json" for index in range(1, 26)] + [
    "render_launch_v1.json",
    "run_loma_features_wave_v1.sbatch",
    "run_loma_match_wave_v1.sbatch",
    "run_roma_wave_v1.sbatch",
    "build_shortlist_wave_v1.sbatch",
    "analyze_cascade_wave_v1.sbatch",
    "joint_selection_wave_v1.sbatch",
    "window_state_wave_v1.sbatch",
    "run_downstream_analysis_v1.sbatch",
    "run_loma_features_batch1_v1.sbatch",
    "run_loma_match_batch1_v1.sbatch",
    "run_roma_batch1_v1.sbatch",
    "build_shortlist_batch1_v1.sbatch",
    "analyze_cascade_batch1_v1.sbatch",
    "joint_selection_batch1_v1.sbatch",
    "window_state_batch1_v1.sbatch",
    "merge_loma_wave_v1.sbatch",
    "merge_roma_wave_v1.sbatch",
    "merge_roma_batch1_v1.sbatch",
    "merge_loma_batch1_v1.sbatch",
    "finalize_pipeline_v1.sbatch",
    "compose_pairs_v1.sbatch",
]

CHARACTERIZATION_FILES = [
    "design_metrics.parquet",
    "accepted_relations.parquet",
    "request.json",
    "summary.json",
    "success.json",
]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _declared_digests(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for item in value.values():
            found |= _declared_digests(item)
    elif isinstance(value, list):
        for item in value:
            found |= _declared_digests(item)
    elif isinstance(value, str) and len(value) == 64:
        found.add(value)
    return found


def _copy_verified(source: Path, destination: Path) -> dict[str, Any]:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"not a regular file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    source_digest = sha256_file(source)
    copy_digest = sha256_file(destination)
    if source_digest != copy_digest:
        raise ValueError(f"copy digest mismatch: {source}")
    return {"sha256": copy_digest, "size_bytes": destination.stat().st_size}


def build(
    *,
    pipeline_root: Path,
    characterization_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if not success_path.is_file():
            raise FileExistsError(f"incomplete output exists: {output_dir}")
        success = json.loads(success_path.read_text(encoding="utf-8"))
        manifest = output_dir / "manifest.json"
        if sha256_file(manifest) != success["manifest_sha256"]:
            raise ValueError("mirror manifest checksum mismatch")
        return success
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    records: list[dict[str, Any]] = []

    def mirror(group: str, relative_dir: str, names: list[str], root: Path) -> None:
        receipt_path = root / relative_dir / "success.json"
        declared = (
            _declared_digests(json.loads(receipt_path.read_text(encoding="utf-8")))
            if receipt_path.is_file()
            else set()
        )
        for name in names:
            source = root / relative_dir / name
            relative = Path(group) / relative_dir / name
            evidence = _copy_verified(source, stage / relative)
            if name == "success.json":
                binding = "stage_receipt"
            elif evidence["sha256"] in declared:
                binding = "declared_by_stage_receipt"
            elif name.endswith((".json", ".md", ".sbatch")):
                binding = "undeclared_provenance"
            else:
                raise ValueError(f"{relative} digest is not declared by its stage receipt")
            records.append(
                {
                    "relative_path": str(relative),
                    "source_path": str(source),
                    "binding": binding,
                    **evidence,
                }
            )

    for relative_dir, names in PIPELINE_STAGE_FILES.items():
        mirror("unified_match_pipeline_v1", relative_dir, names, pipeline_root)
    for relative_dir, names in SHARD_FILES.items():
        mirror("unified_match_pipeline_v1", relative_dir, names, pipeline_root)
    for relative_dir, names in STAGE7_FILES.items():
        mirror("unified_match_pipeline_v1", relative_dir, names, pipeline_root)
    mirror("unified_match_pipeline_v1", ".", TOP_LEVEL_PATTERNS, pipeline_root)
    mirror("paper_figures_v1", characterization_dir.name, CHARACTERIZATION_FILES, characterization_dir.parent)

    # Chain: completion success -> stage evidence -> each pipeline stage receipt.
    completion = stage / "unified_match_pipeline_v1/pipeline_completion_v1"
    completion_success = json.loads((completion / "success.json").read_text(encoding="utf-8"))
    evidence_path = completion / "stage_success_evidence.json"
    if sha256_file(evidence_path) != completion_success["stage_success_evidence_sha256"]:
        raise ValueError("completion evidence digest mismatch")
    stage_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))["stages"]
    chain = {}
    for item in stage_evidence:
        name = Path(item["path"]).name
        receipt = stage / "unified_match_pipeline_v1" / name / "success.json"
        if receipt.is_file():
            if sha256_file(receipt) != item["success_sha256"]:
                raise ValueError(f"stage receipt not bound by completion evidence: {name}")
            chain[name] = "bound_by_completion_evidence"
    manifest = {
        "schema_version": VERSION,
        "files": sorted(records, key=lambda row: row["relative_path"]),
        "file_count": len(records),
        "total_bytes": sum(int(row["size_bytes"]) for row in records),
        "pipeline_stage_receipt_chain": dict(sorted(chain.items())),
        "completion_success_sha256": sha256_file(completion / "success.json"),
        "legacy_roots_read": False,
        "directories_enumerated": False,
    }
    manifest_path = stage / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": f"{VERSION}-success",
        "manifest_sha256": sha256_file(manifest_path),
        "file_count": len(records),
        "completion_success_sha256": manifest["completion_success_sha256"],
    }
    (stage / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-root", type=Path, required=True)
    parser.add_argument("--characterization-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                pipeline_root=args.pipeline_root,
                characterization_dir=args.characterization_dir,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
