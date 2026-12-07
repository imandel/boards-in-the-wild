"""Copy exact, named /data input files into a Pierson namespace for the HF release.

/data is degraded: this reads only the exact files named in INPUTS (no listing,
no recursion), hashes each while copying, and writes manifest.json + success.json.
The destination is a fresh namespace; an existing complete namespace is a no-op.

Usage: python stage_inputs.py <output_root> [base|rights]
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

SCHEMA = "release-hf-v1-inputs/v1"
JU = "/data/ecad-corpus"
RD = f"{JU}/runs/paper_release_planning_v1"
PLAN = f"{JU}/releases/ecad-corpus-v1/plan-ecad-accepted-v2"
MAT = f"{JU}/releases/ecad-corpus-v1/materialization-ecad-only-v1/merged"
SEED = f"{JU}/runs/stage8_component_corpus_v1/seed_plan_v2"
META = f"{JU}/snapshots/legacy_import_2026_07_v2/source_metadata/d8ce7cf088adfb998cd8875861f19896623d28c7d0716148afcb6a2e05e2c15a"
NORM = f"{JU}/runs/normalization_v2"

# (relative destination, exact source path)
INPUTS: list[tuple[str, str]] = [
    *(
        (f"rights_decisions_submission_v2/{name}", f"{RD}/rights_decisions_submission_v2/{name}")
        for name in (
            "asset_rights_decisions.parquet",
            "candidate_rights_decisions.parquet",
            "paper_release_methodology.md",
            "paper_release_numbers.json",
            "paper_release_table.md",
            "policy.json",
            "project_rights_summary.parquet",
            "success.json",
            "summary.json",
        )
    ),
    *(
        (f"rights_research_v6/{name}", f"{RD}/rights_research_v6/{name}")
        for name in (
            "build_research_union.py",
            "candidate_rights_research.parquet",
            "policy.json",
            "project_group_rights_research.parquet",
            "raw_asset_rights_research.parquet",
            "success.json",
            "summary.json",
        )
    ),
    *(
        (f"offline_census_v3/{name}", f"{RD}/offline_census_v3/{name}")
        for name in (
            "candidate_offline_census.parquet",
            "format_breakdown.parquet",
            "metric_definitions.json",
            "paper_release_numbers.draft.json",
            "raw_asset_locator_census.parquet",
            "report.md",
            "source_breakdown.parquet",
            "source_locator_census.parquet",
            "success.json",
        )
    ),
    *(
        (f"plan-ecad-accepted-v2/{name}", f"{PLAN}/{name}")
        for name in (
            "board_candidates.parquet",
            "canonical_objects.parquet",
            "normalized_objects.parquet",
            "project_groups.parquet",
            "raw_assets.parquet",
            "source_record_scope.parquet",
            "success.json",
            "summary.json",
        )
    ),
    *(
        (f"materialization-ecad-only-v1/{name}", f"{MAT}/{name}")
        for name in ("objects.parquet", "raw_asset_materializations.parquet", "success.json")
    ),
    *(
        (f"seed_plan_v2/{name}", f"{SEED}/{name}")
        for name in (
            "corpus_relations.parquet",
            "exclusions_abstentions.parquet",
            "family_evidence.parquet",
            "human_confirmed_seed_relations.parquet",
            "input_manifest.json",
            "proposed_development_split.parquet",
            "request.json",
            "success.json",
            "summary.json",
        )
    ),
    *(
        (f"source_metadata/{name}", f"{META}/{name}")
        for name in ("file_claims.parquet", "source_metadata_issues.parquet", "success.json")
    ),
    *(
        (f"normalization_v2/{name}", f"{NORM}/{name}")
        for name in (
            "attempts.parquet",
            "recovery_candidates.parquet",
            "selected_recoveries.parquet",
            "success.json",
            "summary.json",
        )
    ),
]


# Second namespace (release-hf-v1-inputs-rights): license evidence behind the decisions.
RIGHTS_INPUTS: list[tuple[str, str]] = [
    *(
        (f"rights_research_{v}/{name}", f"{RD}/rights_research_{v}/{name}")
        for v, names in (
            ("v1", ("github_repository_license_observations.parquet", "success.json", "summary.json")),
            ("v2", ("github_custom_license_observations.parquet", "success.json", "summary.json")),
            ("v3", ("ohwr_license_url_observations.parquet", "success.json", "summary.json")),
            ("v4", ("ohwr_gitlab_root_license_observations.parquet", "success.json", "summary.json")),
        )
        for name in names
    ),
    *(
        (f"license_evidence_v3/{name}", f"{RD}/license_evidence_v3/execution/merged/{name}")
        for name in (
            "license_claim_results.parquet",
            "license_expression_summary.parquet",
            "project_license_evidence_summary.parquet",
            "report.md",
            "rights_observations.parquet",
            "success.json",
        )
    ),
]
# Third namespace (release-hf-v1-inputs-catalog): accepted Stage 1 catalog records.
SNAP = f"{JU}/snapshots/legacy_import_2026_07_v2"
CATALOG_INPUTS: list[tuple[str, str]] = [
    *(
        (f"catalog/{root}/{name}", f"{SNAP}/{root}/catalog/{digest}/merged/{name}")
        for root, digest in (
            ("legacy_hw", "1b77954fac913d803670a472ccceb7ecdd7871ad08445bbd9a54bb933a5d4041"),
            ("legacy_oshwa", "d8720805ed69f1106df9e3b8d6b7daa2dbdc2a0cd80e342ffb77686698f9abcc"),
        )
        for name in ("records.parquet", "success.json")
    ),
]
# Fourth namespace (release-hf-v1-inputs-eval): landmark evaluation and completions.
UMP = f"{JU}/runs/unified_match_pipeline_v1"
EVAL_INPUTS: list[tuple[str, str]] = [
    *(
        (f"stage7_registration_landmark_analysis_v1/{name}",
         f"{UMP}/stage7_registration_landmark_analysis_v1/{name}")
        for name in (
            "format_side_metrics.parquet", "primary_landmark_errors.parquet",
            "primary_relation_metrics.parquet", "primary_unusable_subjects.parquet",
            "repeat_corner_transform_errors.parquet", "repeat_cross_annotation_errors.parquet",
            "repeat_relation_metrics.parquet", "report.md", "request.json", "success.json",
            "summary.json",
        )
    ),
    *(
        (f"stage7_registration_landmark_annotation_v1/{name}",
         f"{UMP}/stage7_registration_landmark_annotation_v1/{name}")
        for name in (
            "coordinator_context.parquet", "repeat_subset.parquet", "report.md", "request.json",
            "review_assignment.parquet", "review_guidelines.md", "review_spec.json",
            "source_manifest.parquet", "success.json", "summary.json",
        )
    ),
    *(
        (f"{d}/{name}", f"{UMP}/{d}/{name}")
        for d in (
            "stage7_registration_landmark_annotation_completion_v1",
            "stage7_multiboard_candidate_evaluation_completion_v1",
        )
        for name in ("success.json", "summary.json")
    ),
]
# Fifth namespace (release-hf-v1-inputs-decisions): the human decision authorities
# named (with checksums) by the completion receipts above.
DECISION_INPUTS: list[tuple[str, str]] = [
    (f"{d}/decisions/{name}", f"{JU}/reviews/{d}/decisions/{name}")
    for d in (
        "stage7_registration_landmark_annotation_v1",
        "stage7_registration_landmark_repeat_v1",
        "stage7_multiboard_candidate_evaluation_v1",
    )
    for name in ("decisions.parquet", "status.json")
]
SETS = {
    "base": INPUTS,
    "rights": RIGHTS_INPUTS,
    "catalog": CATALOG_INPUTS,
    "eval": EVAL_INPUTS,
    "decisions": DECISION_INPUTS,
}


def _copy(source: Path, destination: Path) -> tuple[str, int, int]:
    before = source.stat()
    digest = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, destination.open("wb") as writer:
        for block in iter(lambda: reader.read(4 << 20), b""):
            digest.update(block)
            writer.write(block)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"source changed during copy: {source}")
    os.chmod(destination, 0o640)
    return digest.hexdigest(), before.st_size, before.st_mtime_ns


def main() -> None:
    output = Path(sys.argv[1])
    inputs = SETS[sys.argv[2] if len(sys.argv) > 2 else "base"]
    if (output / "success.json").is_file():
        print(f"no-op: {output} already complete")
        return
    staging = output.with_name(output.name + ".partial")
    staging.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (relative, source) in enumerate(inputs, 1):
        destination = staging / relative
        started = time.monotonic()
        sha, size, mtime = _copy(Path(source), destination)
        rows.append(
            {
                "relative_path": relative,
                "sha256": sha,
                "size_bytes": size,
                "source_mtime_ns": mtime,
                "source_path": source,
            }
        )
        print(
            f"[{index}/{len(inputs)}] {relative} {size} B {time.monotonic() - started:.1f}s",
            flush=True,
        )
    manifest = {
        "schema_version": SCHEMA,
        "purpose": "exact named inputs for the Hugging Face release build (degraded /data)",
        "directories_enumerated": False,
        "legacy_roots_read": False,
        "files": rows,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    manifest_sha = hashlib.sha256((staging / "manifest.json").read_bytes()).hexdigest()
    (staging / "success.json").write_text(
        json.dumps({"schema_version": SCHEMA, "manifest_sha256": manifest_sha, "files": len(rows)})
        + "\n"
    )
    if output.exists():
        raise RuntimeError(f"incomplete destination exists; inspect by hand: {output}")
    staging.rename(output)
    print(f"done: {output}")


if __name__ == "__main__":
    main()
