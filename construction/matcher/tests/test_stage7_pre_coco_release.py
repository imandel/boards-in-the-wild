from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.stage7_pre_coco_release import run


def _parquet(path: Path, rows: list[dict[str, object]] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows or [{"id": "row1"}]), path)


def test_internal_pre_coco_release_is_content_bound_and_idempotent(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    table_paths = [
        "subject_snapshot_v2/objects.parquet",
        "subject_snapshot_v2/aliases.parquet",
        "subject_snapshot_v2/subjects.parquet",
        "render_bank_v1/renders.parquet",
        "render_bank_v1/failures.parquet",
        "photo_candidate_plan_v3/candidate_plan_subjects.parquet",
        "photo_candidate_plan_v3/photo_candidate_plan.parquet",
        "downstream_analysis_v1/subject_outcomes.parquet",
        "downstream_analysis_v1/board_outcomes.parquet",
        "downstream_analysis_v1/registration_relations.parquet",
        "downstream_analysis_v1/stage7_candidates.parquet",
        "downstream_analysis_v1/calibration_rows.parquet",
        "downstream_analysis_v1/review_sample.parquet",
        "stage6_evaluation_decision_v1/adjudicated_rows.parquet",
        "stage7_population_instance_pilot_v2/reopen_requests.parquet",
        "stage7_population_instance_pilot_v2/reopen_pair_plan.parquet",
    ]
    for relative in table_paths:
        _parquet(run_root / relative)
    evidence_paths = [
        "subject_snapshot_v2/success.json",
        "render_bank_v1/success.json",
        "photo_candidate_plan_v3/success.json",
        "pair_manifest_v1/success.json",
        "downstream_analysis_v1/success.json",
        "pipeline_completion_v1/success.json",
        "pipeline_completion_v1/summary.json",
        "stage6_evaluation_decision_v1/success.json",
        "stage6_evaluation_decision_v1/summary.json",
        "stage6_evaluation_decision_v1/report.md",
        "stage7_population_instance_pilot_v2/success.json",
        "stage7_population_instance_pilot_v2/summary.json",
    ]
    for relative in evidence_paths:
        path = run_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")

    source = tmp_path / "source"
    source.mkdir()
    photo = source / "photo.jpg"
    photo.write_bytes(b"exact-photo-bytes")
    observed = photo.stat()
    plan = tmp_path / "plan"
    plan.mkdir()
    cluster_id = "cluster1"
    cluster = {
        "stage7_instance_cluster_id": cluster_id,
        "cluster_status": "human_verified_high_quality",
        "photo_file_location_id": "location1",
        "source_snapshot_id": "snapshot1",
        "logical_root_id": "legacy_hw",
        "relative_path": "photo.jpg",
        "path_bytes_b64": "",
        "catalog_size_bytes": observed.st_size,
        "catalog_mtime_ns": observed.st_mtime_ns,
    }
    _parquet(plan / "candidate_instance_clusters.parquet", [cluster])
    _parquet(
        plan / "high_quality_instances.parquet",
        [{"stage7_instance_cluster_id": cluster_id, "board_instance_id": "instance1"}],
    )
    for name in [
        "relation_cluster_crosswalk.parquet",
        "relation_dispositions.parquet",
        "high_quality_relations.parquet",
        "mapping_conflicts.parquet",
        "within_photo_overlap_evidence.parquet",
        "geometry_failures.parquet",
    ]:
        _parquet(plan / name)
    summary = {
        "pre_coco_freeze_ready": True,
        "geometry_failures": 0,
        "stage7_candidate_relations": 4,
        "candidate_instance_clusters": 3,
        "high_quality_unique_instances": 1,
        "high_quality_unique_relations": 1,
        "mapping_conflict_clusters": 0,
        "human_reviewed_relations": 1,
        "unreviewed_relation_candidates": 3,
        "competing_unreviewed_mappings": 0,
        "cluster_status_counts": {"human_verified_high_quality": 1},
        "relation_disposition_counts": {"human_verified_high_quality": 1},
        "high_quality_by_format": {"eagle": 1},
        "high_quality_by_side": {"F": 1},
    }
    (plan / "summary.json").write_text(json.dumps(summary))
    (plan / "success.json").write_text("{}\n")
    (plan / "report.md").write_text("report\n")
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text("{}\n")
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text('{"decision":"frozen"}\n')
    output = tmp_path / "release"
    success = run(
        run_root=run_root,
        stage7_plan_dir=plan,
        snapshot_acceptance=snapshot,
        decisions_jsonl=decisions,
        source_roots={"legacy_hw": source},
        code_revision="a" * 40,
        output_dir=output,
        hash_workers=1,
    )
    assert success["release_status"] == "internal_frozen"
    assert success["counts"]["stage7_high_quality_unique_instances"] == 1
    assert success["component_projection_included"] is False
    assert success["coco_included"] is False
    manifest = json.loads((output / "release-manifest.json").read_text())
    assert manifest["release_boundary"] == "stage7_pre_component_projection_pre_coco"
    hashes = pq.read_table(output / "tables/high_quality_photo_hashes.parquet").to_pylist()
    assert len(hashes) == 1 and len(hashes[0]["content_sha256"]) == 64
    assert (
        run(
            run_root=run_root,
            stage7_plan_dir=plan,
            snapshot_acceptance=snapshot,
            decisions_jsonl=decisions,
            source_roots={"legacy_hw": source},
            code_revision="a" * 40,
            output_dir=output,
            hash_workers=1,
        )
        == success
    )
