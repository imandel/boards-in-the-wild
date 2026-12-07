from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.stage7_freeze_planner import run


def _write(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _candidate(pair: str, subject: str, location: str, meta: Path) -> dict[str, object]:
    return {
        "relation_id": f"relation_{pair}",
        "pair_id": pair,
        "normalized_subject_id": subject,
        "normalized_object_id": subject.split(":", 1)[0],
        "normalization_version_id": "normalization_v2",
        "normalized_sha256": f"sha_{subject}",
        "side": subject.rsplit(":", 1)[1],
        "render_meta_path": str(meta),
        "render_meta_sha256": sha256_file(meta),
        "q75_homography_json": json.dumps(
            [[1.0, 0.0, 10.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]]
        ),
        "loma_roma_corner_delta": 0.01,
        "q75_inlier_count": 100,
        "photo_file_location_id": location,
        "source_snapshot_id": "snapshot1",
        "logical_root_id": "legacy_hw",
        "relative_path": f"{location}.jpg",
        "catalog_size_bytes": 100,
        "catalog_mtime_ns": 200,
    }


def test_stage7_freeze_withholds_unreviewed_competing_mapping(tmp_path: Path) -> None:
    meta = tmp_path / "render.json"
    meta.write_text(
        json.dumps({"canvas_size": 120, "pad_xy": [10, 10], "resized_size": [100, 80]})
    )
    candidates = [
        _candidate("p1", "object1:F", "photo1", meta),
        _candidate("p2", "object2:F", "photo1", meta),
        _candidate("p3", "object3:B", "photo2", meta),
        _candidate("p4", "object4:F", "photo3", meta),
    ]
    candidate_path = _write(tmp_path / "stage7.parquet", candidates)
    pairs = _write(
        tmp_path / "pairs.parquet",
        [
            {
                "pair_id": row["pair_id"],
                "path_bytes_b64": "",
                "content_media_sha256_768": f"media_{row['photo_file_location_id']}",
                "source_format": "eagle",
            }
            for row in candidates
        ],
    )
    adjudicated = _write(tmp_path / "adjudicated.parquet", [{"pair_id": "p1"}])
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "success.json").write_text("{}\n")
    _write(
        pilot / "relation_outcomes.parquet",
        [
            {
                "pair_id": "p1",
                "stage7_status": "accepted",
                "stage7_reason_code": "human_verified",
                "stage6_decision_id": "decision1",
            },
            {
                "pair_id": "p3",
                "stage7_status": "accepted",
                "stage7_reason_code": "human_verified",
                "stage6_decision_id": "decision3",
            },
        ],
    )
    _write(
        pilot / "board_instance_candidates.parquet",
        [
            {"board_instance_id": "instance1", "board_polygon_json": "[]"},
            {"board_instance_id": "instance3", "board_polygon_json": "[]"},
        ],
    )
    _write(
        pilot / "accepted_board_instances.parquet",
        [
            {"board_instance_id": "instance1", "board_polygon_json": "[[0,0],[1,0],[1,1]]"},
            {"board_instance_id": "instance3", "board_polygon_json": "[[0,0],[1,0],[1,1]]"},
        ],
    )
    _write(
        pilot / "accepted_relations.parquet",
        [
            {
                "accepted_relation_id": "accepted1",
                "pair_id": "p1",
                "board_instance_id": "instance1",
            },
            {
                "accepted_relation_id": "accepted3",
                "pair_id": "p3",
                "board_instance_id": "instance3",
            },
        ],
    )
    _write(pilot / "reopen_requests.parquet", [{"stage7_reopen_request_id": "request1"}])
    output = tmp_path / "freeze"
    success = run(
        stage7_candidates_path=candidate_path,
        pair_manifest_path=pairs,
        stage6_adjudicated_path=adjudicated,
        stage7_pilot_dir=pilot,
        output_dir=output,
    )
    assert success["schema_version"] == "stage7-pre-coco-freeze-planner-success/v1"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["stage7_candidate_relations"] == 4
    assert summary["candidate_instance_clusters"] == 3
    assert summary["high_quality_unique_instances"] == 1
    assert summary["mapping_conflict_clusters"] == 1
    dispositions = {
        row["pair_id"]: row["stage7_disposition"]
        for row in pq.read_table(output / "relation_dispositions.parquet").to_pylist()
    }
    assert dispositions == {
        "p1": "human_accepted_mapping_conflict",
        "p2": "competing_mapping_unreviewed",
        "p3": "human_verified_high_quality",
        "p4": "unreviewed_primary_candidate",
    }
    assert (
        run(
            stage7_candidates_path=candidate_path,
            pair_manifest_path=pairs,
            stage6_adjudicated_path=adjudicated,
            stage7_pilot_dir=pilot,
            output_dir=output,
        )
        == success
    )
