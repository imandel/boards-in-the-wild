from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.stage7_pilot import run


def _parquet(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _candidate(
    *,
    pair_id: str,
    subject: str,
    render: Path,
    photo: Path,
    photo_location: str,
    label: str,
) -> dict[str, object]:
    observed = photo.stat()
    return {
        "relation_id": f"relation_{pair_id}",
        "pair_id": pair_id,
        "normalized_subject_id": subject,
        "normalized_object_id": subject.split(":", 1)[0],
        "side": subject.rsplit(":", 1)[1],
        "render_path": str(render),
        "render_sha256": sha256_file(render),
        "photo_file_location_id": photo_location,
        "photo_path": str(photo),
        "source_snapshot_id": "snapshot1",
        "logical_root_id": "legacy_hw",
        "relative_path": photo.name,
        "catalog_size_bytes": observed.st_size,
        "catalog_mtime_ns": observed.st_mtime_ns,
        "q75_homography_json": json.dumps(
            [[1.5, 0.0, 10.0], [0.0, 1.5, 12.0], [0.0, 0.0, 1.0]]
        ),
        "sam_instance_count": 2 if label == "mixed_populated_and_nonprimary" else 1,
        "predicted_label": label,
    }


def _review(candidate: dict[str, object], label: str, order: int) -> dict[str, object]:
    return {
        "pair_id": candidate["pair_id"],
        "selection_status": "accepted",
        "predicted_route": "PRIMARY",
        "path_bytes_b64": "",
        "source_format": "eagle" if order == 1 else "kicad",
        "review_id": f"review{order}",
        "decision_id": f"decision{order}",
        "review_label": label,
    }


def test_stage7_pilot_materializes_instances_and_reopen_plan(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    photo_path = source / "photo.jpg"
    photo = np.zeros((100, 120, 3), dtype=np.uint8)
    photo[15:85, 20:105] = (25, 120, 40)
    assert cv2.imwrite(str(photo_path), photo)
    render_path = tmp_path / "render.png"
    render = np.zeros((50, 50), dtype=np.uint8)
    render[5:45, 6:44] = 255
    assert cv2.imwrite(str(render_path), render)

    good = _candidate(
        pair_id="pair_good",
        subject="object1:F",
        render=render_path,
        photo=photo_path,
        photo_location="photo1",
        label="single_populated_matchable",
    )
    bare = _candidate(
        pair_id="pair_bare",
        subject="object2:B",
        render=render_path,
        photo=photo_path,
        photo_location="photo1",
        label="mixed_populated_and_nonprimary",
    )
    candidates = _parquet(tmp_path / "stage7.parquet", [good, bare])
    adjudicated = _parquet(
        tmp_path / "adjudicated.parquet",
        [
            _review(good, "correct_populated_board_instance", 1),
            _review(bare, "correct_identity_bare_or_unpopulated", 2),
        ],
    )
    decision_success = tmp_path / "decision_success.json"
    decision_success.write_text("{}\n")
    alternate = {
        "pair_id": "pair_alternate",
        "normalized_subject_id": "object2:B",
        "photo_file_location_id": "photo2",
        "predicted_route": "PRIMARY",
        "predicted_label": "single_populated_matchable",
        "candidate_rank": 9,
    }
    pairs = _parquet(tmp_path / "pairs.parquet", [alternate])
    pair_success = tmp_path / "pair_success.json"
    pair_success.write_text("{}\n")
    rankings = _parquet(
        tmp_path / "rankings.parquet",
        [{"pair_id": "pair_good"}, {"pair_id": "pair_bare"}],
    )
    output = tmp_path / "output"
    success = run(
        stage7_candidates_path=candidates,
        stage6_adjudicated_path=adjudicated,
        stage6_decision_success_path=decision_success,
        pair_manifest_path=pairs,
        pair_manifest_success_path=pair_success,
        final_rankings_path=rankings,
        source_roots={"legacy_hw": source},
        output_dir=output,
    )
    assert success["schema_version"] == "stage7-population-instance-pilot-success/v2"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["pilot_relations"] == 2
    assert summary["accepted_board_instances"] == 1
    assert summary["reopen_requests"] == 1
    assert summary["reopen_pair_plan_rows"] == 1
    assert summary["same_photo_instance_refinement_requests"] == 1
    assert summary["component_projection_pilot_allowed"] is True
    assert summary["stage7_scaleout_allowed"] is False
    attempts = pq.read_table(output / "instance_attempts.parquet").to_pylist()
    assert attempts[0]["implementation_version"] == "stage7-population-instance-pilot/v2"
    assert attempts[0]["config_fingerprint"]
    assert attempts[0]["runtime_seconds"] >= 0
    assert attempts[0]["created_at"]
    assert attempts[0]["tool_versions"]

    instances = pq.read_table(output / "accepted_board_instances.parquet").to_pylist()
    assert len(instances) == 1
    polygon = json.loads(instances[0]["board_polygon_json"])
    assert len(polygon) == 4
    assert all(0 <= x <= 120 and 0 <= y <= 100 for x, y in polygon)
    assert instances[0]["axis_crop_path"].startswith("media/")
    assert (output / instances[0]["axis_crop_path"]).is_file()
    relations = pq.read_table(output / "accepted_relations.parquet").to_pylist()
    assert relations[0]["population_verified"] is True
    requests = pq.read_table(output / "reopen_requests.parquet").to_pylist()
    assert requests[0]["reopen_planning_status"] == "planned_manifested_continuation"
    assert requests[0]["stage7_reopen_action"].startswith("refine_same_photo_instances")
    plan = pq.read_table(output / "reopen_pair_plan.parquet").to_pylist()
    assert plan[0]["pair_id"] == "pair_alternate"

    assert (
        run(
            stage7_candidates_path=candidates,
            stage6_adjudicated_path=adjudicated,
            stage6_decision_success_path=decision_success,
            pair_manifest_path=pairs,
            pair_manifest_success_path=pair_success,
            final_rankings_path=rankings,
            source_roots={"legacy_hw": source},
            output_dir=output,
        )
        == success
    )
