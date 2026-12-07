from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import ecad_match_bench.stage7_landmark_annotation as module


def test_landmark_annotation_materializes_blinded_exact_frames(
    tmp_path: Path, monkeypatch
) -> None:
    source_root = tmp_path / "legacy"
    render_root = tmp_path / "renders"
    source_root.mkdir()
    render_root.mkdir()
    final_rows = []
    candidates = []
    for index, side in enumerate(("F", "B"), 1):
        review_id = f"review-{index}"
        final_rows.append(
            {
                "review_id": review_id,
                "source_format": "eagle",
                "side": side,
                "final_label": module.STRICT_GOOD,
            }
        )
        photo = np.full((30 + index, 40 + index, 3), 40 * index, dtype=np.uint8)
        relative = f"photo-{index}.png"
        photo_path = source_root / relative
        assert cv2.imwrite(str(photo_path), photo)
        photo_stat = photo_path.stat()
        render = np.full((20 + index, 25 + index, 3), 70 * index, dtype=np.uint8)
        render_path = render_root / f"render-{index}.png"
        assert cv2.imwrite(str(render_path), render)
        render_sha = hashlib.sha256(render_path.read_bytes()).hexdigest()
        candidates.append(
            {
                "review_id": review_id,
                "relation_id": f"relation-{index}",
                "pair_id": f"pair-{index}",
                "normalized_subject_id": f"object-{index}:{side}",
                "source_format": "eagle",
                "side": side,
                "logical_root_id": "legacy_test",
                "photo_file_location_id": f"location-{index}",
                "source_snapshot_id": "snapshot-test",
                "relative_path": relative,
                "path_bytes_b64": "",
                "catalog_size_bytes": photo_stat.st_size,
                "catalog_mtime_ns": photo_stat.st_mtime_ns,
                "photo_width": photo.shape[1],
                "photo_height": photo.shape[0],
                "render_path": str(render_path),
                "render_sha256": render_sha,
                "q75_homography_json": json.dumps(np.eye(3).tolist()),
            }
        )
    final_path = tmp_path / "final.parquet"
    candidates_path = tmp_path / "candidates.parquet"
    pq.write_table(pa.Table.from_pylist(final_rows), final_path)
    pq.write_table(pa.Table.from_pylist(candidates), candidates_path)
    final_success = tmp_path / "final-success.json"
    evaluation_success = tmp_path / "evaluation-success.json"
    final_success.write_text("{}\n", encoding="utf-8")
    evaluation_success.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(module, "QUOTA_PER_STRATUM", 1)
    monkeypatch.setattr(module, "REPEAT_PER_STRATUM", 1)
    monkeypatch.setattr(module, "EXPECTED_STRATA", 2)
    monkeypatch.setattr(module, "EXPECTED_SUBJECTS", 2)
    output = tmp_path / "output"
    kwargs = {
        "final_labels_path": final_path,
        "final_success_path": final_success,
        "evaluation_candidates_path": candidates_path,
        "evaluation_success_path": evaluation_success,
        "legacy_roots": {"legacy_test": source_root},
        "output_dir": output,
        "code_revision": "a" * 40,
    }
    first = module.run(**kwargs)
    assert first["subjects"] == 2
    assert first["repeat_subset_subjects"] == 2
    assignment = pq.read_table(output / "review_assignment.parquet").to_pylist()
    assert len(assignment) == 2
    assert all(set(row) == {"subject_id", "cad_uri", "photo_uri", "review_order"} for row in assignment)
    assert not any("homography" in key for row in assignment for key in row)
    context = pq.read_table(output / "coordinator_context.parquet").to_pylist()
    assert all(not row["predicted_homography_visible_to_annotator"] for row in context)
    for row in assignment:
        for field in ("cad_uri", "photo_uri"):
            name = row[field].split("/", 3)[-1]
            decoded = cv2.imread(str(output / name), cv2.IMREAD_UNCHANGED)
            assert decoded is not None
    assert module.run(**kwargs) == first
