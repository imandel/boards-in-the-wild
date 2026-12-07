import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from photo_ranking.explore_route_policy import explore


def _write(path: Path, rows: list[dict]) -> None:
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_route_policy_selection_uses_dev_and_reports_plan_impact(tmp_path: Path):
    dev_path = tmp_path / "dev.parquet"
    test_path = tmp_path / "test.parquet"
    observations_path = tmp_path / "observations.parquet"
    sam_path = tmp_path / "sam.parquet"
    plan_path = tmp_path / "plan.parquet"
    dev = []
    observations = []
    sam = []
    for index in range(10):
        location = f"dev-primary-{index}"
        dev.append({"file_location_id": location, "semantic_route": "PRIMARY"})
        observations.append(
            {
                "file_location_id": location,
                "predicted_route": "PRIMARY",
                "predicted_label": "single_populated_matchable",
            }
        )
        sam.append({"file_location_id": location, "max_score": 0.5})
    dev.extend(
        [
            {"file_location_id": "dev-bare", "semantic_route": "PRIMARY"},
            {"file_location_id": "dev-false-bare-0", "semantic_route": "FALLBACK"},
            {"file_location_id": "dev-false-bare-1", "semantic_route": "FALLBACK"},
            {"file_location_id": "dev-false-bare-2", "semantic_route": "FALLBACK"},
            {"file_location_id": "dev-render", "semantic_route": "FALLBACK"},
        ]
    )
    observations.extend(
        [
            {
                "file_location_id": "dev-bare",
                "predicted_route": "FALLBACK",
                "predicted_label": "bare_sparse_physical_only",
            },
            *[
                {
                    "file_location_id": f"dev-false-bare-{index}",
                    "predicted_route": "FALLBACK",
                    "predicted_label": "bare_sparse_physical_only",
                }
                for index in range(3)
            ],
            {
                "file_location_id": "dev-render",
                "predicted_route": "FALLBACK",
                "predicted_label": "render_ecad_only",
            },
        ]
    )
    sam.extend(
        [
            {"file_location_id": "dev-bare", "max_score": 0.05},
            {"file_location_id": "dev-false-bare-0", "max_score": 0.0},
            {"file_location_id": "dev-false-bare-1", "max_score": 0.02},
            {"file_location_id": "dev-false-bare-2", "max_score": 0.03},
            {"file_location_id": "dev-render", "max_score": 0.5},
        ]
    )
    test = [
        {"file_location_id": "test-bare", "semantic_route": "PRIMARY"},
        {"file_location_id": "test-primary", "semantic_route": "PRIMARY"},
    ]
    observations.extend(
        [
            {
                "file_location_id": "test-bare",
                "predicted_route": "FALLBACK",
                "predicted_label": "bare_sparse_physical_only",
            },
            {
                "file_location_id": "test-primary",
                "predicted_route": "PRIMARY",
                "predicted_label": "single_populated_matchable",
            },
        ]
    )
    sam.extend(
        [
            {"file_location_id": "test-bare", "max_score": 0.05},
            {"file_location_id": "test-primary", "max_score": 0.5},
        ]
    )
    plan = [
        {
            "normalized_subject_id": "board:F",
            "file_location_id": "dev-primary-0",
            "candidate_rank": 1,
            "predicted_route": "PRIMARY",
            "sam_max_score": 0.5,
            "design_promiscuous_3plus": False,
        },
        {
            "normalized_subject_id": "board:F",
            "file_location_id": "dev-bare",
            "candidate_rank": 2,
            "predicted_route": "FALLBACK",
            "sam_max_score": 0.05,
            "design_promiscuous_3plus": False,
        },
    ]
    _write(dev_path, dev)
    _write(test_path, test)
    _write(observations_path, observations)
    _write(sam_path, sam)
    _write(plan_path, plan)
    output = tmp_path / "output"
    first = explore(
        dev_labels_path=dev_path,
        test_labels_path=test_path,
        observations_path=observations_path,
        sam_path=sam_path,
        candidate_plan_path=plan_path,
        output_dir=output,
    )
    second = explore(
        dev_labels_path=dev_path,
        test_labels_path=test_path,
        observations_path=observations_path,
        sam_path=sam_path,
        candidate_plan_path=plan_path,
        output_dir=output,
    )
    assert first == second
    summary = json.loads((output / "summary.json").read_text())
    assert summary["selection_policy"]["selected"] == "promote_bare_sam_0.05"
    assert summary["selected_test"]["primary_recall"] == 1.0
    assert summary["selected_candidate_plan_impact"]["promoted_candidate_rows"] == 1
