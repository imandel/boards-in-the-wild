import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from photo_ranking.evaluate_frozen_vlm_holdout import evaluate


def _write(path: Path, rows: list[dict]) -> None:
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_frozen_holdout_evaluation_is_joined_and_input_bound(tmp_path: Path):
    labels = tmp_path / "labels.parquet"
    observations = tmp_path / "observations.parquet"
    direct = tmp_path / "direct.parquet"
    label_rows = [
        {
            "subject_id": f"s{index}",
            "example_id": f"e{index}",
            "file_location_id": f"f{index}",
            "source_dataset": "test",
            "source_format": "kicad",
            "selection_bucket": "challenge",
            "sam_max_score": 0.5,
            "interpreted_human_label": label,
            "semantic_route": route,
        }
        for index, (label, route) in enumerate(
            [
                ("single_populated_matchable", "PRIMARY"),
                ("bare_sparse_physical_only", "FALLBACK"),
                ("no_useful_visible_board", "DEFERRED"),
            ]
        )
    ]
    observation_rows = [
        {
            "file_location_id": "f0",
            "predicted_label": "single_populated_matchable",
            "predicted_route": "PRIMARY",
            "status": "ok",
            "error": "",
            "estimated_batch_cost_usd": 0.01,
        },
        {
            "file_location_id": "f1",
            "predicted_label": "bare_sparse_physical_only",
            "predicted_route": "FALLBACK",
            "status": "ok",
            "error": "",
            "estimated_batch_cost_usd": 0.01,
        },
        {
            "file_location_id": "f2",
            "predicted_label": "single_populated_matchable",
            "predicted_route": "PRIMARY",
            "status": "ok",
            "error": "",
            "estimated_batch_cost_usd": 0.01,
        },
    ]
    direct_rows = [
        {
            "file_location_id": row["file_location_id"],
            "variant": "visible_substrate_v2",
            "predicted_label": label["interpreted_human_label"],
            "predicted_route": label["semantic_route"],
            "status": "ok",
            "estimated_cost_usd": 0.02,
        }
        for row, label in zip(observation_rows, label_rows, strict=True)
    ]
    _write(labels, label_rows)
    _write(observations, observation_rows)
    _write(direct, direct_rows)
    output = tmp_path / "evaluation"
    first = evaluate(
        labels_path=labels,
        observations_path=observations,
        direct_predictions_path=direct,
        output_dir=output,
    )
    second = evaluate(
        labels_path=labels,
        observations_path=observations,
        direct_predictions_path=direct,
        output_dir=output,
    )
    assert first == second
    summary = json.loads((output / "summary.json").read_text())
    assert summary["joined_rows"] == 3
    assert summary["overall"]["route_accuracy"] == pytest.approx(2 / 3)
    assert summary["overall"]["primary_precision"] == pytest.approx(0.5)
    assert summary["overall"]["expected_primary_active_route_recall"] == 1.0
    assert summary["direct_comparison"]["route_disagreements"] == 1
    assert summary["direct_comparison"]["direct_right_batch_wrong"] == 1

    observation_rows[2]["predicted_route"] = "DEFERRED"
    _write(observations, observation_rows)
    with pytest.raises(FileExistsError, match="different inputs"):
        evaluate(
            labels_path=labels,
            observations_path=observations,
            direct_predictions_path=direct,
            output_dir=output,
        )
