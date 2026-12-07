from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.unified_render_bank import _rasterize_boardfit, plan
from ecad_match_bench.unified_window_state import run as derive_window_state


def test_boardfit_raster_has_fixed_canvas_and_back_mirror():
    svg = b'''<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50" viewBox="0 0 100 50">
    <rect x="5" y="5" width="35" height="35" fill="black"/></svg>'''
    front, front_meta = _rasterize_boardfit(svg, side="F")
    back, back_meta = _rasterize_boardfit(svg, side="B")
    assert front.shape == (1200, 1200)
    assert front_meta["flip_x"] is False
    assert back_meta["flip_x"] is True
    assert (back[:, ::-1] == front).all()
    assert front_meta["nonzero_pixels"] > 0


def test_render_plan_preserves_blocked_subject_and_is_noop(tmp_path: Path):
    subjects = tmp_path / "subjects.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "normalized_subject_id": "object-a:F",
                    "normalized_object_id": "object-a",
                    "normalized_sha256": "a" * 64,
                    "side": "F",
                    "normalized_path_runtime": "/runtime/a.kicad_pcb",
                    "normalized_input_suffix": ".kicad_pcb",
                    "registration_render_policy": "mask_silk_edge_boardfit_v1",
                    "registration_render_eligible": True,
                    "outline_status": "validated",
                    "region_status": "not_assessed",
                },
                {
                    "normalized_subject_id": "object-b:B",
                    "normalized_object_id": "object-b",
                    "normalized_sha256": "b" * 64,
                    "side": "B",
                    "normalized_path_runtime": "/runtime/b.kicad_pcb",
                    "normalized_input_suffix": ".kicad_pcb",
                    "registration_render_policy": "no_registration_render",
                    "registration_render_eligible": False,
                    "outline_status": "missing",
                    "region_status": "none",
                },
            ]
        ),
        subjects,
    )
    output = tmp_path / "plan"
    first = plan(subjects_path=subjects, shard_count=4, output_dir=output)
    second = plan(subjects_path=subjects, shard_count=4, output_dir=output)
    assert first == second
    rows = pq.read_table(output / "work_items.parquet").to_pylist()
    assert len(rows) == 1
    assert rows[0]["normalized_subject_id"] == "object-a:F"
    assert rows[0]["normalized_input_suffix"] == ".kicad_pcb"


def test_window_state_stops_primary_and_schedules_only_unresolved(tmp_path: Path):
    pairs = tmp_path / "pairs.parquet"
    subjects = tmp_path / "subjects.parquet"
    selections = tmp_path / "selections.parquet"
    pair_rows = [
        {
            "pair_id": "accepted-1",
            "board_side_group_id": "object-a:F",
            "predicted_route": "PRIMARY",
            "matcher_batch_index": 1,
        },
        {
            "pair_id": "accepted-2",
            "board_side_group_id": "object-a:F",
            "predicted_route": "PRIMARY",
            "matcher_batch_index": 2,
        },
        {
            "pair_id": "unresolved-1",
            "board_side_group_id": "object-b:B",
            "predicted_route": "FALLBACK",
            "matcher_batch_index": 1,
        },
        {
            "pair_id": "unresolved-2",
            "board_side_group_id": "object-b:B",
            "predicted_route": "PRIMARY",
            "matcher_batch_index": 2,
        },
        {
            "pair_id": "review-only",
            "board_side_group_id": "object-b:B",
            "predicted_route": "DEFERRED",
            "matcher_batch_index": 2,
        },
    ]
    subject_rows = [
        {
            "normalized_subject_id": "object-a:F",
            "normalized_object_id": "object-a",
            "side": "F",
            "render_status": "succeeded",
        },
        {
            "normalized_subject_id": "object-b:B",
            "normalized_object_id": "object-b",
            "side": "B",
            "render_status": "succeeded",
        },
        {
            "normalized_subject_id": "object-c:F",
            "normalized_object_id": "object-c",
            "side": "F",
            "render_status": "not_planned",
        },
    ]
    pq.write_table(pa.Table.from_pylist(pair_rows), pairs)
    pq.write_table(pa.Table.from_pylist(subject_rows), subjects)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "board_side_group_id": "object-a:F",
                    "pair_id": "accepted-1",
                    "selection_status": "accepted",
                    "predicted_route": "PRIMARY",
                },
                {
                    "board_side_group_id": "object-b:B",
                    "pair_id": "unresolved-1",
                    "selection_status": "accepted",
                    "predicted_route": "FALLBACK",
                },
            ]
        ),
        selections,
    )
    output = tmp_path / "window"
    derive_window_state(
        pairs_path=pairs,
        subjects_path=subjects,
        selections_path=selections,
        current_batch=1,
        max_batches=5,
        output_dir=output,
    )
    states = {
        row["normalized_subject_id"]: row
        for row in pq.read_table(output / "subject_window_status.parquet").to_pylist()
    }
    assert states["object-a:F"]["window_status"] == "primary_accepted"
    assert states["object-b:B"]["window_status"] == "unresolved"
    assert states["object-c:F"]["window_status"] == "render_unavailable"
    next_rows = pq.read_table(output / "next_pairs.parquet").to_pylist()
    assert [row["pair_id"] for row in next_rows] == ["unresolved-2"]
