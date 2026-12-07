from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.stage7_paper_reviewer_extension import run


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_additional_reviewer_assignment_is_closed_distinct_and_idempotent(
    tmp_path: Path,
) -> None:
    candidates = tmp_path / "candidates.parquet"
    reviewer1 = tmp_path / "reviewer1.parquet"
    reviewer2 = tmp_path / "reviewer2.parquet"
    success = tmp_path / "evaluation-success.json"
    rows = [
        {"review_id": f"review{i}", "overview_uri": f"media://evaluation/media/{i}.jpg"}
        for i in range(12)
    ]
    _write(candidates, rows)
    _write(
        reviewer1,
        [
            {**row, "review_status": "unresolved", "review_order": index}
            for index, row in enumerate(rows, 1)
        ],
    )
    _write(
        reviewer2,
        [
            {**row, "review_status": "unresolved", "review_order": index}
            for index, row in enumerate(reversed(rows), 1)
        ],
    )
    success.write_text("{}\n")
    output = tmp_path / "output"
    first = run(
        evaluation_candidates_path=candidates,
        evaluation_success_path=success,
        reviewer1_assignment_path=reviewer1,
        reviewer2_assignment_path=reviewer2,
        reviewer_id="paper_reviewer_c",
        output_dir=output,
        code_revision="a" * 40,
    )
    assignment = pq.read_table(output / "reviewer_assignment.parquet").to_pylist()
    assert len(assignment) == 12
    assert {row["review_id"] for row in assignment} == {row["review_id"] for row in rows}
    assert [row["review_id"] for row in assignment] != [row["review_id"] for row in rows]
    assert [row["review_id"] for row in assignment] != [
        row["review_id"] for row in reversed(rows)
    ]
    assert set(assignment[0]) == {
        "review_id",
        "overview_uri",
        "review_status",
        "review_order",
    }
    assert (
        run(
            evaluation_candidates_path=candidates,
            evaluation_success_path=success,
            reviewer1_assignment_path=reviewer1,
            reviewer2_assignment_path=reviewer2,
            reviewer_id="paper_reviewer_c",
            output_dir=output,
            code_revision="a" * 40,
        )
        == first
    )
