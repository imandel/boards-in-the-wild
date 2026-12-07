from __future__ import annotations

from ecad_match_bench.stage7_paper_evaluation import _build_sampling_frame


def _candidate(index: int, source_format: str, side: str, *, hint: str | None = None):
    pair = f"pair{index}"
    return (
        {
            "pair_id": pair,
            "normalized_subject_id": f"object{index}:{side}",
            "normalized_object_id": f"object{index}",
            "photo_file_location_id": f"photo{index}",
            "project_group_ids": [f"project{index}"],
            "predicted_route": "PRIMARY",
            "predicted_label": "single_populated_matchable",
            "loma_roma_corner_delta": 0.01,
            "side": side,
        },
        {
            "stage7_instance_cluster_id": f"cluster{index}",
            "content_media_sha256_768_hint": hint or f"visual{index}",
            "relation_count": 1,
            "reviewed_relation_count": 0,
        },
        {"pair_id": pair, "stage7_instance_cluster_id": f"cluster{index}"},
        {"pair_id": pair, "source_format": source_format},
    )


def test_paper_sample_is_deterministic_stratified_and_leakage_excluded() -> None:
    formats = ["eagle", "hw_altium", "kicad", "hw_allegro"]
    candidates = []
    clusters = []
    crosswalk = []
    dispositions = []
    index = 0
    for source_format in formats:
        for side in ("F", "B"):
            for _ in range(3):
                rows = _candidate(index, source_format, side)
                for target, row in zip(
                    (candidates, clusters, crosswalk, dispositions), rows, strict=True
                ):
                    target.append(row)
                index += 1
    # This candidate is otherwise eligible but shares the development object's project group.
    leaked = _candidate(index, "eagle", "F")
    leaked[0]["project_group_ids"] = ["development-project"]
    for target, row in zip(
        (candidates, clusters, crosswalk, dispositions), leaked, strict=True
    ):
        target.append(row)
    index += 1
    # Two rows share a visual group, so only one can enter the sampling frame.
    for _ in range(2):
        duplicate = _candidate(index, "eagle", "F", hint="duplicate-visual")
        for target, row in zip(
            (candidates, clusters, crosswalk, dispositions), duplicate, strict=True
        ):
            target.append(row)
        index += 1
    development_rows = [
        {
            "pair_id": "development-pair",
            "normalized_object_id": "development-object",
            "photo_file_location_id": "development-photo",
        }
    ]
    candidates.append(
        {
            "pair_id": "development-pair",
            "normalized_subject_id": "development-object:F",
            "normalized_object_id": "development-object",
            "photo_file_location_id": "development-photo",
            "project_group_ids": ["development-project"],
            "predicted_route": "PRIMARY",
            "predicted_label": "single_populated_matchable",
            "loma_roma_corner_delta": 0.01,
            "side": "F",
        }
    )
    clusters.append(
        {
            "stage7_instance_cluster_id": "development-cluster",
            "content_media_sha256_768_hint": "development-visual",
            "relation_count": 1,
            "reviewed_relation_count": 1,
        }
    )
    crosswalk.append(
        {
            "pair_id": "development-pair",
            "stage7_instance_cluster_id": "development-cluster",
        }
    )
    dispositions.append({"pair_id": "development-pair", "source_format": "eagle"})
    allocations = {(source_format, side): 1 for source_format in formats for side in ("F", "B")}
    first = _build_sampling_frame(
        candidates=candidates,
        clusters=clusters,
        crosswalk=crosswalk,
        dispositions=dispositions,
        development_rows=development_rows,
        allocations=allocations,
        seed="test-seed",
    )
    second = _build_sampling_frame(
        candidates=candidates,
        clusters=clusters,
        crosswalk=crosswalk,
        dispositions=dispositions,
        development_rows=development_rows,
        allocations=allocations,
        seed="test-seed",
    )
    assert first == second
    frame, selected, summary = first
    assert len(selected) == 8
    assert len({row["content_media_sha256_768_hint"] for row in selected}) == 8
    assert len([row for row in frame if row["content_media_sha256_768_hint"] == "duplicate-visual"]) == 1
    assert not any("development-project" in row["project_group_ids"] for row in selected)
    assert summary["selected_by_format_side"] == {
        "eagle:B": 1,
        "eagle:F": 1,
        "hw_allegro:B": 1,
        "hw_allegro:F": 1,
        "hw_altium:B": 1,
        "hw_altium:F": 1,
        "kicad:B": 1,
        "kicad:F": 1,
    }
