from __future__ import annotations

from ecad_match_bench.stage7_landmark_repeat import (
    _repeat_subject_id,
    _review_spec,
    build_rows,
)


def test_build_rows_rekeys_and_blinds_reserved_repeat_subjects() -> None:
    primary = []
    repeat = []
    context = []
    for format_index, source_format in enumerate(("eagle", "hw_allegro", "hw_altium", "kicad")):
        for side in ("F", "B"):
            for copy in range(2):
                subject = f"landmark_annotation_{format_index}_{side}_{copy}"
                primary.append(
                    {
                        "subject_id": subject,
                        "cad_uri": f"media://registration-landmarks/assets/{subject}__cad.png",
                        "photo_uri": f"media://registration-landmarks/assets/{subject}__photo.png",
                        "review_order": len(primary) + 1,
                    }
                )
                repeat.append(
                    {
                        "subject_id": subject,
                        "review_id": f"review-{subject}",
                        "source_format": source_format,
                        "side": side,
                        "secondary_status": "reserved_not_in_primary_assignment",
                    }
                )
                context.append(
                    {
                        "subject_id": subject,
                        "relation_id": f"relation-{subject}",
                        "pair_id": f"pair-{subject}",
                        "repeat_subset": True,
                    }
                )
    assignment, crosswalk = build_rows(primary, repeat, context)
    assert len(assignment) == 16
    assert len(crosswalk) == 16
    assert {row["review_order"] for row in assignment} == set(range(1, 17))
    assert {row["subject_id"] for row in assignment}.isdisjoint(
        {row["subject_id"] for row in primary}
    )
    assert {
        row["repeat_subject_id"] for row in crosswalk
    } == {row["subject_id"] for row in assignment}
    assert _repeat_subject_id(primary[0]["subject_id"]).startswith("landmark_repeat_")


def test_repeat_spec_does_not_expose_prior_annotation_metadata() -> None:
    spec = _review_spec()
    assert spec["task"]["id"] == "stage7_registration_landmark_repeat_v1"
    assert spec["metadata"] == []
    assert spec["layout"]["mode"] == "point_correspondence"
