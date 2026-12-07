from __future__ import annotations

import pytest

from ecad_corpus.stage8.nominal_coco import (
    CATEGORIES,
    categorize,
    copper_terminals,
    export_nominal_coco,
    geometry_class,
)


def _pad(number: str | None, copper: bool = True) -> dict[str, object]:
    return {"electrical_pad_number": number, "has_copper": copper}


def test_copper_terminals_count_distinct_numbers_and_ignore_npth() -> None:
    # QFN: 4 signal pads + an exposed pad numbered like a signal pad + an NPTH hole.
    pads = [_pad("1"), _pad("2"), _pad("3"), _pad("4"), _pad("4"), _pad("", copper=False)]
    assert copper_terminals(pads) == (5, 4, 1)
    # Unnumbered copper pads each count once.
    assert copper_terminals([_pad(None), _pad("")]) == (2, 2, 0)
    assert copper_terminals([_pad("", copper=False)]) == (0, 0, 1)


@pytest.mark.parametrize(
    ("reference", "terminals", "expected"),
    [
        ("R12", 2, ("R", "designator_evidence_geometry_admissible")),
        ("C3", 2, ("C", "designator_evidence_geometry_admissible")),
        ("LED1", 2, ("LED", "designator_evidence_geometry_admissible")),
        ("U7", 8, ("U", "designator_evidence_geometry_admissible")),
        ("Q2", 3, ("Q", "designator_evidence_geometry_admissible")),
        ("TP4", 1, ("TP", "designator_evidence_geometry_admissible")),
        # geometry decides: a single copper terminal is board hardware whatever it is called
        ("R5", 1, ("board_hardware", "geometry_single_terminal_designator_inadmissible")),
        ("H1", 1, ("board_hardware", "geometry_single_terminal")),
        # a name the geometry contradicts does not decide the class
        ("R9", 4, ("unresolved_component", "designator_geometry_inadmissible")),
        ("U1", 2, ("unresolved_component", "designator_geometry_inadmissible")),
        ("TP9", 2, ("unresolved_component", "designator_geometry_inadmissible")),
        ("Y1", 2, ("unresolved_component", "designator_not_fpic_class")),
        ("", 6, ("unresolved_component", "no_designator")),
        ("MH1", 0, (None, "geometry_no_copper_terminal")),
        ("U3", 0, (None, "geometry_no_copper_terminal")),
    ],
)
def test_category_policy_geometry_first(reference, terminals, expected) -> None:
    assert categorize(reference, terminals) == expected
    category = expected[0]
    assert category is None or category in CATEGORIES


def test_geometry_classes() -> None:
    assert [geometry_class(n) for n in (0, 1, 2, 3, 4, 40)] == [
        "no_copper",
        "single_terminal",
        "two_terminal",
        "three_terminal",
        "multi_terminal",
        "multi_terminal",
    ]


def test_public_release_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="public_release_refused"):
        export_nominal_coco(
            merge_directory=tmp_path, output_directory=tmp_path / "out", public_release=True
        )


def test_subset_arguments_must_be_supplied_together(tmp_path) -> None:
    with pytest.raises(ValueError, match="subset_arguments_must_be_supplied_together"):
        export_nominal_coco(
            merge_directory=tmp_path,
            output_directory=tmp_path / "out",
            subset_table=tmp_path / "subset.parquet",
        )
