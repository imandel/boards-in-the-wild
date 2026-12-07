from photo_ranking.evaluate_whole_image_semantic_review import (
    interpret_label,
    quality,
    route,
)


def test_comment_preserves_raw_decision_but_interprets_visible_bare_side() -> None:
    label, basis = interpret_label(
        "single_populated_physical_visible",
        "technicaly the back side but it happens to be bare",
    )
    assert label == "bare_sparse_physical_only"
    assert basis == "explicit_comment_visible_backside_is_bare"
    assert route(label) == "FALLBACK"


def test_quality_is_separate_from_semantics() -> None:
    assert quality("blurry") == "blurry_or_weak"
    assert quality("too blurry") == "unusable"
    assert quality("cropped PCB not usable on its own") == "unusable"
    assert route("single_populated_physical_visible") == "PRIMARY"
