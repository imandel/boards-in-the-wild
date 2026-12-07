from photo_ranking.merge_whole_image_adjudication import facts, route


def test_route_aligned_labels_keep_semantics_and_matchability_distinct() -> None:
    assert route("single_populated_matchable") == "PRIMARY"
    assert route("populated_physical_unmatchable") == "DEFERRED"
    assert route("bare_sparse_physical_only") == "FALLBACK"
    assert facts("mixed_populated_and_nonprimary") == (
        "yes",
        "uncertain",
        "yes",
        "yes",
    )
