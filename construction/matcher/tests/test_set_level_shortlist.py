from ecad_match_bench.set_level_shortlist import _identity_score, _media_quality_score


def _row(**updates):
    row = {
        "status": "succeeded",
        "projected_in_frame_fraction": 0.9,
        "projected_area_ratio": 0.1,
        "source_grid_coverage": 1.0,
        "target_grid_coverage": 1.0,
        "inlier_count": 100,
        "inlier_ratio": 0.5,
        "symmetric_error_median": 1.0,
        "photo_path": "/source/docs/assets/img/diagram.png",
        "catalog_size_bytes": 100_000,
    }
    row.update(updates)
    return row


def test_identity_score_does_not_penalize_full_image_target_coverage():
    tight_crop = _row(target_grid_coverage=1.0)
    full_product_photo = _row(target_grid_coverage=0.25)
    assert _identity_score(tight_crop) == _identity_score(full_product_photo)


def test_media_quality_prior_prefers_product_feature_image():
    diagram = _row()
    product = _row(photo_path="/source/_product_images/26916-RTK-Postcard-Feature.jpg")
    assert _media_quality_score(product) > _media_quality_score(diagram)
