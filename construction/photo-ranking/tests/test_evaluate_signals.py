from photo_ranking.evaluate_signals import summary


def test_summary_reports_ranked_accepted_recall() -> None:
    groups = {
        "one": [
            {"example_id": "negative", "is_accepted_reference": False, "benchmark_bucket": "hard"},
            {"example_id": "accepted", "is_accepted_reference": True, "benchmark_bucket": "hard"},
        ]
    }
    rows = summary(groups, {"accepted": 0.8, "negative": 0.2}, [1, 2])
    assert rows[0]["accepted_reference_recall"] == 1.0
    assert rows[1]["selected"] == 2
