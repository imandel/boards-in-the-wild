from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecad_match_bench.legacy_near_miss import CorpusError, build


def write_table(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def fixture(tmp_path: Path, *, missing_media: bool = False) -> Path:
    hw_records = tmp_path / "hw_records.parquet"
    write_table(
        hw_records,
        [
            {
                "relative_path": "photos/a.jpg",
                "file_location_id": "photo-location-a",
                "entry_type": "file",
            },
            {
                "relative_path": "cad/a.kicad_pcb",
                "file_location_id": "cad-location-a",
                "entry_type": "file",
            },
        ],
    )
    normalized = tmp_path / "normalized.parquet"
    write_table(
        normalized,
        [
            {
                "normalized_board_id": "board-a",
                "source_sha256": "a" * 64,
                "source_cad_path": "/legacy/hw/cad/a.kicad_pcb",
                "cad_asset_id": "cad-a",
                "design_id": "design-a",
                "source_format": "kicad",
            }
        ],
    )
    hand_rows = tmp_path / "hand_rows.parquet"
    common = {
        "normalized_board_id": "board-a",
        "side": "F",
        "source_photo_path": "/legacy/hw/photos/a.jpg",
        "score": 12.5,
        "inliers": 24,
        "spread": 0.4,
        "render_variant": "clip_bold",
        "source_format": "kicad",
        "design_id": "design-a",
        "H_raw_json": "[[1,0,0],[0,1,0],[0,0,1]]",
    }
    write_table(
        hand_rows,
        [{**common, "label_index": 1, "match_candidate_id": "candidate-hand"}],
    )
    hand_labels = tmp_path / "hand_labels.parquet"
    write_table(
        hand_labels,
        [
            {
                "label_index": 1,
                "match_candidate_id": "candidate-hand",
                "user_decision": "fixable",
                "user_note": "close",
                "labeled_at": "2026-01-01T00:00:00Z",
            }
        ],
    )
    hand_media = tmp_path / "hand_media"
    (hand_media / "assets").mkdir(parents=True)
    (hand_media / "assets/0001_combo.jpg").write_bytes(b"hand")

    source_a = tmp_path / "source_a.parquet"
    write_table(
        source_a,
        [
            {
                **common,
                "match_candidate_id": "candidate-review",
                "overlay_path": "overlay.jpg",
                "match_profile": "full",
            }
        ],
    )
    source_b = tmp_path / "source_b.parquet"
    write_table(
        source_b,
        [
            {
                **common,
                "match_candidate_id": "candidate-review",
                "overlay_path": "other.jpg",
                "match_profile": "full",
            }
        ],
    )
    media_a = tmp_path / "media_a"
    media_b = tmp_path / "media_b"
    media_a.mkdir()
    media_b.mkdir()
    if not missing_media:
        (media_a / "overlay.jpg").write_bytes(b"a")
    (media_b / "other.jpg").write_bytes(b"b")
    projection_labels = tmp_path / "projection_labels.parquet"
    write_table(
        projection_labels,
        [
            {
                "candidate_id": "candidate-review",
                "label": "good",
                "notes": "projection also checked",
                "labeled_at": "2026-01-02T00:00:00Z",
            },
            {"candidate_id": "outside-corpus", "label": "bad_homography", "notes": ""},
        ],
    )

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "legacy-xfeat-near-miss-corpus/v1",
                "hand_rows_path": str(hand_rows),
                "hand_labels_path": str(hand_labels),
                "hand_media_root": str(hand_media),
                "normalized_boards_path": str(normalized),
                "catalog_roots": [
                    {
                        "logical_root_id": "legacy_hw",
                        "absolute_prefix": "/legacy/hw",
                        "records_path": str(hw_records),
                    }
                ],
                "candidate_sources": [
                    {
                        "name": "full",
                        "table_path": str(source_a),
                        "media_root": str(media_a),
                        "implementation": "legacy_xfeat_full",
                        "priority": 1,
                    },
                    {
                        "name": "duplicate_evidence",
                        "table_path": str(source_b),
                        "media_root": str(media_b),
                        "implementation": "legacy_xfeat_full",
                        "priority": 2,
                    },
                ],
                "observation_sources": [
                    {
                        "name": "projection_review",
                        "table_path": str(projection_labels),
                        "candidate_id_field": "candidate_id",
                        "task": "projection_overlay_quality",
                        "value_field": "label",
                        "note_field": "notes",
                        "labeled_at_field": "labeled_at",
                        "origin": "legacy_human",
                    }
                ],
                "output_root": str(tmp_path / "output"),
            }
        )
    )
    return config


def test_build_groups_pairs_but_preserves_attempt_labels_and_media(tmp_path: Path) -> None:
    config = fixture(tmp_path)
    result = build(config)
    assert result["summary"]["pair_count"] == 1
    assert result["summary"]["attempt_count"] == 2
    assert result["summary"]["attempts_with_legacy_hand_label"] == 1
    assert result["summary"]["unlabeled_attempt_count"] == 1
    assert result["summary"]["observation_count"] == 2
    assert result["summary"]["observation_source_stats"]["projection_review"] == {
        "input_rows": 2,
        "matched_observations": 1,
        "skipped_empty_value": 0,
    }

    output = tmp_path / "output"
    attempts = pq.read_table(output / "attempts.parquet").to_pylist()
    assert len(attempts) == 2
    review = next(row for row in attempts if row["legacy_match_candidate_id"] == "candidate-review")
    assert len(json.loads(review["media_paths_json"])) == 2
    assert json.loads(review["evidence_sources_json"]) == ["duplicate_evidence", "full"]

    manifest = json.loads((output / "manifest_unlabeled.json").read_text())
    assert len(manifest["items"]) == 1
    assert manifest["items"][0]["id"] == review["attempt_id"]
    assert len(manifest["items"][0]["media"]) == 2
    all_manifest = json.loads((output / "manifest_all.json").read_text())
    assert len(all_manifest["items"]) == 2


def test_identical_rerun_is_noop_and_row_order_is_deterministic(tmp_path: Path) -> None:
    config = fixture(tmp_path)
    first = build(config)
    attempts_before = (tmp_path / "output/attempts.parquet").read_bytes()
    second = build(config)
    assert first["input_fingerprint"] == second["input_fingerprint"]
    assert second["no_op"] is True
    assert (tmp_path / "output/attempts.parquet").read_bytes() == attempts_before


def test_missing_preserved_media_fails_without_partial_output(tmp_path: Path) -> None:
    config = fixture(tmp_path, missing_media=True)
    with pytest.raises(CorpusError, match="missing preserved review media"):
        build(config)
    output = tmp_path / "output"
    assert not output.exists()
    assert not list(tmp_path.glob(".output.staging-*"))


def test_changed_input_refuses_to_patch_completed_output(tmp_path: Path) -> None:
    config = fixture(tmp_path)
    build(config)
    label_path = tmp_path / "hand_labels.parquet"
    rows = pq.read_table(label_path).to_pylist()
    rows[0]["user_decision"] = "accept"
    write_table(label_path, rows)
    with pytest.raises(CorpusError, match="different completed corpus"):
        build(config)
