from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecad_match_bench.photo_plan_pairs import (
    TranslationBlockedError,
    plan_pair_id,
    readiness,
)
from ecad_match_bench.photo_plan_pairs import (
    build as build_pairs,
)
from ecad_match_bench.photo_plan_preflight import build as build_preflight


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_parquet(path: Path, rows: list[dict], schema: pa.Schema | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _fixture(tmp_path: Path, *, canonical_format: str) -> dict[str, Path | dict[str, Path]]:
    root = tmp_path / "legacy"
    photo = root / "design" / "photo.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"exact manifested photo bytes")
    observed = photo.stat()

    render_root = tmp_path / "renders"
    render_root.mkdir()
    base_render = render_root / "base.png"
    v3_render = render_root / "v3_base.png"
    winner_render = render_root / "winner.png"
    base_render.write_bytes(b"base-render")
    v3_render.write_bytes(b"eagle-v3-render")
    winner_render.write_bytes(b"kicad-winner-render")
    board = tmp_path / "normalized.kicad_pcb"
    board.write_text("(kicad_pcb)", encoding="utf-8")
    meta = tmp_path / "render_meta.json"
    meta.write_text("{}", encoding="utf-8")

    plan_path = tmp_path / "photo_candidate_plan.parquet"
    subjects_path = tmp_path / "candidate_plan_subjects.parquet"
    plan_row = {
        "normalized_board_id": "nboard_fixture",
        "side": "F",
        "design_id": "design_fixture",
        "candidate_rank": 1,
        "matcher_batch_index": 1,
        "example_id": "photo_assessment_fixture",
        "file_location_id": "location_fixture",
        "predicted_route": "PRIMARY",
        "predicted_label": "populated_matchable",
        "sam_max_score": 0.8,
        "sam_instance_count": 1,
        "top_boxes_xyxy_normalized": [[0.1, 0.2, 0.8, 0.9]],
        "top_box_scores": [0.8],
        "content_media_sha256_768": "8" * 64,
        "content_design_count": 1,
        "design_promiscuous_3plus": False,
        "source_dataset": "fixture",
        "source_format": "eagle" if canonical_format == "eagle_brd" else "kicad",
        "snapshot_id": "fixture_snapshot",
        "logical_root_id": "legacy",
        "relative_path": "design/photo.jpg",
        "source_photo_path": str(photo),
        "catalog_size_bytes": observed.st_size,
        "catalog_mtime_ns": observed.st_mtime_ns,
        "legacy_file_id": "legacy_photo_fixture",
    }
    subject_row = {
        "normalized_board_id": "nboard_fixture",
        "side": "F",
        "design_id": "design_fixture",
        "candidate_count": 1,
        "batch_count": 1,
        "status": "has_candidates",
        "route_primary": 1,
        "route_fallback": 0,
        "route_deferred": 0,
        "has_primary_candidate": True,
        "render_path": str(base_render),
        "render_size_bytes": base_render.stat().st_size,
        "render_sha256": _sha(base_render),
    }
    _write_parquet(plan_path, [plan_row])
    _write_parquet(subjects_path, [subject_row])
    artifact_manifest = tmp_path / "artifact_manifest.json"
    artifact_manifest.write_text(
        json.dumps(
            {
                "config_fingerprint": "fixture-config",
                "outputs": {
                    plan_path.name: {"rows": 1, "sha256": _sha(plan_path)},
                    subjects_path.name: {"rows": 1, "sha256": _sha(subjects_path)},
                },
            }
        ),
        encoding="utf-8",
    )

    common_render = {
        "normalized_board_id": "nboard_fixture",
        "normalized_board_row_id": "normalized_row_fixture",
        "cad_asset_id": "cad_fixture",
        "file_id": "cad_file_fixture",
        "design_id": "design_fixture",
        "source_dataset": "fixture",
        "source_format": "eagle" if canonical_format == "eagle_brd" else "kicad",
        "canonical_format": canonical_format,
        "side": "F",
        "normalized_board_path": str(board),
        "success": True,
        "render_meta_path": str(meta),
        "render_hash_status": "ok",
    }
    render_rows = [
        {
            **common_render,
            "render_variant": "base",
            "render_path": str(base_render),
            "render_size_bytes": base_render.stat().st_size,
            "render_sha256": _sha(base_render),
        },
        {
            **common_render,
            "render_variant": "v3_base",
            "render_path": str(v3_render),
            "render_size_bytes": v3_render.stat().st_size,
            "render_sha256": _sha(v3_render),
        },
    ]
    renders_path = tmp_path / "renders.parquet"
    _write_parquet(renders_path, render_rows)

    winner_schema = pa.schema(
        [
            ("normalized_board_id", pa.string()),
            ("side", pa.string()),
            ("canonical_format", pa.string()),
            ("normalized_board_path", pa.string()),
            ("cad_asset_id", pa.string()),
            ("render_variant", pa.string()),
            ("render_path", pa.string()),
            ("render_sha256", pa.string()),
            ("render_origin", pa.string()),
        ]
    )
    winner_rows = []
    if canonical_format == "kicad_pcb_with_winner":
        raise AssertionError("use kicad_pcb and modify fixture when a winner is needed")
    winners_path = tmp_path / "winning_pairs.parquet"
    _write_parquet(winners_path, winner_rows, schema=winner_schema)

    catalog_path = tmp_path / "catalog.parquet"
    _write_parquet(
        catalog_path,
        [
            {
                "file_location_id": "location_fixture",
                "snapshot_id": "fixture_snapshot",
                "logical_root_id": "legacy",
                "relative_path": "design/photo.jpg",
                "path_bytes_b64": None,
                "entry_type": "file",
                "size_bytes": observed.st_size,
                "mtime_ns": observed.st_mtime_ns,
                "mode": observed.st_mode,
                "stat_status": "ok",
                "content_sha256": None,
            }
        ],
    )

    evaluation_rows = tmp_path / "evaluation_rows.parquet"
    _write_parquet(
        evaluation_rows,
        [
            {
                "subject_id": "evaluation_fixture",
                "group_id": "group_fixture",
                "normalized_board_id": "nboard_fixture",
                "side": "F",
                "design_ids": ["design_fixture"],
                "provider": "fixture",
                "first_legacy_accepted_rank": 1,
                "selection_bucket": "batch1",
                "candidate_count": 1,
                "batch1_media_path": "",
                "later_media_path": "",
            }
        ],
    )
    evaluation_decisions = tmp_path / "evaluation_decisions.parquet"
    _write_parquet(
        evaluation_decisions,
        [
            {
                "decision_id": "decision_fixture",
                "subject_id": "evaluation_fixture",
                "revision": 1,
                "created_at": "2026-07-14T00:00:00+00:00",
                "label": "batch1_valid",
                "comment": "",
            }
        ],
    )

    accepted_path = tmp_path / "accepted.parquet"
    _write_parquet(
        accepted_path,
        [
            {
                "match_candidate_id": "legacy_match_fixture",
                "photo_file_id": "legacy_photo_fixture",
                "normalized_board_id": "nboard_fixture",
                "side": "F",
                "design_id": "design_fixture",
                "score": 151.0,
            }
        ],
    )
    return {
        "root": root,
        "plan": plan_path,
        "subjects": subjects_path,
        "artifact_manifest": artifact_manifest,
        "renders": renders_path,
        "winners": winners_path,
        "catalogs": {"legacy": catalog_path},
        "roots": {"legacy": root},
        "evaluation_rows": evaluation_rows,
        "evaluation_decisions": evaluation_decisions,
        "accepted": accepted_path,
        "winner_render": winner_render,
    }


def _run_preflight(paths: dict, output: Path) -> dict:
    return build_preflight(
        plan_path=paths["plan"],
        subjects_path=paths["subjects"],
        artifact_manifest_path=paths["artifact_manifest"],
        renders_path=paths["renders"],
        existing_winning_pairs_path=paths["winners"],
        catalog_paths=paths["catalogs"],
        roots=paths["roots"],
        evaluation_rows_path=paths["evaluation_rows"],
        evaluation_decisions_path=paths["evaluation_decisions"],
        output_dir=output,
        workers=1,
    )


def test_eagle_preflight_and_pair_translation_are_complete_and_idempotent(tmp_path: Path):
    paths = _fixture(tmp_path, canonical_format="eagle_brd")
    preflight = tmp_path / "preflight"
    first = _run_preflight(paths, preflight)
    assert first["ready_for_translation"] is True
    assert _run_preflight(paths, preflight) == first
    changed_decisions = tmp_path / "changed_decisions.parquet"
    changed_row = pq.read_table(paths["evaluation_decisions"]).to_pylist()[0]
    changed_row["label"] = "different_label"
    _write_parquet(changed_decisions, [changed_row])
    changed_paths = {**paths, "evaluation_decisions": changed_decisions}
    with pytest.raises(FileExistsError, match="different inputs"):
        _run_preflight(changed_paths, preflight)
    summary = json.loads((preflight / "summary.json").read_text())
    assert summary["photos"]["reason_counts"] == {"catalog_stat_match": 1}
    assert summary["subjects"]["registration_status_with_candidates"] == {
        "ready_eagle_v3_base": 1
    }
    assert readiness(preflight)["ready"] is True

    output = tmp_path / "pairs"
    result = build_pairs(
        plan_path=paths["plan"],
        artifact_manifest_path=paths["artifact_manifest"],
        preflight_dir=preflight,
        legacy_accepted_path=paths["accepted"],
        output_dir=output,
    )
    assert build_pairs(
        plan_path=paths["plan"],
        artifact_manifest_path=paths["artifact_manifest"],
        preflight_dir=preflight,
        legacy_accepted_path=paths["accepted"],
        output_dir=output,
    ) == result
    row = pq.read_table(output / "pairs.parquet").to_pylist()[0]
    assert row["legacy_accepted_target"] is True
    assert row["legacy_score_tier"] == "accepted_150_plus"
    assert row["render_variant"] == "v3_base"
    assert row["candidate_rank"] == 1
    assert row["matcher_batch_index"] == 1
    assert row["media_quality_score_v2"] > row["media_quality_score_v1"]
    assert row["pair_id"] == plan_pair_id(
        normalized_board_id="nboard_fixture",
        side="F",
        render_variant="v3_base",
        registration_render_sha256=row["render_sha256"],
        photo_file_location_id="location_fixture",
    )
    changed_accepted = tmp_path / "changed_accepted.parquet"
    changed_legacy_row = pq.read_table(paths["accepted"]).to_pylist()[0]
    changed_legacy_row["score"] = 10.0
    _write_parquet(changed_accepted, [changed_legacy_row])
    with pytest.raises(FileExistsError, match="different inputs"):
        build_pairs(
            plan_path=paths["plan"],
            artifact_manifest_path=paths["artifact_manifest"],
            preflight_dir=preflight,
            legacy_accepted_path=changed_accepted,
            output_dir=output,
        )


def test_translation_refuses_partial_kicad_render_coverage(tmp_path: Path):
    paths = _fixture(tmp_path, canonical_format="kicad_pcb")
    preflight = tmp_path / "preflight"
    result = _run_preflight(paths, preflight)
    assert result["ready_for_translation"] is False
    state = readiness(preflight)
    assert state["blocked_subject_reason_counts"] == {
        "derivation_required_kicad_winner": 1
    }
    output = tmp_path / "pairs"
    with pytest.raises(TranslationBlockedError, match="complete preflight/render coverage"):
        build_pairs(
            plan_path=paths["plan"],
            artifact_manifest_path=paths["artifact_manifest"],
            preflight_dir=preflight,
            legacy_accepted_path=paths["accepted"],
            output_dir=output,
        )
    assert not output.exists()
