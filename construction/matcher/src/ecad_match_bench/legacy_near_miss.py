"""Reconstruct a reviewable legacy XFeat near-miss corpus.

The importer reads preserved Parquet review tables and generated review media. It does
not open source CAD or photo roots. Historical attempts and labels remain distinct:
labels attach to the exact legacy match candidate, while attempts sharing CAD content,
side, and canonical photo location receive one stable pair ID.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "legacy-xfeat-near-miss-corpus/v1"
IMPLEMENTATION_VERSION = "legacy-near-miss-builder/v2"
PAIR_ID_VERSION = "legacy-xfeat-pair/v1"
ATTEMPT_ID_VERSION = "legacy-xfeat-attempt/v1"


class CorpusError(ValueError):
    """Input evidence cannot satisfy the corpus contract."""


@dataclass(frozen=True)
class CatalogRoot:
    logical_root_id: str
    absolute_prefix: str
    records_path: Path


@dataclass(frozen=True)
class CandidateSource:
    name: str
    table_path: Path
    media_root: Path
    implementation: str
    priority: int


@dataclass(frozen=True)
class ObservationSource:
    name: str
    table_path: Path
    candidate_id_field: str
    task: str
    value_field: str
    note_field: str | None
    labeled_at_field: str | None
    origin: str


@dataclass(frozen=True)
class BuildConfig:
    hand_rows_path: Path
    hand_labels_path: Path
    hand_media_root: Path
    normalized_boards_path: Path
    catalog_roots: tuple[CatalogRoot, ...]
    candidate_sources: tuple[CandidateSource, ...]
    observation_sources: tuple[ObservationSource, ...]
    output_root: Path

    @classmethod
    def from_json(cls, path: Path) -> BuildConfig:
        raw = json.loads(path.read_text())
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise CorpusError(f"expected schema_version={SCHEMA_VERSION}")
        roots = tuple(
            CatalogRoot(
                logical_root_id=item["logical_root_id"],
                absolute_prefix=item["absolute_prefix"].rstrip("/") + "/",
                records_path=Path(item["records_path"]),
            )
            for item in raw["catalog_roots"]
        )
        sources = tuple(
            CandidateSource(
                name=item["name"],
                table_path=Path(item["table_path"]),
                media_root=Path(item["media_root"]),
                implementation=item["implementation"],
                priority=int(item["priority"]),
            )
            for item in raw["candidate_sources"]
        )
        observation_sources = tuple(
            ObservationSource(
                name=item["name"],
                table_path=Path(item["table_path"]),
                candidate_id_field=item["candidate_id_field"],
                task=item["task"],
                value_field=item["value_field"],
                note_field=item.get("note_field"),
                labeled_at_field=item.get("labeled_at_field"),
                origin=item.get("origin", "legacy_human"),
            )
            for item in raw.get("observation_sources", [])
        )
        return cls(
            hand_rows_path=Path(raw["hand_rows_path"]),
            hand_labels_path=Path(raw["hand_labels_path"]),
            hand_media_root=Path(raw["hand_media_root"]),
            normalized_boards_path=Path(raw["normalized_boards_path"]),
            catalog_roots=roots,
            candidate_sources=sources,
            observation_sources=observation_sources,
            output_root=Path(raw["output_root"]),
        )


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CorpusError(f"missing input table: {path}")
    return pq.read_table(path).to_pylist()


def _required(row: dict[str, Any], field: str, source: str) -> Any:
    value = row.get(field)
    if value is None or value == "":
        raise CorpusError(f"{source}: missing {field}")
    return value


def _catalog_index(roots: tuple[CatalogRoot, ...]) -> dict[tuple[str, str], str]:
    index: dict[tuple[str, str], str] = {}
    for root in roots:
        table = pq.read_table(
            root.records_path,
            columns=["relative_path", "file_location_id", "entry_type"],
        )
        for row in table.to_pylist():
            if row["entry_type"] == "file":
                index[(root.logical_root_id, row["relative_path"])] = row["file_location_id"]
    return index


def _location_id(
    absolute_path: str,
    roots: tuple[CatalogRoot, ...],
    index: dict[tuple[str, str], str],
) -> str:
    for root in roots:
        if absolute_path.startswith(root.absolute_prefix):
            relative = absolute_path[len(root.absolute_prefix) :]
            location_id = index.get((root.logical_root_id, relative))
            if location_id:
                return location_id
            raise CorpusError(f"catalog has no file row for {root.logical_root_id}:{relative}")
    raise CorpusError(f"path is outside configured catalog roots: {absolute_path}")


def _normalized_index(path: Path) -> dict[str, dict[str, Any]]:
    fields = [
        "normalized_board_id",
        "source_sha256",
        "source_cad_path",
        "cad_asset_id",
        "design_id",
        "source_format",
    ]
    rows = pq.read_table(path, columns=fields).to_pylist()
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        board_id = row["normalized_board_id"]
        prior = result.get(board_id)
        if prior is not None:
            if prior["source_sha256"] != row["source_sha256"]:
                raise CorpusError(f"conflicting normalized-board content: {board_id}")
            # Legacy aliases can share one normalized board/content ID. Choose a stable
            # source location for provenance; pair identity uses the shared content hash.
            candidates = [item for item in (prior, row) if item["source_cad_path"]]
            result[board_id] = min(candidates, key=lambda item: item["source_cad_path"])
        else:
            result[board_id] = row
    return result


def _media_path(row: dict[str, Any], source: CandidateSource) -> Path:
    raw = _required(row, "overlay_path", source.name)
    path = Path(raw)
    if path.is_absolute():
        return path
    # Legacy rows used either a path relative to the review directory or one beginning
    # at unified_corpus_v1. The configured root determines which convention applies.
    direct = source.media_root / path
    if direct.is_file():
        return direct
    return source.media_root / path.name


def _pair_id(cad_sha256: str, side: str, photo_location_id: str) -> str:
    return (
        "legacy_xfeat_pair_v1_"
        + _digest(
            {
                "version": PAIR_ID_VERSION,
                "cad_content_sha256": cad_sha256,
                "side": side,
                "photo_file_location_id": photo_location_id,
            }
        )[:32]
    )


def _attempt_id(match_candidate_id: str) -> str:
    return (
        "legacy_xfeat_attempt_v1_"
        + _digest({"version": ATTEMPT_ID_VERSION, "legacy_match_candidate_id": match_candidate_id})[
            :32
        ]
    )


def _normalize_attempt(
    row: dict[str, Any],
    *,
    source_name: str,
    implementation: str,
    media: Path,
    normalized: dict[str, dict[str, Any]],
    roots: tuple[CatalogRoot, ...],
    catalog: dict[tuple[str, str], str],
) -> dict[str, Any]:
    candidate_id = str(_required(row, "match_candidate_id", source_name))
    board_id = str(_required(row, "normalized_board_id", source_name))
    board = normalized.get(board_id)
    if board is None:
        raise CorpusError(f"{source_name}: unknown normalized_board_id={board_id}")
    cad_sha = str(_required(board, "source_sha256", source_name))
    side = str(_required(row, "side", source_name))
    if side not in {"F", "B"}:
        raise CorpusError(f"{source_name}: invalid side={side}")
    photo_path = str(_required(row, "source_photo_path", source_name))
    photo_location = _location_id(photo_path, roots, catalog)
    cad_location: str | None
    try:
        cad_location = _location_id(str(board["source_cad_path"]), roots, catalog)
    except CorpusError:
        cad_location = None
    if not media.is_file():
        raise CorpusError(f"{source_name}: missing preserved review media: {media}")
    score = float(_required(row, "score", source_name))
    if not 10.0 <= score < 25.0:
        raise CorpusError(f"{source_name}: score outside [10,25): {score}")
    pair_id = _pair_id(cad_sha, side, photo_location)
    return {
        "attempt_id": _attempt_id(candidate_id),
        "pair_id": pair_id,
        "legacy_match_candidate_id": candidate_id,
        "legacy_normalized_board_id": board_id,
        "cad_content_sha256": cad_sha,
        "cad_source_file_location_id": cad_location,
        "photo_file_location_id": photo_location,
        "side": side,
        "score": score,
        "inliers": int(row.get("inliers") or 0),
        "spread": float(row.get("spread") or 0.0),
        "render_variant": str(row.get("render_variant") or ""),
        "match_profile": str(row.get("match_profile") or implementation),
        "source_format": str(row.get("source_format") or board.get("source_format") or ""),
        "design_id": str(row.get("design_id") or board.get("design_id") or ""),
        "source_design": str(row.get("source_design") or ""),
        "h_raw_json": str(row.get("H_raw_json") or ""),
        "evidence_source": source_name,
        "implementation": implementation,
        "media_path": str(media),
    }


def _merge_attempts(attempt_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in attempt_rows:
        grouped[row["legacy_match_candidate_id"]].append(row)
    merged: list[dict[str, Any]] = []
    immutable = {
        "attempt_id",
        "pair_id",
        "legacy_match_candidate_id",
        "legacy_normalized_board_id",
        "cad_content_sha256",
        "photo_file_location_id",
        "side",
    }
    for candidate_id in sorted(grouped):
        rows = grouped[candidate_id]
        first = rows[0]
        for row in rows[1:]:
            for field in immutable:
                if row[field] != first[field]:
                    raise CorpusError(
                        f"candidate {candidate_id} conflicts on {field}: "
                        f"{first[field]!r} != {row[field]!r}"
                    )
        merged_row = dict(first)
        merged_row["evidence_sources_json"] = _canonical_json(
            sorted({row["evidence_source"] for row in rows})
        )
        merged_row["media_paths_json"] = _canonical_json(
            sorted({row["media_path"] for row in rows})
        )
        merged.append(merged_row)
    return merged


def _hand_attempts_and_observations(
    config: BuildConfig,
    *,
    normalized: dict[str, dict[str, Any]],
    catalog: dict[tuple[str, str], str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = _read_rows(config.hand_rows_path)
    labels = {row["match_candidate_id"]: row for row in _read_rows(config.hand_labels_path)}
    attempts: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    for row in rows:
        index = int(_required(row, "label_index", "hand_labels_10_25"))
        media = config.hand_media_root / "assets" / f"{index:04d}_combo.jpg"
        attempt = _normalize_attempt(
            row,
            source_name="hand_labels_10_25",
            implementation="legacy_xfeat_full_multimode",
            media=media,
            normalized=normalized,
            roots=config.catalog_roots,
            catalog=catalog,
        )
        attempts.append(attempt)
        label = labels.get(attempt["legacy_match_candidate_id"])
        if label is None:
            raise CorpusError(f"missing hand label for {attempt['legacy_match_candidate_id']}")
        observations.append(
            {
                "observation_id": "legacy_xfeat_observation_v1_"
                + _digest(
                    {
                        "source": "hand_labels_10_25",
                        "candidate": attempt["legacy_match_candidate_id"],
                        "label_index": label["label_index"],
                    }
                )[:32],
                "attempt_id": attempt["attempt_id"],
                "pair_id": attempt["pair_id"],
                "task": "cad_photo_match_quality",
                "value": str(_required(label, "user_decision", "hand_labels_10_25")),
                "note": str(label.get("user_note") or ""),
                "labeled_at": str(label.get("labeled_at") or ""),
                "origin": "legacy_human",
                "source": "hand_labels_10_25",
            }
        )
    if set(labels) != {row["legacy_match_candidate_id"] for row in attempts}:
        raise CorpusError("hand-label table contains candidate IDs absent from hand rows")
    return attempts, observations


def _candidate_attempts(
    config: BuildConfig,
    *,
    normalized: dict[str, dict[str, Any]],
    catalog: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    for source in sorted(config.candidate_sources, key=lambda item: item.priority):
        for row in _read_rows(source.table_path):
            attempts.append(
                _normalize_attempt(
                    row,
                    source_name=source.name,
                    implementation=source.implementation,
                    media=_media_path(row, source),
                    normalized=normalized,
                    roots=config.catalog_roots,
                    catalog=catalog,
                )
            )
    return attempts


def _external_observations(
    config: BuildConfig, attempts: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    by_candidate = {row["legacy_match_candidate_id"]: row for row in attempts}
    observations: list[dict[str, Any]] = []
    stats: dict[str, dict[str, int]] = {}
    for source in config.observation_sources:
        matched = 0
        skipped_empty = 0
        rows = _read_rows(source.table_path)
        for row_number, row in enumerate(rows, 1):
            candidate_id = str(row.get(source.candidate_id_field) or "")
            value = str(row.get(source.value_field) or "")
            attempt = by_candidate.get(candidate_id)
            if attempt is None:
                continue
            if not value:
                skipped_empty += 1
                continue
            matched += 1
            note = str(row.get(source.note_field) or "") if source.note_field else ""
            labeled_at = (
                str(row.get(source.labeled_at_field) or "") if source.labeled_at_field else ""
            )
            observations.append(
                {
                    "observation_id": "legacy_xfeat_observation_v1_"
                    + _digest(
                        {
                            "source": source.name,
                            "row_number": row_number,
                            "candidate": candidate_id,
                            "task": source.task,
                            "value": value,
                        }
                    )[:32],
                    "attempt_id": attempt["attempt_id"],
                    "pair_id": attempt["pair_id"],
                    "task": source.task,
                    "value": value,
                    "note": note,
                    "labeled_at": labeled_at,
                    "origin": source.origin,
                    "source": source.name,
                }
            )
        stats[source.name] = {
            "input_rows": len(rows),
            "matched_observations": matched,
            "skipped_empty_value": skipped_empty,
        }
    return observations, stats


def _pairs(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in attempts:
        grouped[row["pair_id"]].append(row)
    output = []
    for pair_id in sorted(grouped):
        rows = grouped[pair_id]
        first = rows[0]
        output.append(
            {
                "pair_id": pair_id,
                "cad_content_sha256": first["cad_content_sha256"],
                "cad_source_file_location_id": first["cad_source_file_location_id"],
                "photo_file_location_id": first["photo_file_location_id"],
                "side": first["side"],
                "design_id": next((r["design_id"] for r in rows if r["design_id"]), ""),
                "source_format": next((r["source_format"] for r in rows if r["source_format"]), ""),
                "attempt_count": len(rows),
                "attempt_ids_json": _canonical_json(sorted(r["attempt_id"] for r in rows)),
                "score_min": min(r["score"] for r in rows),
                "score_max": max(r["score"] for r in rows),
            }
        )
    return output


def _manifest(
    attempts: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    *,
    include_labeled: bool,
    title: str,
    task_suffix: str,
    selected_attempt_ids: set[str] | None = None,
) -> dict[str, Any]:
    observation_by_attempt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in observations:
        observation_by_attempt[row["attempt_id"]].append(row)
    pair_counts = Counter(row["pair_id"] for row in attempts)
    items = []
    for row in sorted(
        attempts,
        key=lambda r: (
            -r["score"],
            r["source_format"],
            r["pair_id"],
            r["attempt_id"],
        ),
    ):
        if selected_attempt_ids is not None and row["attempt_id"] not in selected_attempt_ids:
            continue
        existing = observation_by_attempt.get(row["attempt_id"], [])
        has_match_quality = any(o["task"] == "cad_photo_match_quality" for o in existing)
        if has_match_quality and not include_labeled:
            continue
        media_paths = json.loads(row["media_paths_json"])
        media = {f"attempt_{index + 1}": path for index, path in enumerate(media_paths)}
        items.append(
            {
                "id": row["attempt_id"],
                "media": media,
                "metadata": {
                    "QUESTION": (
                        "Is this the correct CAD side/version and how good is the board-plane "
                        "registration?"
                    ),
                    "pair_id": row["pair_id"],
                    "same_pair_attempts": pair_counts[row["pair_id"]],
                    "score": round(row["score"], 4),
                    "inliers": row["inliers"],
                    "spread": round(row["spread"], 4),
                    "side": row["side"],
                    "source_format": row["source_format"],
                    "design_id": row["design_id"],
                    "render_variant": row["render_variant"],
                    "implementation": row["implementation"],
                    "legacy_match_candidate_id": row["legacy_match_candidate_id"],
                    "existing_labels": "; ".join(
                        f"{o['task']}:{o['source']}={o['value']}" for o in existing
                    ),
                },
            }
        )
    return {
        "schema_version": "review-quick/v1",
        "task_id": f"legacy_xfeat_near_miss_v1_{task_suffix}",
        "title": title,
        "layout_mode": "single_image",
        "labels": [
            {"value": "good", "title": "Correct pair and good registration", "hotkey": "g"},
            {
                "value": "correct_needs_refinement",
                "title": "Correct pair; registration needs refinement",
                "hotkey": "f",
            },
            {"value": "wrong_homography", "title": "Wrong registration", "hotkey": "h"},
            {"value": "wrong_side", "title": "Correct board, wrong side", "hotkey": "s"},
            {
                "value": "wrong_board_or_version",
                "title": "Wrong board or revision",
                "hotkey": "v",
            },
            {
                "value": "bare_or_unpopulated",
                "title": "Bare/unpopulated board",
                "hotkey": "b",
            },
            {"value": "not_board_photo", "title": "Not a usable board photo", "hotkey": "n"},
            {"value": "unclear", "title": "Unclear", "hotkey": "x"},
        ],
        "items": items,
    }


def _review_subsets(
    attempts: list[dict[str, Any]], observations: list[dict[str, Any]]
) -> tuple[set[str], set[str]]:
    quality_by_attempt: dict[str, list[str]] = defaultdict(list)
    for row in observations:
        if row["task"] == "cad_photo_match_quality":
            quality_by_attempt[row["attempt_id"]].append(row["value"])
    attempts_by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in attempts:
        attempts_by_pair[row["pair_id"]].append(row)

    unlabeled_pair_best: set[str] = set()
    for rows in attempts_by_pair.values():
        if any(row["attempt_id"] in quality_by_attempt for row in rows):
            continue
        best = min(
            rows,
            key=lambda row: (
                0 if row["implementation"] == "legacy_xfeat_full_multimode" else 1,
                -row["score"],
                row["attempt_id"],
            ),
        )
        unlabeled_pair_best.add(best["attempt_id"])

    recheck_fixable = {
        attempt_id
        for attempt_id, values in quality_by_attempt.items()
        if any(value in {"fixable", "uncertain"} for value in values)
    }
    return unlabeled_pair_best, recheck_fixable


def _table(rows: list[dict[str, Any]]) -> pa.Table:
    if not rows:
        raise CorpusError("cannot write an empty canonical table")
    columns = sorted(rows[0])
    normalized = [{column: row.get(column) for column in columns} for row in rows]
    return pa.Table.from_pylist(normalized)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _input_manifest(config_path: Path, config: BuildConfig) -> dict[str, Any]:
    paths = [
        config_path,
        config.hand_rows_path,
        config.hand_labels_path,
        config.normalized_boards_path,
        *(root.records_path for root in config.catalog_roots),
        *(source.table_path for source in config.candidate_sources),
        *(source.table_path for source in config.observation_sources),
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "implementation_version": IMPLEMENTATION_VERSION,
        "inputs": [
            {"path": str(path), "sha256": _file_sha256(path), "size_bytes": path.stat().st_size}
            for path in paths
        ],
    }


def build(config_path: Path) -> dict[str, Any]:
    config = BuildConfig.from_json(config_path)
    input_manifest = _input_manifest(config_path, config)
    fingerprint = _digest(input_manifest)
    success_path = config.output_root / "success.json"
    if success_path.is_file():
        success = json.loads(success_path.read_text())
        if success.get("input_fingerprint") == fingerprint:
            return {**success, "no_op": True}
        raise CorpusError("output root already contains a different completed corpus")
    if config.output_root.exists() and any(config.output_root.iterdir()):
        raise CorpusError("output root exists without a compatible success record")

    normalized = _normalized_index(config.normalized_boards_path)
    catalog = _catalog_index(config.catalog_roots)
    hand_attempts, observations = _hand_attempts_and_observations(
        config, normalized=normalized, catalog=catalog
    )
    candidate_attempts = _candidate_attempts(config, normalized=normalized, catalog=catalog)
    attempts = _merge_attempts(hand_attempts + candidate_attempts)
    external_observations, observation_source_stats = _external_observations(config, attempts)
    observations.extend(external_observations)
    observations.sort(key=lambda row: row["observation_id"])
    pairs = _pairs(attempts)
    unlabeled_pair_best, recheck_fixable = _review_subsets(attempts, observations)

    stage = config.output_root.parent / f".{config.output_root.name}.staging-{uuid.uuid4().hex}"
    stage.mkdir(parents=True)
    try:
        pq.write_table(_table(pairs), stage / "pairs.parquet", compression="zstd")
        pq.write_table(_table(attempts), stage / "attempts.parquet", compression="zstd")
        pq.write_table(_table(observations), stage / "observations.parquet", compression="zstd")
        _write_json(
            stage / "manifest_unlabeled.json",
            _manifest(
                attempts,
                observations,
                include_labeled=False,
                title="Legacy XFeat 10–25 near misses — unlabeled attempts",
                task_suffix="unlabeled_attempts",
            ),
        )
        _write_json(
            stage / "manifest_unlabeled_pairs.json",
            _manifest(
                attempts,
                observations,
                include_labeled=True,
                title="Legacy XFeat 10–25 near misses — one best attempt per unlabeled pair",
                task_suffix="unlabeled_pairs",
                selected_attempt_ids=unlabeled_pair_best,
            ),
        )
        _write_json(
            stage / "manifest_recheck_fixable.json",
            _manifest(
                attempts,
                observations,
                include_labeled=True,
                title="Legacy XFeat 10–25 near misses — historical fixable/uncertain recheck",
                task_suffix="recheck_fixable",
                selected_attempt_ids=recheck_fixable,
            ),
        )
        _write_json(
            stage / "manifest_all.json",
            _manifest(
                attempts,
                observations,
                include_labeled=True,
                title="Legacy XFeat 10–25 near misses — all attempts",
                task_suffix="all",
            ),
        )
        _write_json(stage / "input_manifest.json", input_manifest)
        hand_labeled_attempts = {
            row["attempt_id"] for row in observations if row["source"] == "hand_labels_10_25"
        }
        quality_labeled_attempts = {
            row["attempt_id"] for row in observations if row["task"] == "cad_photo_match_quality"
        }
        summary = {
            "schema_version": SCHEMA_VERSION,
            "pair_count": len(pairs),
            "attempt_count": len(attempts),
            "observation_count": len(observations),
            "attempts_with_legacy_hand_label": len(hand_labeled_attempts),
            "attempts_with_any_match_quality_observation": len(quality_labeled_attempts),
            "unlabeled_attempt_count": len(attempts) - len(quality_labeled_attempts),
            "unlabeled_pair_review_count": len(unlabeled_pair_best),
            "recheck_fixable_review_count": len(recheck_fixable),
            "observation_source_stats": observation_source_stats,
            "multiple_attempt_pair_count": sum(row["attempt_count"] > 1 for row in pairs),
            "score_bands": dict(
                sorted(
                    Counter("10_15" if row["score"] < 15 else "15_25" for row in attempts).items()
                )
            ),
            "labels": dict(sorted(Counter(row["value"] for row in observations).items())),
            "source_formats": dict(
                sorted(Counter(row["source_format"] for row in attempts).items())
            ),
            "input_fingerprint": fingerprint,
        }
        _write_json(stage / "summary.json", summary)
        output_checksums = {
            path.name: _file_sha256(path) for path in sorted(stage.iterdir()) if path.is_file()
        }
        success = {
            "schema_version": SCHEMA_VERSION,
            "status": "success",
            "input_fingerprint": fingerprint,
            "output_checksums": output_checksums,
            "summary": summary,
            "no_op": False,
        }
        _write_json(stage / "success.json", success)
        config.output_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, config.output_root)
        return success
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build(args.config)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
