"""Plan and execute a frozen native-Eagle rendering benchmark.

The CAD-declared native face is always canonical. Alternate native faces and
text-suppressed masks are source-only registration hypotheses; photographs are
used only after rendering for frozen-transform diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.eagle_text_semantics import (
    inspect_board_text,
    plan_native_face_variants,
)

PLAN_SCHEMA_VERSION = "eagle-native-benchmark-plan/v1"
DEFAULT_SAMPLE_SIZE = 150


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_key(seed: str, value: str) -> str:
    return hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()


def _parse_mapping(values: list[str], *, option: str) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        key, separator, raw_path = value.partition("=")
        if not separator or not key or not raw_path:
            raise ValueError(f"{option} expects LOGICAL_ID=PATH: {value!r}")
        if key in parsed:
            raise ValueError(f"duplicate {option} logical ID: {key}")
        parsed[key] = Path(raw_path)
    return parsed


def _validate_manifested_file(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    root = roots[row["source_logical_root_id"]]
    path = root / row["source_relative_path"]
    if os.path.commonpath((str(root), str(path))) != str(root):
        raise ValueError(f"source path escapes logical root: {path}")
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"manifested source is not a regular file: {path}")
    if info.st_size != row["source_size_bytes"]:
        raise ValueError(f"source size drift: {path}")
    if info.st_mtime_ns != row["source_mtime_ns"]:
        raise ValueError(f"source mtime drift: {path}")
    return path


def _choose_source_location(
    location_ids: list[str], catalog: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    candidates = [catalog[value] for value in location_ids if value in catalog]
    regular = [
        row
        for row in candidates
        if row["entry_type"] in {"file", "regular"} and row["stat_status"] == "ok"
    ]
    if not regular:
        return None

    def order(row: dict[str, Any]) -> tuple[int, str, str]:
        suffix = str(row["suffix"]).casefold()
        return (0 if suffix == ".brd" else 1, row["logical_root_id"], row["relative_path"])

    return min(regular, key=order)


def _face_bucket(eagle_version: str, keep_old: bool) -> str:
    parts = tuple(int(part) for part in eagle_version.split("."))
    if parts < (8, 3):
        return "pre_8_3_legacy"
    return "post_8_3_declared_legacy" if keep_old else "post_8_3_declared_modern"


def _semantic_summary(row: dict[str, Any], board_path: Path) -> dict[str, Any]:
    board, records = inspect_board_text(board_path)
    selected = [record for record in records if record["physical_side"] == row["side"]]
    plan = plan_native_face_variants(
        eagle_version=board["eagle_version"],
        keepoldvectorfont=board["keepoldvectorfont"],
    )
    rotations = Counter(record["rotation"] for record in selected)
    contexts = Counter(record["context"] for record in selected)
    fonts = Counter(record["source_font"] for record in selected)
    custom = sum(
        record["layer"].isdigit() and int(record["layer"]) >= 100
        for record in selected
    )
    stress_tags: list[str] = []
    if any(record["spin"] for record in selected):
        stress_tags.append("spin")
    if any(record["mirror"] for record in selected):
        stress_tags.append("mirror")
    if any(record["rotation_degrees"] % 180 for record in selected):
        stress_tags.append("quarter_turn")
    if any("\n" in record["literal"] for record in selected):
        stress_tags.append("multiline")
    if contexts.get("package_template", 0):
        stress_tags.append("package_template")
    if custom:
        stress_tags.append("custom_layer")
    if fonts.get("proportional", 0):
        stress_tags.append("source_proportional")
    if fonts.get("fixed", 0):
        stress_tags.append("source_fixed")
    if len(selected) >= 10:
        stress_tags.append("many_text_records")
    return {
        **row,
        "semantic_status": "parsed",
        "semantic_reason_code": "source_xml_parsed",
        "eagle_version": board["eagle_version"],
        "alwaysvectorfont": board["alwaysvectorfont"],
        "keepoldvectorfont": board["keepoldvectorfont"],
        "declared_face": plan["declared_face"],
        "alternate_face": plan["alternate_face"],
        "candidate_faces_json": json.dumps(plan["candidate_faces"], separators=(",", ":")),
        "face_bucket": _face_bucket(
            board["eagle_version"], board["keepoldvectorfont"]
        ),
        "selected_text_records": len(selected),
        "selected_plain_records": contexts.get("board_plain", 0),
        "selected_package_records": contexts.get("package_template", 0),
        "selected_custom_layer_records": custom,
        "selected_spin_records": sum(record["spin"] for record in selected),
        "selected_mirror_records": sum(record["mirror"] for record in selected),
        "selected_multiline_records": sum("\n" in record["literal"] for record in selected),
        "selected_rotations_json": json.dumps(dict(sorted(rotations.items())), separators=(",", ":")),
        "selected_source_fonts_json": json.dumps(dict(sorted(fonts.items())), separators=(",", ":")),
        "stress_tags": stress_tags,
        "stress_score": len(stress_tags),
        "source_content_sha256": _sha256(board_path),
    }


def _balanced_selection(
    rows: list[dict[str, Any]], *, count: int, seed: str
) -> list[dict[str, Any]]:
    eligible = [
        row
        for row in rows
        if row["semantic_status"] == "parsed" and row["selected_text_records"] > 0
    ]
    by_face: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_face[row["face_bucket"]].append(row)
    face_names = sorted(by_face)
    if not face_names:
        raise ValueError("no parsed text-bearing Eagle subjects")

    base, remainder = divmod(count, len(face_names))
    targets = {name: min(len(by_face[name]), base + (index < remainder)) for index, name in enumerate(face_names)}
    unassigned = count - sum(targets.values())
    while unassigned:
        progressed = False
        for name in face_names:
            if targets[name] < len(by_face[name]):
                targets[name] += 1
                unassigned -= 1
                progressed = True
                if not unassigned:
                    break
        if not progressed:
            break

    selected: list[dict[str, Any]] = []
    used_sources: set[str] = set()
    for face in face_names:
        cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in by_face[face]:
            cells[(row["side"], row["source_logical_root_id"])].append(row)
        queues: deque[deque[dict[str, Any]]] = deque()
        for key in sorted(cells):
            ordered = sorted(
                cells[key],
                key=lambda row: (
                    -row["stress_score"],
                    _stable_key(seed, row["normalized_subject_id"]),
                ),
            )
            queues.append(deque(ordered))
        face_selected = 0
        while queues and face_selected < targets[face]:
            queue = queues.popleft()
            chosen = None
            while queue:
                candidate = queue.popleft()
                if candidate["source_file_location_id"] not in used_sources:
                    chosen = candidate
                    break
            if chosen is not None:
                selected.append(chosen)
                used_sources.add(chosen["source_file_location_id"])
                face_selected += 1
            if queue:
                queues.append(queue)
        if face_selected < targets[face]:
            # Permit the opposite side of a previously selected board only when
            # unique source files cannot satisfy the requested face quota.
            remaining = sorted(
                by_face[face],
                key=lambda row: (
                    -row["stress_score"],
                    _stable_key(seed, row["normalized_subject_id"]),
                ),
            )
            selected_ids = {row["normalized_subject_id"] for row in selected}
            for candidate in remaining:
                if candidate["normalized_subject_id"] in selected_ids:
                    continue
                selected.append(candidate)
                selected_ids.add(candidate["normalized_subject_id"])
                face_selected += 1
                if face_selected == targets[face]:
                    break
    selected.sort(key=lambda row: row["normalized_subject_id"])
    return selected[:count]


def build_plan(
    *,
    stage7_path: Path,
    pairs_path: Path,
    catalogs: dict[str, Path],
    roots: dict[str, Path],
    output: Path,
    count: int = DEFAULT_SAMPLE_SIZE,
    seed: str = "eagle-native-benchmark-v1",
) -> dict[str, Any]:
    if set(catalogs) != set(roots):
        raise ValueError("catalog and root logical IDs differ")
    if output.exists():
        summary_path = output / "summary.json"
        success_path = output / "success.json"
        if summary_path.is_file() and success_path.is_file():
            summary = json.loads(summary_path.read_text())
            expected_inputs = {
                "stage7_path": str(stage7_path),
                "stage7_sha256": _sha256(stage7_path),
                "pairs_path": str(pairs_path),
                "pairs_sha256": _sha256(pairs_path),
                "catalog_sha256": {
                    logical_id: _sha256(path)
                    for logical_id, path in sorted(catalogs.items())
                },
            }
            if (
                summary.get("schema_version") == PLAN_SCHEMA_VERSION
                and summary.get("inputs") == expected_inputs
                and summary.get("selected_subjects") == count
                and summary.get("seed") == seed
            ):
                return {**summary, "no_op": True}
        raise FileExistsError(f"existing benchmark plan has a different fingerprint: {output}")
    stage = output.with_name(f"{output.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    try:
        stage7_rows = pq.read_table(stage7_path).to_pylist()
        pair_columns = [
            "pair_id",
            "source_format",
            "source_dataset",
            "design_id",
            "board_side_group_id",
            "normalized_board_path",
            "render_path",
            "render_meta_path",
        ]
        pair_index = {
            row["pair_id"]: row
            for row in pq.read_table(pairs_path, columns=pair_columns).to_pylist()
        }
        catalog_index: dict[str, dict[str, Any]] = {}
        for logical_id, path in catalogs.items():
            for row in pq.read_table(path).to_pylist():
                if row["logical_root_id"] != logical_id:
                    raise ValueError(f"catalog logical-root mismatch in {path}")
                catalog_index[row["file_location_id"]] = row

        universe: list[dict[str, Any]] = []
        unresolved_locations = 0
        for relation in stage7_rows:
            pair = pair_index.get(relation["pair_id"])
            if pair is None or pair["source_format"] != "eagle":
                continue
            source = _choose_source_location(
                relation["cad_file_location_ids"], catalog_index
            )
            if source is None:
                unresolved_locations += 1
                continue
            universe.append(
                {
                    "schema_version": PLAN_SCHEMA_VERSION,
                    "normalized_subject_id": relation["normalized_subject_id"],
                    "normalized_object_id": relation["normalized_object_id"],
                    "side": relation["side"],
                    "pair_id": relation["pair_id"],
                    "relation_id": relation["relation_id"],
                    "source_dataset": pair["source_dataset"],
                    "design_id": pair["design_id"],
                    "normalized_board_path": pair["normalized_board_path"],
                    "baseline_render_path": relation["render_path"],
                    "baseline_render_sha256": relation["render_sha256"],
                    "baseline_render_meta_path": relation["render_meta_path"],
                    "baseline_render_meta_sha256": relation["render_meta_sha256"],
                    "photo_file_location_id": relation["photo_file_location_id"],
                    "photo_path": relation["photo_path"],
                    "photo_logical_root_id": relation["logical_root_id"],
                    "photo_relative_path": relation["relative_path"],
                    "photo_size_bytes": relation["catalog_size_bytes"],
                    "photo_mtime_ns": relation["catalog_mtime_ns"],
                    "q75_homography_json": relation["q75_homography_json"],
                    "q75_inlier_count": relation["q75_inlier_count"],
                    "q75_projected_in_frame_fraction": relation["q75_projected_in_frame_fraction"],
                    "loma_roma_corner_delta": relation["loma_roma_corner_delta"],
                    "source_snapshot_id": source["snapshot_id"],
                    "source_file_location_id": source["file_location_id"],
                    "source_logical_root_id": source["logical_root_id"],
                    "source_relative_path": source["relative_path"],
                    "source_path_bytes_b64": source["path_bytes_b64"] or "",
                    "source_size_bytes": source["size_bytes"],
                    "source_mtime_ns": source["mtime_ns"],
                    "purpose": "native Eagle render strategy benchmark",
                    "output_namespace": str(output),
                }
            )
        universe.sort(key=lambda row: row["normalized_subject_id"])
        if len({row["normalized_subject_id"] for row in universe}) != len(universe):
            raise ValueError("candidate universe contains duplicate subjects")
        pq.write_table(pa.Table.from_pylist(universe), stage / "candidate_universe.parquet")

        semantics: list[dict[str, Any]] = []
        semantic_cache: dict[tuple[str, str], dict[str, Any]] = {}
        for row in universe:
            key = (row["source_file_location_id"], row["side"])
            cached = semantic_cache.get(key)
            if cached is not None:
                semantics.append({**row, **cached})
                continue
            try:
                source_path = _validate_manifested_file(row, roots)
                result = _semantic_summary(row, source_path)
                derived = {
                    key: value
                    for key, value in result.items()
                    if key not in row
                }
            except (OSError, ValueError, TypeError, ET.ParseError) as error:
                derived = {
                    "semantic_status": "failed",
                    "semantic_reason_code": f"{error.__class__.__name__}: {error}",
                    "eagle_version": "",
                    "alwaysvectorfont": False,
                    "keepoldvectorfont": False,
                    "declared_face": "",
                    "alternate_face": None,
                    "candidate_faces_json": "[]",
                    "face_bucket": "unparsed",
                    "selected_text_records": 0,
                    "selected_plain_records": 0,
                    "selected_package_records": 0,
                    "selected_custom_layer_records": 0,
                    "selected_spin_records": 0,
                    "selected_mirror_records": 0,
                    "selected_multiline_records": 0,
                    "selected_rotations_json": "{}",
                    "selected_source_fonts_json": "{}",
                    "stress_tags": [],
                    "stress_score": 0,
                    "source_content_sha256": "",
                }
            semantic_cache[key] = derived
            semantics.append({**row, **derived})
        semantics.sort(key=lambda row: row["normalized_subject_id"])
        pq.write_table(pa.Table.from_pylist(semantics), stage / "semantics.parquet")

        selected = _balanced_selection(semantics, count=count, seed=seed)
        for index, row in enumerate(selected):
            row["benchmark_index"] = index
            row["selection_seed"] = seed
        pq.write_table(pa.Table.from_pylist(selected), stage / "selected_subjects.parquet")

        summary = {
            "schema_version": PLAN_SCHEMA_VERSION,
            "candidate_subjects": len(universe),
            "unresolved_source_locations": unresolved_locations,
            "semantic_status": dict(sorted(Counter(row["semantic_status"] for row in semantics).items())),
            "parsed_face_buckets": dict(sorted(Counter(row["face_bucket"] for row in semantics if row["semantic_status"] == "parsed").items())),
            "text_bearing_subjects": sum(row["selected_text_records"] > 0 for row in semantics),
            "selected_subjects": len(selected),
            "selected_face_buckets": dict(sorted(Counter(row["face_bucket"] for row in selected).items())),
            "selected_sides": dict(sorted(Counter(row["side"] for row in selected).items())),
            "selected_source_roots": dict(sorted(Counter(row["source_logical_root_id"] for row in selected).items())),
            "selected_stress_tags": dict(sorted(Counter(tag for row in selected for tag in row["stress_tags"]).items())),
            "seed": seed,
            "inputs": {
                "stage7_path": str(stage7_path),
                "stage7_sha256": _sha256(stage7_path),
                "pairs_path": str(pairs_path),
                "pairs_sha256": _sha256(pairs_path),
                "catalog_sha256": {logical_id: _sha256(path) for logical_id, path in sorted(catalogs.items())},
            },
            "canonical_policy": "CAD-declared native face only; alternate faces are diagnostic registration hypotheses",
        }
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        (stage / "success.json").write_text(
            json.dumps(
                {
                    "schema_version": PLAN_SCHEMA_VERSION,
                    "status": "succeeded",
                    "summary_sha256": _sha256(stage / "summary.json"),
                    "candidate_universe_sha256": _sha256(stage / "candidate_universe.parquet"),
                    "semantics_sha256": _sha256(stage / "semantics.parquet"),
                    "selected_subjects_sha256": _sha256(stage / "selected_subjects.parquet"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        os.replace(stage, output)
        return summary
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan = subparsers.add_parser("plan")
    plan.add_argument("--stage7", type=Path, required=True)
    plan.add_argument("--pairs", type=Path, required=True)
    plan.add_argument("--catalog", action="append", default=[], required=True)
    plan.add_argument("--root", action="append", default=[], required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--count", type=int, default=DEFAULT_SAMPLE_SIZE)
    plan.add_argument("--seed", default="eagle-native-benchmark-v1")
    arguments = parser.parse_args()
    if arguments.command == "plan":
        summary = build_plan(
            stage7_path=arguments.stage7,
            pairs_path=arguments.pairs,
            catalogs=_parse_mapping(arguments.catalog, option="--catalog"),
            roots=_parse_mapping(arguments.root, option="--root"),
            output=arguments.output,
            count=arguments.count,
            seed=arguments.seed,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
