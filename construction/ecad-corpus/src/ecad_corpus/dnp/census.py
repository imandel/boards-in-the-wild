"""Build an immutable, checksum-bound PCB DNP component census."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.storage.atomic import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .parser import DNPComponent, parse_eagle_dnp, parse_kicad_dnp

IMPLEMENTATION = "dnp-component-census/v1"


@dataclass(frozen=True, slots=True)
class InputRow:
    normalized_board_row_id: str
    normalized_board_id: str
    cad_asset_id: str
    design_id: str
    source_dataset: str
    source_format: str
    canonical_format: str
    normalized_board_path: str
    normalized_size_bytes: int
    normalized_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_id(prefix: str, *parts: str) -> str:
    payload = "\0".join((prefix, *parts)).encode()
    return f"{prefix}_{hashlib.sha256(payload).hexdigest()[:24]}"


def _lexically_contained(path: Path, allow_root: Path) -> bool:
    absolute = Path(os.path.abspath(path))
    root = Path(os.path.abspath(allow_root))
    try:
        absolute.relative_to(root)
    except ValueError:
        return False
    return True


def _load_inputs(table_path: Path) -> list[InputRow]:
    columns = [field.name for field in InputRow.__dataclass_fields__.values()]
    table = pq.read_table(table_path, columns=["success", *columns])
    result = []
    for row in table.to_pylist():
        if row.pop("success") is True:
            result.append(InputRow(**row))
    return sorted(result, key=lambda row: row.normalized_board_row_id)


def _parse_one(row: InputRow, allow_root: Path) -> tuple[list[DNPComponent], dict[str, object]]:
    path = Path(row.normalized_board_path)
    base = {
        "normalized_sha256": row.normalized_sha256,
        "normalized_board_path": str(path),
        "canonical_format": row.canonical_format,
    }
    try:
        if not _lexically_contained(path, allow_root):
            raise ValueError("path_outside_allow_root")
        info = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("not_regular_file")
        if info.st_size != row.normalized_size_bytes:
            raise ValueError("size_mismatch")
        data = path.read_bytes()
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != row.normalized_sha256:
            raise ValueError("sha256_mismatch")
        if row.canonical_format == "kicad_pcb":
            components = parse_kicad_dnp(data.decode("utf-8"))
        elif row.canonical_format == "eagle_brd":
            components = parse_eagle_dnp(data)
        else:
            raise ValueError("unsupported_canonical_format")
        return components, {
            **base,
            "status": "success",
            "reason_code": "parsed",
            "actual_sha256": actual_sha,
            "dnp_component_count": len(components),
            "error_type": None,
            "error_message": None,
        }
    except Exception as error:
        reason = str(error) if isinstance(error, ValueError) else "parse_error"
        return [], {
            **base,
            "status": "failure",
            "reason_code": reason,
            "actual_sha256": None,
            "dnp_component_count": 0,
            "error_type": type(error).__name__,
            "error_message": str(error)[:1000],
        }


def _write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, compression="zstd", use_dictionary=True, write_statistics=True)


def build_dnp_census(
    *,
    normalized_boards: Path,
    allow_root: Path,
    output_directory: Path,
    workers: int = 16,
) -> dict[str, object]:
    """Parse exact normalized files and atomically publish component-level DNP evidence."""

    if workers < 1 or workers > 128:
        raise ValueError("workers must be in [1, 128]")
    table_sha = _sha256(normalized_boards)
    config = {
        "implementation": IMPLEMENTATION,
        "normalized_boards_sha256": table_sha,
        "workers_noncanonical": workers,
    }
    identity_config = {key: value for key, value in config.items() if key != "workers_noncanonical"}
    fingerprint = hashlib.sha256(
        json.dumps(identity_config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    success_path = output_directory / "success.json"
    if success_path.is_file():
        prior = json.loads(success_path.read_text())
        if prior.get("config_fingerprint") == fingerprint:
            return prior
        raise FileExistsError(f"completed output has a different fingerprint: {output_directory}")
    if output_directory.exists():
        raise FileExistsError(f"refusing incomplete or foreign output: {output_directory}")

    inputs = _load_inputs(normalized_boards)
    representatives: dict[str, InputRow] = {}
    for row in inputs:
        representatives.setdefault(row.normalized_sha256, row)
    unique_rows = [representatives[key] for key in sorted(representatives)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parsed = list(pool.map(lambda row: _parse_one(row, allow_root), unique_rows))

    component_rows: list[dict[str, object]] = []
    component_ids_by_sha: dict[str, list[str]] = {}
    attempts: list[dict[str, object]] = []
    for source, (components, attempt) in zip(unique_rows, parsed, strict=True):
        attempts.append(attempt)
        ids = []
        seen_keys: Counter[str] = Counter()
        for component in components:
            seen_keys[component.source_component_key] += 1
            occurrence = seen_keys[component.source_component_key]
            component_id = _stable_id(
                "dnpcomp",
                source.normalized_sha256,
                component.source_component_key,
                str(occurrence),
            )
            ids.append(component_id)
            component_rows.append(
                {
                    "dnp_component_id": component_id,
                    "normalized_sha256": source.normalized_sha256,
                    **component.to_dict(),
                }
            )
        component_ids_by_sha[source.normalized_sha256] = ids

    link_rows = []
    manifest_rows = []
    for row in inputs:
        manifest_rows.append(row.__dict__ if hasattr(row, "__dict__") else {field: getattr(row, field) for field in InputRow.__dataclass_fields__})
        for component_id in component_ids_by_sha.get(row.normalized_sha256, []):
            link_rows.append(
                {
                    "normalized_board_row_id": row.normalized_board_row_id,
                    "normalized_board_id": row.normalized_board_id,
                    "cad_asset_id": row.cad_asset_id,
                    "design_id": row.design_id,
                    "source_dataset": row.source_dataset,
                    "source_format": row.source_format,
                    "canonical_format": row.canonical_format,
                    "dnp_component_id": component_id,
                }
            )

    staging = create_staging_directory(output_directory)
    try:
        _write_parquet(staging / "input_manifest.parquet", manifest_rows)
        _write_parquet(staging / "attempts.parquet", attempts)
        _write_parquet(staging / "dnp_components.parquet", component_rows)
        _write_parquet(staging / "board_component_links.parquet", link_rows)
        output_hashes = {
            path.name: _sha256(path)
            for path in sorted(staging.glob("*.parquet"), key=lambda value: value.name)
        }
        counts = Counter(attempt["status"] for attempt in attempts)
        summary = {
            "implementation": IMPLEMENTATION,
            "config_fingerprint": fingerprint,
            "normalized_boards_sha256": table_sha,
            "input_rows": len(inputs),
            "unique_normalized_contents": len(unique_rows),
            "parse_successes": counts["success"],
            "parse_failures": counts["failure"],
            "unique_dnp_components": len(component_rows),
            "board_component_links": len(link_rows),
            "unique_contents_with_dnp": len({row["normalized_sha256"] for row in component_rows}),
            "geometry_valid_components": sum(bool(row["geometry_valid"]) for row in component_rows),
            "evidence_types": dict(sorted(Counter(row["evidence_type"] for row in component_rows).items())),
            "output_sha256": output_hashes,
            "created_at": datetime.now(UTC).isoformat(),
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        (staging / "artifact_manifest.json").write_text(
            json.dumps({"config": config, **summary}, indent=2, sort_keys=True) + "\n"
        )
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_directory)
        return summary
    except BaseException:
        discard_staging_directory(staging)
        raise
