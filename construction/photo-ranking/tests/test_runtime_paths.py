from __future__ import annotations

import os
from pathlib import Path

import pytest

from photo_ranking.runtime_paths import (
    lexical_source_path,
    parse_root_bindings,
    split_registered_path,
    validate_catalog_source,
)


def test_parse_and_split_runtime_roots(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    nested = outer / "nested"
    roots = parse_root_bindings([f"outer={outer}", f"nested={nested}"])
    assert split_registered_path(nested / "board" / "photo.jpg", roots) == (
        "nested",
        "board/photo.jpg",
    )


def test_exact_catalog_preflight(tmp_path: Path) -> None:
    root = tmp_path / "source"
    source = root / "design" / "photo.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"photo")
    metadata = os.stat(source, follow_symlinks=False)
    row = {
        "logical_root_id": "legacy",
        "relative_path": "design/photo.jpg",
        "source_photo_path": str(source),
        "catalog_size_bytes": metadata.st_size,
        "catalog_mtime_ns": metadata.st_mtime_ns,
    }
    assert lexical_source_path(row, {"legacy": root}) == source
    assert validate_catalog_source(row, {"legacy": root}) == source


def test_runtime_roots_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "source"
    base = {
        "logical_root_id": "legacy",
        "relative_path": "design/photo.jpg",
        "source_photo_path": str(root / "other.jpg"),
    }
    with pytest.raises(RuntimeError, match="containment"):
        lexical_source_path(base, {"legacy": root})
    with pytest.raises(RuntimeError, match="unconfigured"):
        lexical_source_path({**base, "logical_root_id": "missing"}, {"legacy": root})
    with pytest.raises(ValueError, match="unsafe"):
        lexical_source_path(
            {**base, "relative_path": "../escape.jpg", "source_photo_path": ""},
            {"legacy": root},
        )
