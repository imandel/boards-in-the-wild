"""Command-line entry point for the immutable DNP component census."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .census import build_dnp_census


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ecad_corpus.dnp")
    parser.add_argument("--normalized-boards", required=True, type=Path)
    parser.add_argument("--allow-root", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args()
    result = build_dnp_census(
        normalized_boards=arguments.normalized_boards,
        allow_root=arguments.allow_root,
        output_directory=arguments.output_directory,
        workers=arguments.workers,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
