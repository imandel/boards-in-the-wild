"""CLI for the immutable weak-legacy DNP projection plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .projection import build_legacy_projection_plan


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ecad_corpus.dnp.legacy_projection_cli")
    parser.add_argument("--components", required=True, type=Path)
    parser.add_argument("--links", required=True, type=Path)
    parser.add_argument("--legacy-candidates", required=True, type=Path)
    parser.add_argument("--metadata-allow-root", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            build_legacy_projection_plan(
                components_path=args.components,
                links_path=args.links,
                legacy_candidates_path=args.legacy_candidates,
                metadata_allow_root=args.metadata_allow_root,
                output_directory=args.output_directory,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
