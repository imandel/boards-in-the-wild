"""CLI for immutable DNP review media."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .review_media import build_review_media


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ecad_corpus.dnp.review_media_cli")
    parser.add_argument("--projections", required=True, type=Path)
    parser.add_argument("--source-root", required=True, action="append", type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    args = parser.parse_args()
    result = build_review_media(
        projections_path=args.projections,
        source_roots=tuple(args.source_root),
        output_directory=args.output_directory,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
