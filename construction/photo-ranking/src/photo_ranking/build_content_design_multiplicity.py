"""Build per-photo content design-multiplicity evidence for candidate ranking."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from photo_ranking.gemini_batch_smoke import sha256

VERSION = "ecad-photo-content-design-multiplicity/v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam", type=Path, required=True)
    parser.add_argument("--gemini", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    gemini = {
        row["file_location_id"]: row["request_media_sha256"]
        for row in pq.read_table(
            args.gemini, columns=["file_location_id", "request_media_sha256"]
        ).to_pylist()
    }
    sam = pq.read_table(
        args.sam, columns=["example_id", "file_location_id", "legacy_design_ids", "source_dataset"]
    ).to_pylist()
    designs_by_content: dict[str, set[str]] = defaultdict(set)
    for row in sam:
        designs_by_content[gemini[row["file_location_id"]]].update(row["legacy_design_ids"])
    rows = []
    for row in sorted(sam, key=lambda value: value["example_id"]):
        content = gemini[row["file_location_id"]]
        count = len(designs_by_content[content])
        rows.append(
            {
                "example_id": row["example_id"],
                "file_location_id": row["file_location_id"],
                "content_media_sha256_768": content,
                "content_design_count": count,
                "design_promiscuous_3plus": count >= 3,
            }
        )
    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    table_path = temporary / "content_design_multiplicity.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table_path, compression="zstd")
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_complete",
        "rows": len(rows),
        "unique_contents": len(designs_by_content),
        "contents_in_3plus_designs": sum(1 for value in designs_by_content.values() if len(value) >= 3),
        "locations_promiscuous_3plus": sum(row["design_promiscuous_3plus"] for row in rows),
        "design_count_distribution": dict(
            sorted(Counter(min(len(value), 21) for value in designs_by_content.values()).items())
        ),
        "note": "Content identity is the deterministic 768px request JPEG hash; demotion evidence only, never deletion.",
    }
    summary_path = temporary / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-content-design-multiplicity-artifacts/v1",
        "inputs": {"sam_sha256": sha256(args.sam), "gemini_sha256": sha256(args.gemini)},
        "outputs": {
            "content_design_multiplicity.parquet": {"sha256": sha256(table_path), "rows": len(rows)},
            "summary.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (temporary / "success.json").write_text(
        json.dumps(
            {"status": "experimental_complete", "artifact_manifest_sha256": sha256(artifact_path)},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
