"""Generate a self-contained Marimo inspection notebook for a validated release plan."""

from __future__ import annotations

import json
from pathlib import Path

from ecad_corpus.storage import atomic_write_bytes

from .validation import validate_release_plan

NOTEBOOK_VERSION = "ecad-corpus.release-marimo-notebook/v1"


def generate_release_marimo_notebook(*, plan_root: Path, output: Path) -> Path:
    """Write a deterministic notebook; it reads only release-plan artifacts when run."""

    validate_release_plan(plan_root)
    summary = json.loads((plan_root / "success.json").read_text())
    embedded = {
        "notebook_version": NOTEBOOK_VERSION,
        "release_id": summary["release_id"],
        "plan_fingerprint": summary["plan_fingerprint"],
        "plan_root": str(plan_root),
        "artifact_checksums": summary["artifact_checksums"],
    }
    payload = f'''# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.14", "pyarrow>=25,<26"]
# ///
"""Generated release-plan notebook; source plan fingerprint: {summary["plan_fingerprint"]}."""

import marimo

__generated_with = "ecad-corpus.release-marimo-notebook/v1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import pyarrow.parquet as pq

    binding = {json.dumps(embedded, sort_keys=True, indent=4)}
    plan_root = Path(binding["plan_root"])
    summary = json.loads((plan_root / "success.json").read_text())
    assert summary["plan_fingerprint"] == binding["plan_fingerprint"], "plan fingerprint changed"
    for name, expected in binding["artifact_checksums"].items():
        import hashlib
        digest = hashlib.sha256((plan_root / name).read_bytes()).hexdigest()
        assert digest == expected, f"checksum mismatch: {{name}}"
    return binding, mo, plan_root, pq, summary


@app.cell
def _(binding, mo, summary):
    mo.md(
        f"""
# Release dry run: `{{binding['release_id']}}`

**Plan fingerprint:** `{{binding['plan_fingerprint']}}`

| metric | value |
|---|---:|
| board candidates | {{summary['board_candidates']:,}} |
| effective materializations | {{summary['effective_materializations']:,}} |
| raw ECAD assets | {{summary['raw_assets']:,}} |
| known content-addressed objects | {{summary['known_objects']:,}} |
| known object bytes | {{summary['known_bytes']:,}} |
| unresolved raw hashes | {{summary['unresolved_raw_hashes']:,}} |
| materialization ready | {{summary.get('materialization_ready', False)}} |
| publication ready | {{summary['publish_ready']}} |
"""
    )
    return


@app.cell
def _(mo, summary):
    mo.md("## Publication state")
    mo.ui.table(
        [
            {{"blocker": value}}
            for value in summary["publish_blockers"]
        ],
        selection=None,
    )
    return


@app.cell
def _(mo, summary):
    mo.md("## Raw ECAD scope by classified asset role")
    rows = [
        {{
            "asset_role": role,
            "files": summary["raw_asset_role_counts"][role],
            "bytes": summary["raw_asset_role_bytes"][role],
        }}
        for role in sorted(summary["raw_asset_role_counts"])
    ]
    mo.ui.table(rows, selection=None)
    return


@app.cell
def _(mo, summary):
    mo.md("## Candidate and bundle distributions")
    candidate_rows = [
        {{"status": status, "locations": count}}
        for status, count in sorted(summary["candidate_status_counts"].items())
    ]
    bundle_rows = [
        {{"bundle": bundle, "count": count}}
        for bundle, count in sorted(summary["bundle_counts"].items())
    ]
    mo.hstack([mo.ui.table(candidate_rows, selection=None), mo.ui.table(bundle_rows, selection=None)])
    return


@app.cell
def _(mo, plan_root, pq):
    mo.md("## Sample board candidates")
    sample = pq.read_table(
        plan_root / "board_candidates.parquet",
        columns=[
            "normalization_input_id",
            "relative_path",
            "processing_status",
            "effective_status",
            "effective_reason_code",
        ],
    ).slice(0, 100).to_pylist()
    mo.ui.table(sample, selection=None, pagination=True)
    return


if __name__ == "__main__":
    app.run()
'''.encode()
    if output.exists():
        if output.read_bytes() != payload:
            raise ValueError(f"existing generated notebook differs: {output}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(output, payload)
    return output
