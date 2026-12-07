# Stage 4A — PCB photo ↔ ECAD matcher benchmark

> **The render representation, matcher, and acceptance gate have been chosen.** The final
> as-built approach is specified in [`MATCHER_APPROACH.md`](MATCHER_APPROACH.md) and promoted
> by [ADR 0016](../../docs/decisions/0016-stage6-matcher-promotion.md). `PLAN.md` and the
> `*_RESULTS_2026-07-12.md` files are superseded as design/current-results documents and
> marked as such.

This isolated experiment chooses the render representation, matcher, and geometric
acceptance gate before any corpus-wide Stage 4 render/match run.

It is intentionally separate from the portable `ecad_corpus` core package. GPU/model
libraries, third-party matcher code, and weights must not become core dependencies merely
because they are being evaluated.

## Intended layout

```text
stage4a_matcher_benchmark/
  PLAN.md                    frozen experiment and promotion plan
  pyproject.toml             isolated uv environment
  configs/                   versioned benchmark/model/representation configs
  src/ecad_match_bench/
    adapters/                thin model adapters; no copied upstream implementations
  tests/                     synthetic geometry and contract tests
  workflows/                 thin local/SLURM launchers
```

Large data, model weights, caches, and generated results belong under configured shared
storage or node-local scratch, never in this directory or `$HOME`.

## Legacy XFeat near-miss reconstruction

`python -m ecad_match_bench.legacy_near_miss --config <runtime-config.json>` reconstructs
a reviewable score-[10,25) corpus from preserved Parquet tables and generated review
media. Runtime configuration supplies all input/catalog/media/output locations; the
library contains no cluster paths and never opens raw source CAD or photos.

The immutable output separates:

- `pairs.parquet`: CAD-content + side + canonical photo-location relations;
- `attempts.parquet`: exact historical XFeat attempts and homographies;
- `observations.parquet`: task-preserving legacy human evidence;
- `manifest_unlabeled_pairs.json`: one preferred attempt per wholly unlabeled pair;
- `manifest_recheck_fixable.json`: historical `fixable`/`uncertain` attempts;
- `manifest_unlabeled.json` and `manifest_all.json`: attempt-level review views.

Existing projection labels are kept as separate observations rather than treated as
match-quality ground truth. Builds checksum all input tables, stage outputs atomically, and make
an identical completed run a verified no-op.
