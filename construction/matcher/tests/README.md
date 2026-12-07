# Required tests

Before model inference:

- schema and stable-ID tests;
- exact train/calibration/test group-disjointness checks;
- synthetic homography recovery and coordinate-resize round trips;
- `H_raw` versus padded-coordinate regression;
- hard-negative acceptance-gate tests;
- deterministic planning and shard merge;
- failure preservation and identical-run no-op behavior;
- adapter output-contract tests using tiny/fake matchers.

Real model smoke tests belong in immutable compute-run evidence, not the unit suite.
