# Configurations

Planned immutable configuration families:

- `benchmark_*.yaml`: frozen cohort/split and ground-truth policy
- `matcher_*.yaml`: model commit, weights, resolution, sampling, and confidence settings
- `representation_*.yaml`: render/photo preprocessing recipe
- `estimator_*.yaml`: shared correspondence filtering, MAGSAC, and plausibility gates

A run fingerprint must include canonicalized configuration content, benchmark manifest
checksum, adapter implementation version, upstream commit, weight checksum, and relevant
tool versions. No configuration file should contain a machine-specific model path.
