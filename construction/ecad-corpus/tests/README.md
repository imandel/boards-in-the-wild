# Tests and fixtures

The Stage 0 fixture is under `tests/fixtures/stage0/`; its contract is documented
in that directory's README and enumerated by `manifest.json`. Contract checks are
under `tests/fixture/` and use only the Python standard library.

Run the fixture checks without installing the future package:

```text
python -m unittest discover -s tests/fixture -p 'test_*.py'
```

These checks verify inventory, relative-path safety, semantic case coverage,
failure metadata, projection-oracle consistency, and synthetic provenance. They
do not scan legacy roots, invoke KiCad, require image-model dependencies/GPU
hardware, or presume scanner/schema APIs. Stage implementations should add their
own integration tests once those APIs exist.
