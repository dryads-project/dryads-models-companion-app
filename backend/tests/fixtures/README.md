# Test fixtures

`run_metadata.json` and `preprocess_spec.json` are verbatim copies of the fire
evolution deliverable's sidecar files (see docs/fire-evolution-analysis.md).
Tests use them to instantiate the vendored architecture and generate a
random-weight checkpoint — the real `best.pt` is never committed.
