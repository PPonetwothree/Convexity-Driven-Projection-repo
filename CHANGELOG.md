# Changelog for convexdp

## 0.1.1 (2026-12-11)

- Command line: an unreadable input file (for example a header line without
  `--skip-header`, a text column or a missing file) now prints a one-line
  `convexdp: error: ...` message and exits with status 1 instead of a Python
  traceback.
- Documentation: thorough usage manual in `docs/usage.md`.

## 0.1.0 (2026-12-11)

- First release: scikit-learn compatible `CDP` estimator, exact and landmark
  geodesics, truncated pairs, robust reweighting, datasets, metrics and the
  `convexdp` command-line tool.
