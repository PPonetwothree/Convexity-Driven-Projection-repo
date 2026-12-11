# Changelog for convexdp

## 0.2.0 (2026-12-11)

Default results are unchanged: `CDP()` with the same parameters gives the
same operator and directions as 0.1.2.

Interpretation
- `feature_importances_`, `loadings_` and `loadings_frame()` show which input
  columns drive each direction.
- `n_components` may be a float in (0, 1) to keep a share of the detour
  signal; the number kept is in `n_components_`.
- New `convexdp.plotting` module (optional `[plot]` extra): `plot_projection`,
  `plot_detours`, `plot_scree`, `plot_loadings`, `plot_sweep`,
  `plot_comparison`, `plot_stability`, `strongest_pairs`.
- `DetourPairs.strongest(n)`.
- `compare_methods(X)` runs CDP, PCA, UMAP, t-SNE (and Isomap or your own
  estimators) and scores them with `evaluate_projection`.

Choosing settings
- `tau="auto"` picks the smallest stable tau from `tau_grid`, computing the
  graph and shortest paths once; details in `tau_path_`.
- `tau_sweep`, `neighbors_sweep` and `parameter_sweep`.
- `bootstrap_stability` refits on subsamples and reports subspace distances.
- `CDP.score` and `detour_scorer` make CDP work with `GridSearchCV` and
  `cross_val_score`.

Real-world data and scale
- `standardize=True` and `missing="mean"`/`"median"` (also in `transform`);
  pandas DataFrames work in and out.
- `convexdp.save` / `convexdp.load` / `CDP.save`, with version checks and a
  `compact` option.
- `n_jobs` now also runs the exact shortest paths in parallel processes
  (identical results).
- `MiniBatchCDP` with `partial_fit` for large data and streams.
- GPU support was evaluated and not added: the shortest paths dominate the
  run time and have no pip-installable GPU implementation.

Extensions
- `KernelCDP` (non-linear, Nystroem feature map), `SparseCDP` (truncated
  power method), `SupervisedCDP` (labels lengthen cross-class edges) and
  `DetourOutlierDetector` (detour- and distance-based outlier scores).

Command line
- `--tau auto`, `--standardize`, `--missing`, `--n-jobs` and `--save-model`;
  the summary line now shows the tau used.

Packaging
- Optional extras `plot`, `pandas`, `umap` and `all`.

## 0.1.2 (2026-12-11)

- Releases carry PyPI provenance again: the wheel and source archive are
  published with Sigstore-signed PEP 740 attestations, verifiable on PyPI.
  The publish workflow retries signing up to three times to ride out
  Sigstore outages. No code changes.
- Aadi Singh is listed as the maintainer (PyPI metadata, licence, docs).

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
