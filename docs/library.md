# convexdp: Convexity-Driven Projection for Python

**Detour-aware linear dimensionality reduction with a scikit-learn API.**

Two points can be close in a straight line yet far apart once you have to walk
around a wall, hole or obstacle. CDP finds these misleadingly close pairs with
graph shortest paths and returns the *linear* directions that keep them apart,
rather than the directions of largest variance (PCA).

```bash
pip install convexdp
pip install "git+https://github.com/PPonetwothree/Convexity-Driven-Projection-repo"   # development version
```

Both the install name and the import name are `convexdp`. Requires Python 3.10+, NumPy, SciPy and scikit-learn.
New to the library? Start with the beginner-friendly [usage manual](https://github.com/PPonetwothree/Convexity-Driven-Projection-repo/blob/main/docs/usage.md).

## Quick start

```python
from convexdp import CDP
from convexdp.datasets import make_two_rooms

X = make_two_rooms(1000, random_state=0)   # 2-D floor plan + 8 noise columns
model = CDP(n_components=2).fit(X)
Y = model.transform(X)                     # (1000, 2)

model.components_                # projection directions, shape (2, 10)
model.explained_detour_ratio_    # share of the detour signal per direction
model.eigengap_                  # how well separated the subspace is
```

`CDP` is a regular scikit-learn transformer, so it works with `Pipeline`,
`clone`, `GridSearchCV`, `set_output` and friends. A one-line function is also
available: `convexdp.cdp_project(X, n_components=2)`.

## How it works

1. Build a symmetric k-nearest-neighbour graph whose edges are weighted by
   Euclidean length (`n_neighbors`, default 15).
2. Take every pair of points whose straight-line distance `delta` is at most
   `tau` (default: 10% of the data diameter).
3. Compute the graph (walking) distance `rho` of each pair and give it the
   weight `c = 1 - delta / rho`. Pairs that can walk straight to each other get
   about 0; pairs separated by an obstacle get close to 1.
4. Form `S = (1/N) * sum c * u u^T`, where `u` is the unit vector between the
   two points and `N = n(n-1)/2`.
5. The projection directions are the leading eigenvectors of `S`.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `n_components` | 2 | Number of directions to keep, or a float in (0, 1): the share of detour signal to keep. |
| `n_neighbors` | 15 | Neighbours per point in the graph. |
| `tau` | 0.1 | "Close" threshold for candidate pairs, or `"auto"` to pick it from `tau_grid`. |
| `tau_scale` | `"diameter"` | `"diameter"`: `tau` is a fraction of the data diameter (scale invariant). `"absolute"`: `tau` is in data units. |
| `geodesic` | `"exact"` | `"exact"` Dijkstra, or `"landmark"` (approximate, much faster on large data). |
| `n_landmarks` | 100 | Landmarks for `geodesic="landmark"`. |
| `truncation_quantile` | `None` | Drop detour pairs whose graph distance is above this quantile (paper: 0.5). |
| `reliability` | `None` | Robust reweighting: `"density"`, `"mutual"` or a per-sample score array in [0, 1]. |
| `standardize` | `False` | Divide each column by its standard deviation (for columns in different units). |
| `missing` | `"raise"` | `"mean"` or `"median"` fill NaN values with the training column statistic. |
| `tau_grid` | `None` | Candidates for `tau="auto"` (default: 0.025 to 0.25 of the diameter). |
| `on_unidentified` | `"raise"` | `"raise"`, `"warn"` or `"nan"` when the subspace is not unique. |
| `on_disconnected` | `"warn"` | `"warn"`, `"raise"` or `"ignore"` for a disconnected graph. |
| `store_pairs` | `False` | Keep the candidate pairs in `pairs_` for inspection. |
| `random_state` | `None` | Seeds landmark selection. |
| `n_jobs` | `None` | Parallel jobs for neighbour searches and shortest paths. |

Fitted attributes: `components_`, `eigenvalues_`, `explained_detour_ratio_`,
`all_eigenvalues_`, `detour_operator_`, `eigengap_`, `identification_`,
`tau_`, `diameter_`, `mean_`, `n_candidate_pairs_`, `n_detour_pairs_`,
`n_graph_components_`, `graph_`, `landmarks_`, `rho_cutoff_`, `pairs_`,
`n_components_`, `tau_path_`, `scale_`, `fill_values_`, and the properties
`feature_importances_` and `loadings_`.

## Analysis toolkit (new in 0.2)

```python
import convexdp
from convexdp import plotting                      # pip install "convexdp[plot]"

model = convexdp.CDP(tau="auto").fit(X)            # picks the smallest stable tau
model.feature_importances_                         # which columns drive the axes
plotting.plot_projection(model, X, show_detours=True)
plotting.plot_scree(model)

convexdp.compare_methods(X, ["cdp", "pca", "umap", "tsne"])   # same scores for each
convexdp.tau_sweep(X).to_frame()                   # how the answer changes with tau
convexdp.bootstrap_stability(X, n_resamples=20)    # how much the axes move on subsamples
GridSearchCV(convexdp.CDP(), {"tau": [0.05, 0.1, 0.2]})       # CDP.score = -detour error

model.save("model.joblib"); convexdp.load("model.joblib")
```

| Class | What it adds |
|---|---|
| `MiniBatchCDP` | Fits in batches and supports `partial_fit` for streams; memory depends on the batch size only. |
| `KernelCDP` | Non-linear projection: the detour operator in a Nystroem kernel feature space. |
| `SparseCDP` | Directions with at most `n_nonzero` non-zero loadings each. |
| `SupervisedCDP` | Uses class labels: edges across classes are longer, so class boundaries act as walls. |
| `DetourOutlierDetector` | Outlier and novelty scores: points whose neighbours detour around each other, or that sit far from the data. |

Extras: `convexdp[plot]` (matplotlib), `convexdp[pandas]`, `convexdp[umap]`,
`convexdp[all]`. See the
[usage manual](https://github.com/PPonetwothree/Convexity-Driven-Projection-repo/blob/main/docs/usage.md),
sections 13 to 17, for details and limits.

## When CDP cannot answer

CDP only has something to say if the data contain detours. If no close pair is
separated by an obstacle (for example on convex, blob-like data), or the top
eigenvalues tie, the projection is not unique. By default `fit` then raises
`convexdp.UnidentifiedProjectionError`, whose `status` is one of:

* `"zero_operator"`: no detour pairs were found. Try a larger `tau` or check
  that the data have holes or obstacles at the scale of `tau`.
* `"rank_below_q"`: fewer than `n_components` directions carry any signal.
  Lower `n_components`.
* `"unseparated"`: the eigengap is numerically zero, so any rotation of the
  subspace is equally good.

Use `on_unidentified="warn"` to keep the arbitrary eigenvectors with a
warning, or `"nan"` to reproduce the study code's NaN outputs. A disconnected
neighbourhood graph triggers `convexdp.DisconnectedGraphWarning`: pairs in
different pieces are ignored, so increase `n_neighbors` if the data should be
one connected region.

Standardising every feature (`standardize=True` or `StandardScaler`) inflates
pure-noise columns and can hide the obstacles; use it only when columns have
different units and carry signal.

## Large data sets

The exact method runs Dijkstra from every point that has a candidate pair, in
memory-bounded blocks, so memory is `O(n * n_neighbors + candidate pairs)`
rather than `O(n^2)`. Time still grows roughly like `n^2 log n`. Rough timings
on the two-room layout (10 features, one CPU):

| n | exact | landmark (100) |
|---|---|---|
| 1,000 | 0.2 s | 0.1 s |
| 5,000 | 5 s | 1 s |
| 20,000 | 130 s | 21 s |

The landmark subspace agreed with the exact one to a sin-theta distance of
about 0.002 in these runs. `n_jobs=-1` runs the exact shortest paths in
parallel processes (about 2.4 times faster on 4 cores), and `MiniBatchCDP`
handles data too large for one graph (20,000 points in 6 s). There is no GPU
support: the shortest paths dominate and have no pip-installable GPU version. Fewer neighbours (`n_neighbors=9`, the paper's
sparse-graph variant) and `truncation_quantile` are the other accuracy/speed
levers.

## Datasets and diagnostics

`convexdp.datasets` provides the six controlled geometries of the study, rescaled to
unit diameter and padded with Gaussian noise columns: `make_annulus`,
`make_u_shape`, `make_two_rooms`, `make_punctured_swiss_roll`, `make_torus`,
`make_warehouse` (or `make_benchmark(name, ...)`).

`convexdp.evaluate_projection(X, Y)` scores any embedding (CDP, PCA, UMAP, ...) by
how well it keeps detours: `shortcut_rate`, `detour_error`, `graph_stress` and
`trustworthiness`. `convexdp.subspace_distance(A, B)` compares two sets of
directions.

## Command line

Installing the package adds a `convexdp` command:

```bash
convexdp points.csv --skip-header -o projected.csv --components directions.csv
convexdp points.tsv -d '\t' -k 3 --geodesic landmark --random-state 0
```

## Relation to the paper code

`src/cdp/` and `experiments/` in the repository are the frozen reproduction
code of the study and are unchanged. The library is a separate implementation
whose exact operator matches `src.cdp.cdp.exact_cdp` to floating-point
round-off when called with `tau=0.1, tau_scale="absolute"` on the study's data
(this is checked in `tests/test_library.py`). Differences by design: the
library centres data in `transform`, fixes eigenvector signs, raises instead of
returning NaNs by default, and also zeroes graph-edge pairs in landmark mode.
