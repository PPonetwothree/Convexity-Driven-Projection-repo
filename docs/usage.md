# convexdp usage manual

**convexdp 0.1.2** · Python 3.10+ · BSD 3-Clause License ·
[PyPI](https://pypi.org/project/convexdp/) ·
[Source](https://github.com/PPonetwothree/Convexity-Driven-Projection-repo)

`convexdp` implements **Convexity-Driven Projection (CDP)**, a *linear*
dimensionality-reduction method that keeps the obstacles, holes and walls in
your data visible after projection. This manual covers every public class,
function, parameter, attribute, exception, dataset, metric and command-line
option, with worked examples, troubleshooting and an FAQ.

## Contents

1. [What CDP does and when to use it](#1-what-cdp-does-and-when-to-use-it)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [Key ideas in plain language](#4-key-ideas-in-plain-language)
5. [The `CDP` estimator: full reference](#5-the-cdp-estimator-full-reference)
6. [The `cdp_project` function](#6-the-cdp_project-function)
7. [Inspecting detour pairs: `DetourPairs`](#7-inspecting-detour-pairs-detourpairs)
8. [Errors and warnings](#8-errors-and-warnings)
9. [Example datasets: `convexdp.datasets`](#9-example-datasets-convexdpdatasets)
10. [Evaluation metrics: `convexdp.metrics`](#10-evaluation-metrics-convexdpmetrics)
11. [Command-line tool](#11-command-line-tool)
12. [Worked examples](#12-worked-examples)
13. [Performance and large data](#13-performance-and-large-data)
14. [Reproducibility](#14-reproducibility)
15. [Troubleshooting](#15-troubleshooting)
16. [FAQ](#16-faq)
17. [Relation to the paper's study code](#17-relation-to-the-papers-study-code)
18. [Releasing a new version (maintainers)](#18-releasing-a-new-version-maintainers)
19. [Licence and citation](#19-licence-and-citation)

---

## 1. What CDP does and when to use it

Imagine two people standing on either side of a wall. In a straight line they
are one metre apart, but to meet they must walk ten metres to the door. CDP
looks for exactly these pairs of points, **close in a straight line but far
apart when you walk through the data**, and finds the directions in feature
space that keep them apart.

Compared with other methods:

| Method | Linear? | What it keeps |
|---|---|---|
| PCA | yes | directions of largest variance |
| **CDP** | **yes** | **directions that separate "detour" pairs (walls, holes, obstacles)** |
| Isomap, UMAP, t-SNE | no | neighbourhoods or walking distances, through a non-linear map |

**Use CDP when:**

* your data have gaps, holes, rooms, corridors or obstacles, and you want a
  projection in which they remain visible;
* you need a *linear* map: interpretable directions (`components_`) that can be
  applied to new data with a single matrix product;
* you want to know *which original features* carry the obstacle structure.

**CDP is not the right tool when:**

* the data form one solid, convex blob (no detours exist, so CDP has nothing to
  say and will tell you so, see [section 8](#8-errors-and-warnings));
* you need a non-linear "unrolling" of a manifold (use Isomap or UMAP);
* the obstacle structure only appears at a scale much larger than the local
  neighbourhood (increase `tau`, see [section 5](#5-the-cdp-estimator-full-reference)).

---

## 2. Installation

### 2.1 From PyPI (recommended)

```bash
pip install convexdp
```

Requirements, installed automatically: Python 3.10 or newer, NumPy 1.22+,
SciPy 1.8+ and scikit-learn 1.2+. The package is pure Python and works on
Windows, macOS and Linux.

### 2.2 Check the installation

```bash
python -c "import convexdp; print(convexdp.__version__)"   # 0.1.2
convexdp --version                                          # convexdp 0.1.2
```

### 2.3 Upgrade, pin or uninstall

```bash
pip install --upgrade convexdp     # latest version
pip install "convexdp==0.1.2"      # exact version
pip uninstall convexdp
```

### 2.4 Install the development version

```bash
pip install "git+https://github.com/PPonetwothree/Convexity-Driven-Projection-repo"
```

### 2.5 Install for development (editable, with tests)

```bash
git clone https://github.com/PPonetwothree/Convexity-Driven-Projection-repo
cd Convexity-Driven-Projection-repo
pip install -e ".[dev]"            # adds pytest, mypy and build
python -m pytest -q tests          # runs the library and paper-code tests
python -m mypy                     # type-checks lib/convexdp
```

The paper-code tests (`tests/test_numerics.py`, `tests/test_protocol.py`) also
need `pandas` and `matplotlib`.

### 2.6 Optional extras used in this manual

Plotting examples use `matplotlib`; the DataFrame example uses `pandas`. Neither
is required by `convexdp` itself:

```bash
pip install matplotlib pandas
```

### 2.7 Name clash note

The import name is `convexdp` and the distribution name is `convexdp`. It is
unrelated to the PyPI packages `cdp`, `cdproj` or `pycdp`.

---

## 3. Quick start

```python
from convexdp import CDP
from convexdp.datasets import make_two_rooms

# 1000 points on a floor plan of two rooms joined by a door,
# hidden in 10 columns (2 real + 8 small-noise columns).
X = make_two_rooms(1000, random_state=0)

model = CDP(n_components=2)     # keep 2 directions
Y = model.fit_transform(X)      # Y.shape == (1000, 2)

print(model.identification_)          # "identified": a unique answer was found
print(model.explained_detour_ratio_)  # share of the detour signal per direction
```

Plot it:

```python
import matplotlib
matplotlib.use("Agg")  # remove this line in a notebook or interactive session
import matplotlib.pyplot as plt

plt.scatter(Y[:, 0], Y[:, 1], s=4)
plt.title("CDP projection of the two-room layout")
plt.savefig("cdp_two_rooms.png", dpi=150)
```

Apply the learned directions to new data:

```python
X_new = make_two_rooms(200, random_state=1)
Y_new = model.transform(X_new)        # uses the directions learned from X
```

`X` may be any 2-D array-like of numbers: a NumPy array, a list of lists, or a
pandas DataFrame. Rows are points; columns are features.

---

## 4. Key ideas in plain language

**Neighbourhood graph.** Each point is connected to its `n_neighbors` nearest
points. Edges are as long as the straight-line distance between their ends.

**Walking (geodesic) distance, `rho`.** The length of the shortest path
between two points that only moves along graph edges. It is never shorter than
the straight-line distance.

**Straight-line (Euclidean) distance, `delta`.**

**Candidate pairs.** Only pairs that are *close* are examined: `delta <= tau`.
By default `tau` is 10% of the data's diameter (the largest distance between
any two points).

**Detour weight, `c = 1 - delta / rho`.** Close to 0 if you can walk almost
straight from one point to the other, close to 1 if you must take a long
detour. Pairs that are direct graph neighbours, duplicate points, or in
different graph components get weight 0.

**Detour operator, `S`.** A `n_features x n_features` matrix that adds up, for
every candidate pair, the direction between the two points, weighted by `c`:

```
S = (1 / N) * sum over pairs of  c * u u^T,     u = (x_i - x_j) / |x_i - x_j|,
N = n (n - 1) / 2
```

**Projection directions.** The top eigenvectors of `S` (stored in
`components_`). They are the directions in which detour pairs are most
separated.

**Eigengap.** The difference between the last kept eigenvalue and the next
one. A clear gap means the chosen directions are well defined; a zero gap
means several choices are equally good.

**Identification.** CDP reports whether the answer is unique
(`"identified"`), or why not (`"zero_operator"`, `"rank_below_q"`,
`"unseparated"`). See [section 8](#8-errors-and-warnings).

**Scale invariance.** With the default `tau_scale="diameter"`, multiplying
your data by a constant or shifting it gives exactly the same directions.

---

## 5. The `CDP` estimator: full reference

```python
from convexdp import CDP

CDP(
    n_components=2,
    *,
    n_neighbors=15,
    tau=0.1,
    tau_scale="diameter",
    geodesic="exact",
    n_landmarks=100,
    truncation_quantile=None,
    reliability=None,
    on_unidentified="raise",
    on_disconnected="warn",
    store_pairs=False,
    random_state=None,
    n_jobs=None,
)
```

All arguments after `n_components` are keyword-only. `CDP` is a regular
scikit-learn transformer: it supports `get_params`, `set_params`, `clone`,
`Pipeline`, `set_output` and passes scikit-learn's estimator checks.

### 5.1 Parameters

#### `n_components` : int, default `2`

Number of projection directions (output columns). Must satisfy
`1 <= n_components <= n_features`. Use 2 or 3 for visualisation.

#### `n_neighbors` : int, default `15`

Number of nearest neighbours per point in the graph that estimates walking
distances. Must be at least 1; values above `n_samples - 1` are clipped.

* Too small: the graph breaks into pieces (`DisconnectedGraphWarning`) or
  misses paths, so ordinary pairs look like detours.
* Too large: edges jump across thin walls ("shortcuts"), so real detours
  disappear.
* `9` is the paper's faster "sparse-graph" setting; 10 to 30 is a sensible
  range.

#### `tau` : float, default `0.1`

How close two points must be (in a straight line) to be examined. Must be a
positive, finite number. Interpreted according to `tau_scale`.

* Larger `tau`: more candidate pairs, detects larger obstacles, slower.
* Smaller `tau`: only very local detours (thin walls), faster.

#### `tau_scale` : `"diameter"` or `"absolute"`, default `"diameter"`

* `"diameter"`: the threshold actually used is `tau * diameter_`, where
  `diameter_` is the largest pairwise distance in the training data. This
  makes CDP invariant to the units of your data. Recommended.
* `"absolute"`: `tau` is used as given, in your data's units. Use it when you
  know the physical size of the obstacles, or to match the paper's study code
  (which first rescales data to unit diameter).

The threshold actually used is stored in `tau_`.

#### `geodesic` : `"exact"` or `"landmark"`, default `"exact"`

How walking distances are computed.

* `"exact"`: Dijkstra's shortest-path algorithm from every point that has a
  candidate pair. Accurate; time grows roughly with `n^2 log n`.
* `"landmark"`: picks `n_landmarks` random points ("landmarks"), computes
  distances only from them, and estimates each pair's walking distance as the
  shortest route through any landmark. Always an over-estimate, but usually
  very close. Much faster on large data (see
  [section 13](#13-performance-and-large-data)).

#### `n_landmarks` : int, default `100`

Number of landmarks when `geodesic="landmark"` (ignored otherwise). Must be at
least 1; clipped to `n_samples`. More landmarks are more accurate and slower.

#### `truncation_quantile` : float in (0, 1] or `None`, default `None`

If set, detour pairs whose walking distance is above this quantile of all
detour pairs' walking distances are dropped. `0.5` keeps the shorter half (the
paper's "truncated-pair" variant). Useful to reduce the influence of very long
detours or of a few spurious ones. The cut-off used is stored in
`rho_cutoff_`.

#### `reliability` : `None`, `"density"`, `"mutual"` or array of shape `(n_samples,)`, default `None`

Optional robust reweighting. Each point gets a score `s` between 0 and 1, and
every pair's weight is multiplied by `sqrt(s_i * s_j)`.

* `"density"`: points in sparse regions (far from their neighbours) get lower
  scores. Helps when density varies a lot.
* `"mutual"`: the fraction of a point's neighbours that also list it as a
  neighbour. Isolated or outlying points that create false shortcuts get
  lower scores.
* array: your own per-point scores, all finite and in `[0, 1]`, for example
  measurement-quality weights. The length must equal the number of training
  points.

#### `on_unidentified` : `"raise"`, `"warn"` or `"nan"`, default `"raise"`

What `fit` does when the directions are not uniquely determined (see
[section 8](#8-errors-and-warnings)).

* `"raise"`: raise `UnidentifiedProjectionError`. Safest.
* `"warn"`: emit `UnidentifiedProjectionWarning` and keep the leading
  eigenvectors anyway (any valid choice among the tied ones).
* `"nan"`: silently set `components_` to NaN, so `transform` returns NaN. This
  matches the paper's study code.

#### `on_disconnected` : `"warn"`, `"raise"` or `"ignore"`, default `"warn"`

What to do when the neighbourhood graph splits into several pieces. Pairs in
different pieces have no walking distance and contribute nothing.

* `"warn"`: emit `DisconnectedGraphWarning` and continue.
* `"raise"`: raise `ValueError`.
* `"ignore"`: continue silently (useful when the data are genuinely clustered).

#### `store_pairs` : bool, default `False`

If `True`, keep every candidate pair with its distances and weight in
`pairs_` (a [`DetourPairs`](#7-inspecting-detour-pairs-detourpairs) object).
Uses memory proportional to the number of candidate pairs.

#### `random_state` : int, `numpy.random.RandomState` or `None`, default `None`

Seeds landmark selection. Has no effect with `geodesic="exact"`, which is
fully deterministic. Set an integer for repeatable landmark results.

#### `n_jobs` : int or `None`, default `None`

Number of parallel jobs for the nearest-neighbour searches (passed to
scikit-learn). `-1` uses all cores. Shortest-path computation is
single-threaded.

### 5.2 Methods

| Method | Description |
|---|---|
| `fit(X, y=None)` | Learn the directions from `X` of shape `(n_samples, n_features)`. Needs at least 2 samples, finite values only. `y` is ignored. Returns `self`. |
| `transform(X)` | Project `X` onto the learned directions: `(X - mean_) @ components_.T`. `X` must have the same number of features as in `fit`. Returns `(n_samples, n_components)`. |
| `fit_transform(X, y=None)` | `fit(X)` then `transform(X)`. |
| `inverse_transform(Y)` | Map projected points back to feature space: `Y @ components_ + mean_`. This is the closest point *in the projection plane*, not the original point. |
| `get_feature_names_out()` | Output column names: `["cdp0", "cdp1", ...]`. |
| `set_output(transform="pandas")` | Make `transform` return a pandas DataFrame (scikit-learn 1.2+). |
| `get_params()`, `set_params(**p)` | Standard scikit-learn parameter access. |

### 5.3 Fitted attributes

Available after `fit` (names end with an underscore).

| Attribute | Type / shape | Meaning |
|---|---|---|
| `components_` | `(n_components, n_features)` | Projection directions, one per row, orthonormal, ordered by eigenvalue. Each row's largest-magnitude entry is positive, so signs are reproducible. |
| `eigenvalues_` | `(n_components,)` | Eigenvalues of the detour operator for the kept directions, decreasing. |
| `explained_detour_ratio_` | `(n_components,)` | `eigenvalues_ / trace(S)`: the share of the total detour signal each direction captures (like PCA's `explained_variance_ratio_`). |
| `all_eigenvalues_` | `(n_features,)` | Every eigenvalue of `S`, decreasing. |
| `detour_operator_` | `(n_features, n_features)` | The symmetric positive semi-definite matrix `S`. |
| `eigengap_` | float | `all_eigenvalues_[n_components-1] - all_eigenvalues_[n_components]`; `inf` when `n_components == n_features`. |
| `identification_` | str | `"identified"`, `"zero_operator"`, `"rank_below_q"` or `"unseparated"`. |
| `tau_` | float | The absolute distance threshold actually used. |
| `diameter_` | float or `None` | Largest pairwise distance of the training data (only with `tau_scale="diameter"`). |
| `mean_` | `(n_features,)` | Per-feature mean, subtracted by `transform`. |
| `n_candidate_pairs_` | int | Pairs with straight-line distance `<= tau_`. |
| `n_detour_pairs_` | int | Candidate pairs with a positive weight. |
| `n_graph_components_` | int | Number of connected pieces of the neighbourhood graph (1 is ideal). |
| `graph_` | `scipy.sparse.csr_matrix (n_samples, n_samples)` | The symmetric neighbourhood graph, edge weights = Euclidean lengths. |
| `landmarks_` | int array or `None` | Indices of landmarks (only with `geodesic="landmark"`). |
| `rho_cutoff_` | float or `None` | Walking-distance cut-off (only with `truncation_quantile`). NaN if there were no detour pairs. |
| `pairs_` | `DetourPairs` or `None` | Candidate pairs (only with `store_pairs=True`). |
| `n_features_in_` | int | Number of input features. |
| `feature_names_in_` | str array | Input column names, only when `X` was a DataFrame with string column names. |

### 5.4 Reading the attributes

```python
import numpy as np
from convexdp import CDP
from convexdp.datasets import make_two_rooms

X = make_two_rooms(1000, random_state=0)
model = CDP().fit(X)

print("status:", model.identification_)
print("detour pairs:", model.n_detour_pairs_, "of", model.n_candidate_pairs_, "candidates")
print("explained detour ratio:", model.explained_detour_ratio_.round(3))
print("eigengap:", model.eigengap_)
print("all eigenvalues:", model.all_eigenvalues_.round(6))

# Which original features drive each direction?
for k, row in enumerate(model.components_):
    top = np.argsort(-np.abs(row))[:3]
    print(f"direction {k}: features {top.tolist()} with loadings {row[top].round(3).tolist()}")
```

For the two-room data, the first two features (the floor-plan coordinates)
dominate both directions, and the 8 noise features get small loadings.

---

## 6. The `cdp_project` function

```python
from convexdp import cdp_project

Y = cdp_project(X, n_components=2, **params)
```

Shorthand for `CDP(n_components, **params).fit_transform(X)`. Accepts every
`CDP` parameter as a keyword. Use it for one-off projections; use the `CDP`
class when you need the fitted attributes or want to transform new data.

```python
Y = cdp_project(X, n_components=2, n_neighbors=10, geodesic="landmark", random_state=0)
```

---

## 7. Inspecting detour pairs: `DetourPairs`

With `store_pairs=True`, `model.pairs_` is a `convexdp.DetourPairs`: an
immutable record with one entry per candidate pair `i < j`.

| Field / method | Meaning |
|---|---|
| `i`, `j` | Integer arrays: indices of the two points (`i < j`). |
| `euclidean` | Straight-line distance `delta`. |
| `geodesic` | Walking distance `rho` (`inf` if in different graph pieces). |
| `weight` | Weight used in the operator (0 for excluded pairs). |
| `detour_ratio` | Property: `geodesic / euclidean` (1 = no detour, 3 = walk is 3x longer). |
| `admissible()` | A new `DetourPairs` with only the positive-weight pairs. |
| `len(pairs)` | Number of pairs. |

```python
import numpy as np
from convexdp import CDP
from convexdp.datasets import make_two_rooms

X = make_two_rooms(800, random_state=0)
model = CDP(store_pairs=True).fit(X)
pairs = model.pairs_.admissible()

print(len(pairs), "detour pairs")
worst = np.argsort(-pairs.detour_ratio)[:5]
for t in worst:
    print(f"points {pairs.i[t]} and {pairs.j[t]}: straight {pairs.euclidean[t]:.3f}, "
          f"walk {pairs.geodesic[t]:.3f}, weight {pairs.weight[t]:.3f}")
```

Plot the strongest detour pairs on the floor plan:

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

strong = pairs.weight > np.quantile(pairs.weight, 0.99)
plt.scatter(X[:, 0], X[:, 1], s=3, c="lightgray")
for a, b in zip(pairs.i[strong], pairs.j[strong]):
    plt.plot(X[[a, b], 0], X[[a, b], 1], lw=0.5, c="crimson")
plt.title("Strongest detour pairs cross the wall")
plt.savefig("detour_pairs.png", dpi=150)
```

---

## 8. Errors and warnings

All are importable from `convexdp`.

| Name | Kind | Raised / emitted when |
|---|---|---|
| `UnidentifiedProjectionError` | exception (`RuntimeError`) | `fit` cannot find a unique answer and `on_unidentified="raise"`. |
| `UnidentifiedProjectionWarning` | warning | Same situation with `on_unidentified="warn"`. |
| `DisconnectedGraphWarning` | warning | The neighbourhood graph has more than one piece and `on_disconnected="warn"`. |
| `CDPWarning` | warning base class | Parent of both warnings above; filter it to silence all `convexdp` warnings. |
| `ValueError` | exception | Invalid parameter, fewer than 2 samples, NaN or infinite input, wrong number of features in `transform`, bad `reliability` array, disconnected graph with `on_disconnected="raise"`. |
| `sklearn.exceptions.NotFittedError` | exception | `transform` or `inverse_transform` called before `fit`. |

### 8.1 Identification statuses

`UnidentifiedProjectionError` has a `status` attribute and an `eigenvalues`
attribute (all eigenvalues, decreasing).

| `status` | Meaning | What to try |
|---|---|---|
| `"zero_operator"` | No candidate pair has a measurable detour. The data look convex at the scale of `tau`. | Increase `tau` (e.g. 0.2 or 0.3); check the data really contain holes or walls; check `n_neighbors` is not so large that edges jump over them. |
| `"rank_below_q"` | Fewer than `n_components` directions carry any detour signal (e.g. all detours point the same way). | Lower `n_components`. |
| `"unseparated"` | The eigenvalue after the last kept one equals it, so the subspace is not unique (e.g. a perfectly symmetric ring with `n_components=1`). | Change `n_components`, or accept an arbitrary choice with `on_unidentified="warn"`. |

### 8.2 Handling errors in code

```python
import warnings
import numpy as np
from convexdp import CDP, CDPWarning, UnidentifiedProjectionError

# Points evenly spaced on a straight line: no pair needs a detour,
# so there is nothing for CDP to find.
t = np.linspace(0, 1, 50)
line = np.column_stack([t, 2 * t, -t])

try:
    CDP(n_components=2).fit(line)
except UnidentifiedProjectionError as err:
    print("status:", err.status)
    print("top eigenvalues:", err.eigenvalues[:3])

# Keep going with a warning instead
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model = CDP(n_components=2, on_unidentified="warn").fit(line)
print([type(w.message).__name__ for w in caught])

# Silence every convexdp warning
warnings.filterwarnings("ignore", category=CDPWarning)
```

---

## 9. Example datasets: `convexdp.datasets`

Six controlled shapes from the CDP study. Each is sampled uniformly, centred,
scaled to **unit diameter**, then padded with extra columns of Gaussian noise.

| Function | Shape | Real dimensions | Obstacle |
|---|---|---|---|
| `make_annulus` | Ring, inner radius 0.35, outer 1 (before scaling) | 2 | central hole |
| `make_u_shape` | U-shaped region in a 2x2 square, arms 0.45 wide | 2 | gap between the arms |
| `make_two_rooms` | 2x2 square split by a wall with one door | 2 | wall |
| `make_punctured_swiss_roll` | Rolled-up sheet with a rectangular hole | 3 | roll layers + hole |
| `make_torus` | Doughnut surface, radii 1 and 0.35 | 3 | central hole |
| `make_warehouse` | 4x4 floor with a 3x3 grid of square pillars | 2 | nine pillars |

All share the same signature:

```python
make_two_rooms(n_samples=1000, *, n_features=10, noise=0.01,
               random_state=None, return_shape=False)
```

| Parameter | Meaning |
|---|---|
| `n_samples` | Number of points (at least 1). |
| `n_features` | Total columns; at least the shape's real dimension (2 or 3). |
| `noise` | Standard deviation of the extra noise columns. |
| `random_state` | Integer seed, `RandomState` or `None`. |
| `return_shape` | Also return the clean shape coordinates. |

Returns `X` of shape `(n_samples, n_features)`, or `(X, shape)` when
`return_shape=True`. The first 2 or 3 columns of `X` equal `shape`.

The generic form takes the name as a string. `BENCHMARKS` lists the valid
names:

```python
from convexdp.datasets import BENCHMARKS, make_benchmark

print(BENCHMARKS)
# ('annulus', 'u_shape', 'two_rooms', 'punctured_swiss_roll', 'torus', 'warehouse')

for name in BENCHMARKS:
    X, shape = make_benchmark(name, 500, n_features=6, random_state=0, return_shape=True)
    print(f"{name:22s} X{X.shape} shape{shape.shape}")
```

These generators use an ordinary `random_state`. They do not reproduce the
paper's frozen random streams; for that, use the study code (section 17).

---

## 10. Evaluation metrics: `convexdp.metrics`

### 10.1 `evaluate_projection`

```python
evaluate_projection(X, Y, *, n_neighbors=15, tau=0.1, tau_scale="diameter",
                    n_pairs=20000, shortcut_threshold=0.05, random_state=None)
```

Scores how well **any** embedding `Y` of `X` respects detours: CDP, PCA, UMAP,
t-SNE or your own. It samples `n_pairs` random pairs, computes their walking
distances in `X` on a k-NN graph, and compares them with distances in `Y`.
Distances in `X` and `Y` are each divided by their own diameter, so the scores
do not depend on units.

| Returned key | Meaning | Better |
|---|---|---|
| `shortcut_rate` | Fraction of detour pairs whose embedded distance is at most `shortcut_threshold` times their walking distance: detours the projection collapsed. NaN if no detour pairs were sampled. | lower |
| `detour_error` | Relative error between (max-normalised) walking distances and embedded distances, over detour pairs. | lower |
| `graph_stress` | The same relative error over all connected sampled pairs. | lower |
| `trustworthiness` | scikit-learn's trustworthiness: are neighbours in `Y` also neighbours in `X`? Between 0 and 1. | higher |
| `n_detour_pairs` | Number of detour pairs among the sampled pairs. | (information) |

`Y` may be 1-D (one column). `X` and `Y` must have the same number of rows;
at least 3 samples are needed.

### 10.2 `subspace_distance`

```python
subspace_distance(A, B) -> float
```

Compares two sets of directions, each of shape `(q, n_features)` (e.g. two
`components_`). Returns a number between 0 (same subspace) and 1 (some
direction of one is perpendicular to the other). Signs and rotations within
the subspace are ignored. Raises `ValueError` if the shapes differ.

```python
import numpy as np
from convexdp import CDP, subspace_distance
from convexdp.datasets import make_two_rooms

X = make_two_rooms(1000, random_state=0)
exact = CDP().fit(X)
fast = CDP(geodesic="landmark", random_state=0).fit(X)
print("landmark vs exact:", subspace_distance(exact.components_, fast.components_))

floor_plane = np.eye(X.shape[1])[:2]  # the first two coordinate axes
print("CDP vs true floor plane:", subspace_distance(exact.components_, floor_plane))
```

---

## 11. Command-line tool

Installing `convexdp` adds a `convexdp` command (also available as
`python -m convexdp`). It reads a table of numbers, fits CDP and writes the
projection.

```
convexdp INPUT [options]
```

| Option | Default | Meaning |
|---|---|---|
| `INPUT` | (required) | Text file of numbers, one row per point. `-` reads standard input. |
| `-o, --output FILE` | `-` (screen) | Where to write the projection. |
| `-k, --n-components N` | `2` | Number of output columns. |
| `--n-neighbors N` | `15` | Neighbours per point. |
| `--tau T` | `0.1` | Closeness threshold. |
| `--tau-scale {diameter,absolute}` | `diameter` | How `--tau` is interpreted. |
| `--geodesic {exact,landmark}` | `exact` | Walking-distance method. |
| `--n-landmarks N` | `100` | Landmarks for `--geodesic landmark`. |
| `--truncation-quantile Q` | none | Drop the longest detours above this quantile. |
| `--reliability {density,mutual}` | none | Robust reweighting. |
| `--on-unidentified {raise,warn,nan}` | `raise` | Behaviour when no unique answer exists. |
| `--random-state N` | none | Seed for landmarks. |
| `-d, --delimiter D` | `,` | Column separator. Use `'\t'` or `tab` for tab-separated files. |
| `--skip-header` | off | Ignore the first line (column names). |
| `--components FILE` | none | Also save the directions (`n_components` rows) to `FILE`. |
| `--version` | | Print the version and exit. |
| `-h, --help` | | Print help and exit. |

**Output.** The projection file has a header line `cdp0,cdp1,...` (joined with
the chosen delimiter) followed by one row per input point, in input order. A
summary line (number of detour pairs, eigengap, identification status) is
printed to the terminal's error stream, so it never mixes with output sent to
the screen or a pipe.

**Exit codes.** `0` on success. `1` if the input could not be read or fitting
failed (a one-line `convexdp: error: ...` message explains why, e.g. a header
line without `--skip-header`, an unidentified projection, or `n_components`
larger than the number of columns). `2` for invalid command-line options.

**Input rules.** All values must be numeric; no missing values; every row must
have the same number of columns. Remove ID or label columns first.

Examples:

```bash
# Comma-separated file with a header line, output to a file
convexdp points.csv --skip-header -o projected.csv

# Tab-separated, 3 components, fast landmark mode, also save directions
convexdp points.tsv -d '\t' -k 3 --geodesic landmark --random-state 0 \
    -o projected.tsv --components directions.tsv

# Read from a pipe, write to the screen
cat points.csv | convexdp - --skip-header

# Keep going (with a warning) even when the answer is not unique
convexdp points.csv --skip-header --on-unidentified warn -o projected.csv
```

---

## 12. Worked examples

### 12.1 CDP versus PCA on the warehouse floor

```python
from sklearn.decomposition import PCA
from convexdp import CDP, evaluate_projection
from convexdp.datasets import make_warehouse

X = make_warehouse(1500, random_state=0)
Y_cdp = CDP().fit_transform(X)
Y_pca = PCA(2).fit_transform(X)

for name, Y in [("CDP", Y_cdp), ("PCA", Y_pca)]:
    s = evaluate_projection(X, Y, random_state=0)
    print(f"{name}: shortcut_rate={s['shortcut_rate']:.3f} detour_error={s['detour_error']:.3f} "
          f"graph_stress={s['graph_stress']:.3f} trustworthiness={s['trustworthiness']:.3f}")
```

On these synthetic shapes the obstacle plane is also the high-variance plane,
so PCA and CDP agree closely. CDP's advantage shows when the obstacles lie in
directions with *less* variance than others, as in the next example.

### 12.2 When the obstacle is not the high-variance direction

A tall, hollow elliptical tube: the cross-section is a ring (a hole you must
walk around), while the height is long but obstacle-free. PCA keeps the height
because it has the most variance; CDP keeps the cross-section, where the hole
is.

```python
import numpy as np
from sklearn.decomposition import PCA
from convexdp import CDP, subspace_distance

rng = np.random.RandomState(0)
n = 2000
theta = rng.uniform(0, 2 * np.pi, n)
X = np.column_stack([1.15 * np.cos(theta),        # ellipse, x
                     np.sin(theta),               # ellipse, y
                     rng.uniform(-12, 12, n)])    # tall, featureless height

cross_section = np.eye(3)[:2]                     # the x-y plane
cdp = CDP().fit(X)
pca = PCA(2).fit(X)
print("CDP distance from cross-section:", round(subspace_distance(cdp.components_, cross_section), 3))
print("PCA distance from cross-section:", round(subspace_distance(pca.components_, cross_section), 3))
```

CDP's directions lie in the cross-section (distance about 0.01), so the
projection shows the ring. PCA's include the height (distance 1.0), so the
ring collapses to a line. This is the constructed comparison shown at the top
of the repository README.

### 12.3 Choosing `tau` and `n_neighbors`

A quick sweep shows how many detours are found and how clear the answer is.

```python
from convexdp import CDP, UnidentifiedProjectionError
from convexdp.datasets import make_annulus

X = make_annulus(1000, random_state=0)
for tau in [0.02, 0.05, 0.1, 0.2, 0.3]:
    for k in [8, 15, 30]:
        try:
            m = CDP(tau=tau, n_neighbors=k).fit(X)
            print(f"tau={tau:<5} k={k:<3} detours={m.n_detour_pairs_:<7} "
                  f"gap={m.eigengap_:.2e} ratio={m.explained_detour_ratio_.sum():.2f}")
        except UnidentifiedProjectionError as err:
            print(f"tau={tau:<5} k={k:<3} not identified ({err.status})")
```

Guidelines: prefer settings with a single graph piece
(`n_graph_components_ == 1`), many detour pairs, and an eigengap that is
clearly larger than zero. Results that change little across neighbouring
settings are trustworthy.

### 12.4 Large data with landmarks

```python
import time
from convexdp import CDP, subspace_distance
from convexdp.datasets import make_two_rooms

X = make_two_rooms(4000, random_state=0)
t = time.time(); exact = CDP().fit(X); t_exact = time.time() - t
t = time.time(); fast = CDP(geodesic="landmark", n_landmarks=100, random_state=0).fit(X); t_fast = time.time() - t
print(f"exact {t_exact:.1f}s, landmark {t_fast:.1f}s, "
      f"difference {subspace_distance(exact.components_, fast.components_):.4f}")
```

### 12.5 Robust reweighting with outliers

```python
import numpy as np
from convexdp import CDP, subspace_distance
from convexdp.datasets import make_two_rooms

rng = np.random.RandomState(0)
X = make_two_rooms(1000, random_state=0)
outliers = X[rng.choice(len(X), 30)] + rng.normal(0, 0.1, (30, X.shape[1]))
X_noisy = np.vstack([X, outliers])

clean = CDP().fit(X)
for rel in [None, "density", "mutual"]:
    m = CDP(reliability=rel).fit(X_noisy)
    print(f"reliability={rel!s:8} distance to clean fit: "
          f"{subspace_distance(clean.components_, m.components_):.4f}")

# Your own scores, e.g. down-weight the known outliers:
scores = np.r_[np.ones(len(X)), np.full(30, 0.1)]
m = CDP(reliability=scores).fit(X_noisy)
```

### 12.6 Truncated pairs

```python
from convexdp import CDP, subspace_distance
from convexdp.datasets import make_u_shape

X = make_u_shape(1000, random_state=0)
full = CDP().fit(X)
half = CDP(truncation_quantile=0.5).fit(X)
print("cut-off walking distance:", round(half.rho_cutoff_, 4))
print("detour pairs kept:", half.n_detour_pairs_, "of", full.n_detour_pairs_)
print("subspace change:", round(subspace_distance(full.components_, half.components_), 4))
```

### 12.7 pandas DataFrames and named outputs

```python
import pandas as pd
from convexdp import CDP
from convexdp.datasets import make_two_rooms

df = pd.DataFrame(make_two_rooms(500, random_state=0),
                  columns=["x", "y"] + [f"noise{i}" for i in range(8)])

model = CDP().set_output(transform="pandas")
out = model.fit_transform(df)          # a DataFrame with columns cdp0, cdp1
print(out.head(3))
print(model.feature_names_in_[:3])     # ['x' 'y' 'noise0']

loadings = pd.DataFrame(model.components_, columns=df.columns, index=["cdp0", "cdp1"])
print(loadings.round(3).iloc[:, :4])
```

### 12.8 Pipelines and clustering

```python
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from convexdp import CDP
from convexdp.datasets import make_two_rooms

X = make_two_rooms(1000, random_state=0)
pipe = make_pipeline(CDP(n_components=2), KMeans(n_clusters=2, n_init=10, random_state=0))
labels = pipe.fit_predict(X)
print("cluster sizes:", [int((labels == c).sum()) for c in range(2)])
```

### 12.9 Saving and loading a fitted model

```python
import joblib
from convexdp import CDP
from convexdp.datasets import make_two_rooms

X = make_two_rooms(500, random_state=0)
model = CDP().fit(X)
joblib.dump(model, "cdp_model.joblib")

loaded = joblib.load("cdp_model.joblib")
assert (loaded.transform(X) == model.transform(X)).all()
```

`pickle` works too. A saved model includes `graph_` (and `pairs_` if stored).
For a smaller file, save only `components_` and `mean_` and project with
`(X - mean_) @ components_.T`.

### 12.10 Reconstruction and residuals

```python
import numpy as np
from convexdp import CDP
from convexdp.datasets import make_torus

X = make_torus(800, random_state=0)
model = CDP(n_components=3).fit(X)
X_back = model.inverse_transform(model.transform(X))
residual = np.linalg.norm(X - X_back, axis=1)
print("mean distance from the CDP subspace:", residual.mean().round(4))
```

---

## 13. Performance and large data

**How it scales.**

* Neighbour search and candidate pairs: fast (k-d trees).
* Exact walking distances: Dijkstra from every point with a candidate pair,
  roughly `O(n^2 log n)` time. Memory stays bounded (no `n x n` matrix is
  stored), around `O(n * n_neighbors + number of candidate pairs)`.
* Landmark walking distances: `O(n_landmarks * n log n)` time.

**Measured times** on the two-room layout, 10 features, one CPU core:

| n | exact | landmark (100) | landmark vs exact (`subspace_distance`) |
|---|---|---|---|
| 1,000 | 0.2 s | 0.1 s | (not measured) |
| 5,000 | 5 s | 1 s | 0.002 |
| 20,000 | 130 s | 21 s | 0.001 |

Peak memory at n = 20,000 was about 2 GB, mostly the ~9 million candidate
pairs.

**Speed-up checklist.**

1. `geodesic="landmark"` (the biggest win beyond ~5,000 points).
2. A smaller `tau` (fewer candidate pairs; quadratic effect on memory).
3. `n_neighbors=9` (a sparser graph means faster Dijkstra).
4. Fit on a random subsample, then `transform` the full data: directions
   learned from a few thousand points are usually stable.
5. `n_jobs=-1` for the neighbour searches.

---

## 14. Reproducibility

* `geodesic="exact"` is deterministic: the same data give the same
  `components_`, including signs.
* With `geodesic="landmark"`, set `random_state` to an integer for identical
  results.
* The dataset generators are deterministic for a given `random_state`.
* Results can differ in the last few decimal places across NumPy/SciPy
  versions or CPUs (floating-point round-off), not in substance.
* Record `convexdp.__version__` with your results.

---

## 15. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `UnidentifiedProjectionError ... zero_operator` | No detours at this scale. | Increase `tau`; lower `n_neighbors`; confirm the data have obstacles. |
| `... rank_below_q` | Too many components requested. | Lower `n_components`. |
| `... unseparated` | Tied eigenvalues (symmetry). | Change `n_components`, or `on_unidentified="warn"`. |
| `DisconnectedGraphWarning` | Graph split into pieces (clusters, sparse areas, too-small `n_neighbors`). | Increase `n_neighbors`; or `on_disconnected="ignore"` if the clusters are real. |
| `ValueError: n_components=... must be <= n_features` | More components than columns. | Lower `n_components`. |
| `ValueError: Input X contains NaN` | Missing values. | Impute or drop them first. |
| `ValueError: X has N features, but CDP is expecting M` | `transform` data has different columns. | Use the same columns, in the same order, as in `fit`. |
| `NotFittedError` | `transform` before `fit`. | Call `fit` first. |
| Projection looks like plain noise | Feature scaling inflated noise columns (e.g. `StandardScaler` on mostly-noise data), or obstacles larger than `tau`. | Don't standardise noise-dominated data; try a larger `tau`. |
| All projected values NaN | `on_unidentified="nan"` and the fit was not identified. | Check `identification_`. |
| Very slow fit | Exact mode on many points. | See [section 13](#13-performance-and-large-data). |
| Out of memory | Too many candidate pairs (large `tau` on large `n`). | Smaller `tau`, subsample, or landmark mode. |
| Different signs than a colleague's | Older version or a modified copy. | In `convexdp` the signs are fixed (largest loading positive); compare with `subspace_distance`. |
| CLI: `could not convert string ... to float64` | Header line or a text column in the input. | Add `--skip-header`; remove non-numeric columns (IDs, labels). |
| `pip install convexdp` installs an old version | Cached or pinned version. | `pip install --upgrade --no-cache-dir convexdp`. |

---

## 16. FAQ

**Is CDP a replacement for PCA?**
No. PCA keeps variance; CDP keeps detour structure. They often agree when the
obstacles lie in the high-variance directions, and differ when they do not
(example 12.2). Running both and comparing them with `evaluate_projection` and
`subspace_distance` is a good habit.

**Can I project new data?**
Yes. `transform(X_new)` applies the learned linear map. New points don't
change the directions; refit to include them.

**Should I scale my features?**
If features have different units and are all meaningful, put them on
comparable scales first. Do not blindly standardise when many columns are
pure noise (standardising inflates the noise). CDP itself is invariant to one
overall scale factor and to shifts.

**What does `explained_detour_ratio_` tell me?**
The share of total detour signal each direction captures. If the first two
directions together capture most of it, a 2-D plot shows most of the obstacle
structure.

**How many components should I keep?**
Look at `all_eigenvalues_`: keep directions before a clear drop (a large
eigengap). For plotting, 2 or 3.

**Why is the answer "not identified" on my data?**
See [section 8.1](#81-identification-statuses). Most often the data have no
detours at the chosen `tau`.

**Does `y` (labels) do anything?**
No. CDP is unsupervised; `y` is accepted only for pipeline compatibility.

**Does it work with sparse matrices, categorical data or missing values?**
No. Provide a dense numeric array without missing values.

**Is it multithreaded?**
Neighbour searches use `n_jobs`; shortest paths are single-threaded.

**How do I cite it?**
See [section 19](#19-licence-and-citation).

**Where is the source code?**
`lib/convexdp/` in the
[repository](https://github.com/PPonetwothree/Convexity-Driven-Projection-repo).
`help(convexdp.CDP)` in Python shows the docstrings.

---

## 17. Relation to the paper's study code

The repository also contains the frozen reproduction code of the CDP study
(`src/cdp/`, `experiments/`, `config/`). It is not part of the PyPI package
and is unchanged.

`convexdp` is a separate, general-purpose implementation. Called with
`CDP(tau=0.1, tau_scale="absolute")` on the study's data, its exact operator
matches the study code's `exact_cdp` (and its truncated-pair and sparse-graph
variants) to floating-point round-off; `tests/test_library.py` checks this.

Differences by design:

| | Study code | convexdp |
|---|---|---|
| `tau` | absolute, fixed at 0.1 in `protocol.json` | any value, diameter-relative by default |
| Unidentified answer | NaN outputs | raises an error by default (`"nan"` available) |
| `transform` | `X @ V` | `(X - mean_) @ V` (centred, like PCA) |
| Eigenvector signs | arbitrary | fixed (largest loading positive) |
| Landmark mode | does not zero direct graph edges | zeroes them (their walking distance is known exactly) |
| Memory | full `n x n` distance matrix | bounded blocks, candidate pairs only |

---

## 18. Releasing a new version (maintainers)

Releases are published to PyPI automatically by the GitHub Actions workflow
`.github/workflows/publish.yml`, using PyPI **trusted publishing** (no API
token is stored anywhere).

1. Make and merge your changes into `main`. The `library` workflow runs the
   tests on Ubuntu and Windows with Python 3.10, 3.12 and 3.13.
2. Bump the version in `lib/convexdp/__init__.py`, e.g.
   `__version__ = "0.1.3"`, add an entry to `CHANGELOG.md`, and merge that
   too. PyPI never accepts the same version twice.
3. On GitHub, open **Releases → Draft a new release**, create the tag
   `v0.1.3` on `main`, and click **Publish release**. (Alternatively: **Actions
   → publish → Run workflow** on `main`.)
4. The workflow builds the package, runs `twine check`, smoke-tests the wheel
   and uploads it. Check [pypi.org/project/convexdp](https://pypi.org/project/convexdp/)
   a couple of minutes later.

One-time setup (already done for this repository): on pypi.org, the
`convexdp` project has a trusted publisher with owner `PPonetwothree`,
repository `Convexity-Driven-Projection-repo`, workflow `publish.yml` and
environment `pypi`.

**Provenance.** Every release is published with PEP 740 attestations signed by
Sigstore, so anyone can verify that the files on PyPI were built by this
repository's workflow (PyPI shows this under "Provenance" on each file's
page). Signing depends on Sigstore's Rekor service; the workflow retries up to
three times (waiting 2 and then 5 minutes) to ride out short outages, and a
failed attempt uploads nothing. If Sigstore is down for longer, either re-run
the failed job later or, as a last resort, use **Actions → publish → Run
workflow** with "provenance" unticked to publish without attestations.

Build and check locally:

```bash
pip install build twine
python -m build
python -m twine check --strict dist/*
```

---

## 19. Licence and citation

`convexdp` is released under the **BSD 3-Clause License**
(`lib/convexdp/LICENSE`, included in every installed copy). Copyright (c) 2026
Suman Sanyal, Adlino Vital Afonso, Soumya Chanda and Yash Gautam, and Aadi
Singh.

**Maintainer:** Aadi Singh (aadisingh263702@gmail.com). Please report bugs and
questions as [GitHub issues](https://github.com/PPonetwothree/Convexity-Driven-Projection-repo/issues).

The rest of the repository (the paper's study code) is licensed under the
Apache License 2.0; see `LICENSE`, `NOTICE` and `LICENSE_STATUS.md`.

If you use CDP in published work, please cite the accompanying manuscript:

> Sanyal, S., Vital Afonso, A., Chanda, S. and Gautam, Y. (2026).
> *Population Subspace Recovery and Controlled Approximation for
> Convexity-Driven Projection.* Unpublished manuscript.

Machine-readable citation metadata is in `CITATION.cff`.
