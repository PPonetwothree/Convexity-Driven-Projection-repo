# convexdp usage manual

`convexdp` implements **Convexity-Driven Projection (CDP)**, a way to squeeze
many-column data down to a few columns (usually 2, for plotting) while keeping
the "walls" and "holes" in the data visible.

PCA keeps the directions where the data spread out most. CDP keeps the
directions where two points look close in a straight line but are far apart
if you have to walk around an obstacle. Use it when your data have gaps,
holes, rooms or obstacles that you want the projection to show.

---

## 1. Install

You need Python 3.10 or newer.

```bash
# From GitHub (works today)
pip install "git+https://github.com/PPonetwothree/Convexity-Driven-Projection-repo"

# From PyPI (once it is published)
pip install convexdp
```

Check that it worked:

```bash
python -c "import convexdp; print(convexdp.__version__)"
```

---

## 2. Quick start

```python
from convexdp import CDP
from convexdp.datasets import make_two_rooms

# Example data: 1000 points in two rooms joined by a door,
# hidden among 10 columns (2 real + 8 noise).
X = make_two_rooms(1000, random_state=0)

model = CDP(n_components=2)    # keep 2 directions
Y = model.fit_transform(X)     # Y has shape (1000, 2)
```

Plot it (needs `matplotlib`):

```python
import matplotlib.pyplot as plt
plt.scatter(Y[:, 0], Y[:, 1], s=4)
plt.title("CDP projection")
plt.show()
```

`X` can be any 2-D NumPy array or pandas DataFrame of numbers: one row per
point, one column per feature.

### Re-using a fitted model

```python
model = CDP().fit(X_train)       # learn directions once
Y_new = model.transform(X_new)   # apply them to new data
```

### One-liner

```python
from convexdp import cdp_project
Y = cdp_project(X, n_components=2)
```

---

## 3. Settings you may want to change

All settings are passed to `CDP(...)`. The defaults work for most data.

| Setting | Default | When to change it |
|---|---|---|
| `n_components` | `2` | How many output columns you want. |
| `n_neighbors` | `15` | Raise it if you get a "disconnected graph" warning. Lower it (e.g. `9`) for speed. |
| `tau` | `0.1` | Size of "close" as a fraction of the data's width. Raise it (e.g. `0.2`) if CDP finds no detours. |
| `tau_scale` | `"diameter"` | Set to `"absolute"` to give `tau` in your data's own units. |
| `geodesic` | `"exact"` | Use `"landmark"` for big data (more than ~5,000 points). It is much faster and nearly as accurate. |
| `n_landmarks` | `100` | More landmarks = more accurate, slower. |
| `truncation_quantile` | `None` | Set e.g. `0.5` to ignore the longest detours (can reduce the effect of odd shortcuts). |
| `reliability` | `None` | `"density"` or `"mutual"` down-weight noisy or isolated points. |
| `on_unidentified` | `"raise"` | What happens when no clear answer exists (see section 7). |
| `random_state` | `None` | Set a number to make landmark results repeatable. |

Example for a large data set:

```python
model = CDP(n_components=2, geodesic="landmark", random_state=0)
```

---

## 4. Looking at the result

After `fit`, the model has these useful attributes:

```python
model = CDP(n_components=2).fit(X)

model.components_              # the directions, shape (n_components, n_features)
model.explained_detour_ratio_  # share of the detour signal each direction keeps
model.eigengap_                # bigger = more clear-cut answer
model.identification_          # "identified" when the answer is unique
model.n_detour_pairs_          # how many detour pairs were found
```

To see which original columns matter most for the first direction:

```python
import numpy as np
order = np.argsort(-np.abs(model.components_[0]))
print("Most important columns:", order[:5])
```

To inspect the individual detour pairs:

```python
model = CDP(store_pairs=True).fit(X)
pairs = model.pairs_.admissible()
print(len(pairs), "pairs; largest detour ratio:", pairs.detour_ratio.max())
```

---

## 5. Measuring how good a projection is

`evaluate_projection` scores any 2-D (or k-D) embedding, from CDP, PCA, UMAP
or anything else, so you can compare them:

```python
from sklearn.decomposition import PCA
from convexdp import evaluate_projection

Y_cdp = CDP().fit_transform(X)
Y_pca = PCA(2).fit_transform(X)

print("CDP", evaluate_projection(X, Y_cdp, random_state=0))
print("PCA", evaluate_projection(X, Y_pca, random_state=0))
```

| Score | Meaning | Better is |
|---|---|---|
| `shortcut_rate` | Share of detour pairs squashed together | lower |
| `detour_error` | Distortion of detour-pair distances | lower |
| `graph_stress` | Distortion of all walking distances | lower |
| `trustworthiness` | Are close points in the plot really close? | higher (max 1) |

To compare two sets of directions (e.g. from two runs):

```python
from convexdp import subspace_distance
subspace_distance(model_a.components_, model_b.components_)  # 0 = same, 1 = unrelated
```

---

## 6. Example datasets

Six shapes with holes or obstacles, each returning a NumPy array:

```python
from convexdp.datasets import (
    make_annulus, make_u_shape, make_two_rooms,
    make_punctured_swiss_roll, make_torus, make_warehouse,
)

X = make_warehouse(1000, n_features=10, noise=0.01, random_state=0)
X, shape = make_annulus(800, random_state=1, return_shape=True)  # also the clean 2-D shape
```

---

## 7. When things go wrong

| Message | What it means | What to try |
|---|---|---|
| `UnidentifiedProjectionError` ... `zero_operator` | No detours found: the data look like one solid blob at this scale. | Raise `tau` (e.g. `0.2`). Check the data really have holes or walls. |
| `UnidentifiedProjectionError` ... `rank_below_q` | Fewer useful directions than `n_components`. | Lower `n_components`. |
| `UnidentifiedProjectionError` ... `unseparated` | Two directions are exactly tied, so the answer isn't unique. | Lower `n_components`, or accept an arbitrary choice with `on_unidentified="warn"`. |
| `DisconnectedGraphWarning` | The points split into separate islands. | Raise `n_neighbors`. |
| Very slow fit | Exact distances on many points. | `geodesic="landmark"`, or `n_neighbors=9`. |

To get a result with a warning instead of an error:

```python
import warnings
from convexdp import CDP, UnidentifiedProjectionError

try:
    Y = CDP().fit_transform(X)
except UnidentifiedProjectionError as err:
    print("CDP could not decide:", err.status)
    Y = CDP(on_unidentified="warn").fit_transform(X)
```

**Tip:** don't standardise every column (e.g. `StandardScaler`) if some columns
are pure noise. It blows the noise up to the same size as the real signal and
can hide the obstacles.

---

## 8. Using it with scikit-learn

`CDP` behaves like any scikit-learn transformer:

```python
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans

pipe = make_pipeline(CDP(n_components=2), KMeans(3, n_init=10))
labels = pipe.fit_predict(X)
```

---

## 9. Command line

Installing also adds a `convexdp` command, for use without writing Python:

```bash
# CSV in, CSV out (first line of input is a header)
convexdp points.csv --skip-header -o projected.csv

# Tab-separated, 3 components, fast mode, also save the directions
convexdp points.tsv -d '\t' -k 3 --geodesic landmark --random-state 0 \
    -o projected.tsv --components directions.tsv

# All options
convexdp --help
```

The output has columns `cdp0, cdp1, ...`. A summary line (number of detour
pairs, eigengap, status) is printed to the terminal.

---

## 10. Where to learn more

* `docs/library.md`: how the method works, every attribute, speed figures.
* `help(convexdp.CDP)` in Python: the full parameter reference.

`convexdp` is released under the BSD 3-Clause License.
