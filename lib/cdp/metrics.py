"""Diagnostics for comparing projections and subspaces."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from numpy.typing import ArrayLike
from sklearn.manifold import trustworthiness
from sklearn.utils import check_random_state

from . import _graph
from ._core import detour_coefficients

__all__ = ["evaluate_projection", "subspace_distance"]


def subspace_distance(A: ArrayLike, B: ArrayLike) -> float:
    """Sin-theta distance between the subspaces spanned by the rows of A and B.

    Both inputs have shape ``(q, n_features)`` (for example two
    ``CDP.components_``). Returns a value in ``[0, 1]``: 0 for the same
    subspace and 1 when some direction of one is orthogonal to the other.
    Signs and rotations within the subspace are ignored.
    """
    a: np.ndarray = np.atleast_2d(np.asarray(A, dtype=float))
    b: np.ndarray = np.atleast_2d(np.asarray(B, dtype=float))
    if a.shape != b.shape:
        raise ValueError(f"Shapes differ: {a.shape} vs {b.shape}.")
    Qa = np.linalg.qr(a.T)[0]
    Qb = np.linalg.qr(b.T)[0]
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - np.clip(s.min(), 0.0, 1.0) ** 2)))


def _relative_error(g: np.ndarray, e: np.ndarray) -> float:
    if len(g) == 0 or np.max(g) <= 0 or np.max(e) <= 0:
        return float("nan")
    g, e = g / np.max(g), e / np.max(e)
    return float(np.linalg.norm(e - g) / (np.linalg.norm(g) + 1e-12))


def evaluate_projection(
    X: ArrayLike,
    Y: ArrayLike,
    *,
    n_neighbors: int = 15,
    tau: float = 0.1,
    tau_scale: str = "diameter",
    n_pairs: int = 20000,
    shortcut_threshold: float = 0.05,
    random_state: Any = None,
) -> Dict[str, float]:
    """Score how well an embedding ``Y`` of ``X`` respects detours.

    Works for any embedding (CDP, PCA, UMAP, ...). Random pairs of points are
    sampled; graph distances in ``X`` are computed on a k-NN graph.

    Returns
    -------
    dict with keys
        ``shortcut_rate``: fraction of detour pairs whose embedded distance is
        at most ``shortcut_threshold`` times their graph distance (lower is
        better; the detour has been collapsed). ``detour_error``: relative
        error between max-normalised graph and embedded distances over detour
        pairs. ``graph_stress``: the same over all connected pairs.
        ``trustworthiness``: scikit-learn's neighbourhood trustworthiness.
        ``n_detour_pairs``: detour pairs among the sampled ones.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    n = X.shape[0]
    if Y.shape[0] != n:
        raise ValueError("X and Y must have the same number of rows.")
    if n < 3:
        raise ValueError("Need at least 3 samples.")
    rs = check_random_state(random_state)
    idx, dist = _graph.knn_indices(X, n_neighbors)
    G = _graph.knn_graph(idx, dist)
    diam_x = _graph.diameter(X)
    tau_abs = tau * diam_x if tau_scale == "diameter" else tau

    a = rs.randint(0, n, n_pairs)
    b = rs.randint(0, n - 1, n_pairs)
    b += b >= a
    i, j = np.minimum(a, b), np.maximum(a, b)
    delta = np.linalg.norm(X[i] - X[j], axis=1)
    rho = _graph.exact_pair_distances(G, i, j)
    c = detour_coefficients(delta, rho, tau_abs, _graph.is_edge(G, i, j))
    detour = c > 0
    valid = np.isfinite(rho) & (rho > 0) & (delta > 0)

    Yc = Y - Y.mean(axis=0)
    diam_y = _graph.diameter(Yc)
    e = np.linalg.norm(Yc[i] - Yc[j], axis=1) / (diam_y if diam_y > 1e-12 else 1.0)
    rho_n = rho / (diam_x if diam_x > 0 else 1.0)
    k = max(1, min(n_neighbors, (n - 1) // 2))
    return {
        "shortcut_rate": float(np.mean(e[detour] / rho_n[detour] <= shortcut_threshold))
        if detour.any()
        else float("nan"),
        "detour_error": _relative_error(rho_n[detour], e[detour]),
        "graph_stress": _relative_error(rho_n[valid], e[valid]),
        "trustworthiness": float(trustworthiness(X, Y, n_neighbors=k)),
        "n_detour_pairs": int(detour.sum()),
    }
