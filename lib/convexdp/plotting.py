"""Plots for CDP results (needs matplotlib: ``pip install convexdp[plot]``).

Every function draws on a given ``ax`` (or a new figure) and returns the
matplotlib ``Axes`` (or an array of them), so plots can be styled further or
saved with ``ax.figure.savefig(...)``.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "plot_comparison",
    "plot_detours",
    "plot_loadings",
    "plot_projection",
    "plot_scree",
    "plot_stability",
    "plot_sweep",
    "strongest_pairs",
]

POINT_COLOR = "#257de0"
DETOUR_COLOR = "#f47230"
MUTED = "#8a8a8a"


def _plt() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting needs matplotlib: pip install 'convexdp[plot]' (or pip install matplotlib)."
        ) from exc
    return plt


def _axes(ax: Any, figsize: tuple = (5.0, 4.0)) -> Any:
    if ax is not None:
        return ax
    return _plt().subplots(figsize=figsize)[1]


def _tidy(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def strongest_pairs(model: Any, X: Optional[ArrayLike] = None, n_pairs: int = 30) -> Any:
    """The ``n_pairs`` detour pairs with the largest weights.

    Uses ``model.pairs_`` when the model was fitted with ``store_pairs=True``;
    otherwise refits a copy on ``X`` (which must be the training data) with
    ``store_pairs=True``. Returns a :class:`~convexdp.DetourPairs`, strongest
    first.
    """
    pairs = getattr(model, "pairs_", None)
    if pairs is None:
        if X is None:
            raise ValueError("Pass the training data X, or fit with store_pairs=True.")
        import warnings

        from sklearn.base import clone

        from .exceptions import CDPWarning

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CDPWarning)
            refit = clone(model).set_params(store_pairs=True, on_unidentified="nan").fit(X)
        pairs = refit.pairs_
    return pairs.strongest(n_pairs)


def plot_projection(
    Y: Any,
    X: Optional[ArrayLike] = None,
    *,
    c: Optional[ArrayLike] = None,
    dims: Sequence[int] = (0, 1),
    show_detours: bool = False,
    n_pairs: int = 30,
    ax: Any = None,
    **scatter_kwargs: Any,
) -> Any:
    """Scatter plot of a 2-D projection.

    ``Y`` is either an embedding of shape (n_samples, >=2) or a fitted CDP
    model, in which case ``X`` is projected with it. ``c`` colours the points
    (labels or values). ``show_detours=True`` (model and training ``X``
    needed) also draws the ``n_pairs`` strongest detour pairs, as in
    :func:`plot_detours`.
    """
    model = None
    if hasattr(Y, "transform") and not isinstance(Y, np.ndarray):
        model = Y
        if X is None:
            raise ValueError("Pass X when giving a fitted model.")
        E = np.asarray(model.transform(X), dtype=float)
    else:
        E = np.asarray(Y, dtype=float)
    if E.ndim != 2 or E.shape[1] < 2:
        raise ValueError("The projection needs at least 2 columns to plot.")
    ax = _axes(ax)
    a, b = dims
    kw: dict = {"s": 8, "linewidths": 0, "alpha": 0.8}
    if c is None:
        kw["color"] = POINT_COLOR
    kw.update(scatter_kwargs)
    sc = ax.scatter(E[:, a], E[:, b], c=c, **kw)
    if c is not None and np.issubdtype(np.asarray(c).dtype, np.floating):
        ax.figure.colorbar(sc, ax=ax, shrink=0.8)
    if show_detours:
        if model is None:
            raise ValueError("show_detours needs a fitted model, not an embedding.")
        _draw_pairs(ax, E[:, [a, b]], strongest_pairs(model, X, n_pairs))
    names = list(model.get_feature_names_out()) if model is not None else None
    ax.set_xlabel(names[a] if names else f"component {a}")
    ax.set_ylabel(names[b] if names else f"component {b}")
    _tidy(ax)
    return ax


def _draw_pairs(ax: Any, P: NDArray[np.float64], pairs: Any) -> None:
    from matplotlib.collections import LineCollection

    if len(pairs) == 0:
        return
    segs = np.stack([P[pairs.i], P[pairs.j]], axis=1)
    w = pairs.weight / max(float(pairs.weight.max()), 1e-12)
    lc = LineCollection(list(segs), colors=DETOUR_COLOR, linewidths=0.6 + 1.4 * w, alpha=0.85, zorder=3)
    ax.add_collection(lc)
    ax.scatter(P[np.r_[pairs.i, pairs.j], 0], P[np.r_[pairs.i, pairs.j], 1], s=14,
               color=DETOUR_COLOR, edgecolors="white", linewidths=0.6, zorder=4)


def plot_detours(
    model: Any,
    X: ArrayLike,
    *,
    n_pairs: int = 30,
    space: str = "projection",
    dims: Sequence[int] = (0, 1),
    ax: Any = None,
) -> Any:
    """Draw the strongest detour pairs as line segments over the data.

    Each segment joins two points that are close in a straight line but far
    apart through the data; thicker lines carry more weight. ``space`` is
    ``"projection"`` (the CDP plane) or ``"input"`` (columns ``dims`` of
    ``X``, useful when the first features are spatial coordinates).
    """
    A = np.asarray(X, dtype=float)
    if space == "projection":
        P = np.asarray(model.transform(X), dtype=float)
        labels = list(model.get_feature_names_out())
    elif space == "input":
        P = A
        names = getattr(model, "feature_names_in_", None)
        labels = list(names) if names is not None else [f"x{f}" for f in range(A.shape[1])]
    else:
        raise ValueError(f"space must be 'projection' or 'input', got {space!r}.")
    a, b = dims
    ax = _axes(ax)
    ax.scatter(P[:, a], P[:, b], s=6, color=MUTED, alpha=0.35, linewidths=0)
    _draw_pairs(ax, P[:, [a, b]], strongest_pairs(model, X, n_pairs))
    ax.set_xlabel(labels[a])
    ax.set_ylabel(labels[b])
    ax.set_title(f"{n_pairs} strongest detour pairs", fontsize=10, loc="left")
    _tidy(ax)
    return ax


def plot_scree(model: Any, *, max_components: Optional[int] = None, ax: Any = None) -> Any:
    """Bar chart of each direction's share of the detour signal.

    Bars are ``all_eigenvalues_ / trace``; the line is the running total.
    Kept directions are drawn in colour, the rest in grey. A clear drop
    between two bars is a natural place to cut ``n_components``.
    """
    lam = np.clip(np.asarray(model.all_eigenvalues_, dtype=float), 0.0, None)
    total = lam.sum()
    share = lam / total if total > 0 else np.zeros_like(lam)
    m = len(share) if max_components is None else min(max_components, len(share))
    share = share[:m]
    q = int(getattr(model, "n_components_", len(getattr(model, "eigenvalues_", []))))
    x = np.arange(1, m + 1)
    ax = _axes(ax)
    colors = [POINT_COLOR if k <= q else "#c9c9c9" for k in x]
    ax.bar(x, share, color=colors, width=0.7)
    ax.plot(x, np.cumsum(share), color="#3a3a3a", linewidth=2, marker="o", markersize=4, label="running total")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xlabel("direction")
    ax.set_ylabel("share of detour signal")
    ax.legend(frameon=False, loc="center right")
    _tidy(ax)
    return ax


def plot_loadings(model: Any, *, max_features: Optional[int] = 30, ax: Any = None) -> Any:
    """Heat map of ``components_`` (features by directions).

    Red and blue show the sign of each loading, white is zero. Features are
    sorted by :attr:`~convexdp.CDP.feature_importances_`; only the top
    ``max_features`` are shown.
    """
    V = np.asarray(model.components_, dtype=float).T
    names = getattr(model, "feature_names_in_", None)
    labels = np.array(list(names) if names is not None else [f"x{f}" for f in range(V.shape[0])])
    imp = np.asarray(model.feature_importances_)
    order = np.argsort(-np.nan_to_num(imp, nan=0.0), kind="stable")
    if max_features is not None:
        order = order[:max_features]
    V, labels = V[order], labels[order]
    ax = _axes(ax, figsize=(1.6 + 0.9 * V.shape[1], 1.0 + 0.28 * V.shape[0]))
    lim = max(float(np.nanmax(np.abs(V))), 1e-12)
    im = ax.imshow(V, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticks(range(V.shape[1]))
    ax.set_xticklabels(list(model.get_feature_names_out()))
    ax.figure.colorbar(im, ax=ax, shrink=0.8, label="loading")
    return ax


def plot_sweep(result: Any, *, columns: Sequence[str] = ("relative_eigengap", "change_from_previous"), axes: Any = None) -> Any:
    """One small panel per column of a :class:`~convexdp.analysis.SweepResult`."""
    plt = _plt()
    if axes is None:
        _, axes = plt.subplots(1, len(columns), figsize=(4.2 * len(columns), 3.4), squeeze=False)
        axes = axes[0]
    x = result.table["value"]
    ident = np.array([s == "identified" for s in result.table["identification"]])
    for ax, col in zip(np.atleast_1d(axes), columns):
        y = np.asarray(result.table[col], dtype=float)
        ax.plot(x, y, color=POINT_COLOR, linewidth=2, marker="o", markersize=5)
        if (~ident).any():
            xs = np.asarray(x, dtype=float)[~ident]
            ax.scatter(xs, np.zeros(len(xs)), marker="x", color=MUTED, zorder=3, label="not identified")
            ax.legend(frameon=False)
        ax.set_xlabel(result.param)
        ax.set_title(col.replace("_", " "), fontsize=10, loc="left")
        _tidy(ax)
    return axes


def plot_comparison(result: Any, *, c: Optional[ArrayLike] = None, axes: Any = None, **scatter_kwargs: Any) -> Any:
    """Side-by-side scatter plots of a :class:`~convexdp.analysis.MethodComparison`.

    Each panel title shows the method and its detour error.
    """
    plt = _plt()
    names = list(result.embeddings)
    if not names:
        raise ValueError("No embeddings to plot.")
    if axes is None:
        _, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4), squeeze=False)
        axes = axes[0]
    for ax, name in zip(np.atleast_1d(axes), names):
        plot_projection(result.embeddings[name], c=c, ax=ax, **scatter_kwargs)
        err = result.scores[name].get("detour_error", np.nan)
        ax.set_title(f"{name}  (detour error {err:.3f})", fontsize=10, loc="left")
        ax.set_xlabel("")
        ax.set_ylabel("")
    return axes


def plot_stability(result: Any, *, ax: Any = None) -> Any:
    """Histogram of the subspace distances of a :class:`~convexdp.analysis.StabilityResult`."""
    d = result.distances[np.isfinite(result.distances)]
    ax = _axes(ax)
    ax.hist(d, bins=min(20, max(5, len(d) // 2)), color=POINT_COLOR, edgecolor="white")
    ax.set_xlabel("subspace distance to the full-data fit")
    ax.set_ylabel("resamples")
    _tidy(ax)
    return ax
