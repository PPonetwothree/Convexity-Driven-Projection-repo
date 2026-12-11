"""Tools for choosing settings and comparing CDP with other methods.

* :func:`compare_methods` runs CDP, PCA, UMAP, t-SNE (or your own estimators)
  on the same data and scores every embedding the same way.
* :func:`tau_sweep`, :func:`neighbors_sweep` and :func:`parameter_sweep` refit
  CDP over a range of one setting and report how the answer changes.
* :func:`bootstrap_stability` refits on random subsamples and measures how
  far the directions move.
* :func:`detour_scorer` turns :func:`~convexdp.evaluate_projection` into a
  scikit-learn scorer for ``GridSearchCV`` and ``cross_val_score``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import clone
from sklearn.utils import check_random_state

from .estimator import AUTO_TAU_STABILITY, CDP
from .exceptions import CDPWarning, UnidentifiedProjectionError
from .metrics import evaluate_projection, subspace_distance

__all__ = [
    "MethodComparison",
    "StabilityResult",
    "SweepResult",
    "bootstrap_stability",
    "compare_methods",
    "detour_scorer",
    "neighbors_sweep",
    "parameter_sweep",
    "tau_sweep",
]

_LOWER_IS_BETTER = ("shortcut_rate", "detour_error", "graph_stress")
_HIGHER_IS_BETTER = ("trustworthiness",)


def _as_float_array(X: Any) -> NDArray[np.float64]:
    return np.asarray(X, dtype=np.float64)


def _evaluation_input(estimator: Any, X: Any) -> NDArray[np.float64]:
    """``X`` as plain floats, with NaN filled the way a CDP model fills them."""
    A = _as_float_array(X)
    model = estimator
    steps = getattr(estimator, "steps", None)
    if steps:  # a Pipeline: look for a CDP inside
        for _, step in steps:
            if isinstance(step, CDP):
                model = step
                break
    fill = getattr(model, "fill_values_", None)
    if fill is not None and A.ndim == 2 and A.shape[1] == len(fill) and np.isnan(A).any():
        A = A.copy()
        m = np.isnan(A)
        A[m] = np.broadcast_to(fill, A.shape)[m]
    return A


# ----------------------------------------------------------------- scoring
def detour_scorer(metric: str = "detour_error", **evaluate_kwargs: Any) -> Callable[..., float]:
    """A scikit-learn scorer ``scorer(estimator, X, y=None)`` based on detours.

    The scorer projects ``X`` with ``estimator.transform`` and returns one
    entry of :func:`~convexdp.evaluate_projection`. Metrics where lower is
    better (``"detour_error"``, ``"shortcut_rate"``, ``"graph_stress"``) are
    negated, so that larger is always better, as scikit-learn expects;
    ``"trustworthiness"`` is returned as is.

    The evaluation graph uses its own ``n_neighbors`` and ``tau`` (keyword
    arguments, defaults 15 and 0.1 of the diameter), not the estimator's, so
    that every candidate in a grid search is judged by the same yardstick.

    Examples
    --------
    >>> from sklearn.model_selection import GridSearchCV
    >>> search = GridSearchCV(CDP(), {"tau": [0.05, 0.1, 0.2]},
    ...                       scoring=detour_scorer(), cv=3)  # doctest: +SKIP
    """
    if metric not in _LOWER_IS_BETTER + _HIGHER_IS_BETTER:
        raise ValueError(
            f"metric must be one of {_LOWER_IS_BETTER + _HIGHER_IS_BETTER}, got {metric!r}."
        )
    sign = -1.0 if metric in _LOWER_IS_BETTER else 1.0
    kwargs = {"random_state": 0, **evaluate_kwargs}

    def scorer(estimator: Any, X: Any, y: Any = None) -> float:
        Y = estimator.transform(X)
        A = _evaluation_input(estimator, X)
        value = evaluate_projection(A, Y, **kwargs)[metric]
        return sign * float(value)

    scorer.__name__ = f"detour_scorer_{metric}"
    return scorer


# --------------------------------------------------------- comparison
@dataclass
class MethodComparison:
    """Result of :func:`compare_methods`.

    Attributes
    ----------
    scores : dict
        ``{method: {metric: value}}`` from :func:`~convexdp.evaluate_projection`,
        plus ``fit_seconds``.
    embeddings : dict
        ``{method: ndarray of shape (n_samples, n_components)}``.
    errors : dict
        ``{method: message}`` for methods that were skipped or failed.
    """

    scores: Dict[str, Dict[str, float]]
    embeddings: Dict[str, NDArray[np.float64]]
    errors: Dict[str, str] = field(default_factory=dict)

    def to_frame(self) -> Any:
        """Scores as a pandas DataFrame, one row per method."""
        import pandas as pd

        return pd.DataFrame(self.scores).T

    def best(self, metric: str = "detour_error") -> str:
        """Name of the best method for ``metric``."""
        vals = {m: s[metric] for m, s in self.scores.items() if np.isfinite(s[metric])}
        if not vals:
            raise ValueError(f"No method has a finite {metric}.")
        pick = min if metric in _LOWER_IS_BETTER + ("fit_seconds",) else max
        return pick(vals, key=vals.__getitem__)

    def plot(self, c: Any = None, **kwargs: Any) -> Any:
        """Side-by-side scatter plots; see :func:`convexdp.plotting.plot_comparison`."""
        from .plotting import plot_comparison

        return plot_comparison(self, c=c, **kwargs)

    def __repr__(self) -> str:
        cols = ("shortcut_rate", "detour_error", "graph_stress", "trustworthiness", "fit_seconds")
        lines = ["MethodComparison(", "  method      " + "  ".join(f"{c:>15}" for c in cols)]
        for m, s in self.scores.items():
            lines.append(f"  {m:<10}  " + "  ".join(f"{s.get(c, np.nan):>15.4g}" for c in cols))
        for m, e in self.errors.items():
            lines.append(f"  {m:<10}  skipped: {e}")
        return "\n".join(lines + [")"])


def _builtin_method(name: str, n_components: int, random_state: Any, cdp_params: Mapping[str, Any]) -> Any:
    if name == "cdp":
        return CDP(n_components, random_state=random_state, **dict(cdp_params))
    if name == "pca":
        from sklearn.decomposition import PCA

        return PCA(n_components, random_state=random_state)
    if name == "tsne":
        from sklearn.manifold import TSNE

        return TSNE(n_components, random_state=random_state, init="pca")
    if name == "umap":
        try:
            import umap  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("UMAP needs the umap-learn package: pip install convexdp[umap]") from exc
        return umap.UMAP(n_components=n_components, random_state=random_state)
    if name == "isomap":
        from sklearn.manifold import Isomap

        return Isomap(n_components=n_components)
    raise ValueError(f"Unknown method {name!r}; use 'cdp', 'pca', 'umap', 'tsne', 'isomap' or an estimator.")


def compare_methods(
    X: ArrayLike,
    methods: Union[Sequence[str], Mapping[str, Any]] = ("cdp", "pca", "umap", "tsne"),
    *,
    n_components: int = 2,
    cdp_params: Optional[Mapping[str, Any]] = None,
    random_state: Any = 0,
    on_error: str = "warn",
    **evaluate_kwargs: Any,
) -> MethodComparison:
    """Embed ``X`` with several methods and score each one the same way.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    methods : sequence of names or dict of ``{name: estimator}``
        Built-in names: ``"cdp"``, ``"pca"``, ``"umap"`` (needs umap-learn),
        ``"tsne"`` and ``"isomap"``. A dict may mix names (as values) and any
        object with ``fit_transform``.
    n_components : int, default=2
    cdp_params : dict, optional
        Extra keyword arguments for the built-in ``CDP``.
    random_state : int or None, default=0
        Seeds the methods and the pair sampling of the evaluation.
    on_error : {"warn", "raise"}, default="warn"
        ``"warn"`` skips a method that is not installed or fails (recorded in
        ``errors``); ``"raise"`` re-raises.
    **evaluate_kwargs
        Passed to :func:`~convexdp.evaluate_projection` (``n_neighbors``,
        ``tau``, ``n_pairs``, ...).

    Returns
    -------
    MethodComparison
    """
    A = _as_float_array(X)
    if isinstance(methods, Mapping):
        items = list(methods.items())
    else:
        items = [(m, m) for m in methods]
    eval_kwargs = {"random_state": random_state, **evaluate_kwargs}
    scores: Dict[str, Dict[str, float]] = {}
    embeddings: Dict[str, NDArray[np.float64]] = {}
    errors: Dict[str, str] = {}
    for name, spec in items:
        try:
            est = (
                _builtin_method(spec, n_components, random_state, cdp_params or {})
                if isinstance(spec, str)
                else clone(spec)
            )
            t0 = time.perf_counter()
            Y = np.asarray(est.fit_transform(A), dtype=float)
            seconds = time.perf_counter() - t0
            if not np.all(np.isfinite(Y)):
                raise ValueError("the embedding contains NaN or infinite values")
            s = dict(evaluate_projection(A, Y, **eval_kwargs))
            s["fit_seconds"] = seconds
            scores[name] = s
            embeddings[name] = Y
        except Exception as exc:  # noqa: BLE001 - reported per method
            if on_error == "raise":
                raise
            errors[name] = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"compare_methods: skipped {name!r} ({errors[name]})", CDPWarning, stacklevel=2)
    return MethodComparison(scores, embeddings, errors)


# ------------------------------------------------------------- sweeps
@dataclass
class SweepResult:
    """Result of :func:`parameter_sweep` (and the tau / n_neighbors helpers).

    ``table`` holds one list per column with one entry per value tried:
    ``value``, ``identification``, ``n_detour_pairs``, ``eigengap``,
    ``relative_eigengap`` (eigengap divided by the top eigenvalue),
    ``explained_detour_ratio`` (summed over the kept directions),
    ``change_from_previous`` (``subspace_distance`` to the directions of the
    previous value) and, with ``evaluate=True``, the scores of
    :func:`~convexdp.evaluate_projection`.
    """

    param: str
    table: Dict[str, List[Any]]
    components: List[Optional[NDArray[np.float64]]]

    def to_frame(self) -> Any:
        import pandas as pd

        return pd.DataFrame(self.table)

    def best(self, column: Optional[str] = None) -> Any:
        """The recommended value.

        With ``column=None``, the same rule as ``CDP(tau="auto")``: the first
        identified value whose directions move by at most 0.05
        (``subspace_distance``) at the next value, i.e. where the answer has
        settled; if none has settled, the one with the largest relative
        eigengap. With a column name, the value with the best entry in that
        column among identified fits (larger is better, except for the
        lower-is-better evaluation scores).
        """
        ident = np.array([s == "identified" for s in self.table["identification"]])
        if column is None:
            change = np.asarray(self.table["change_from_previous"], dtype=float)
            for t in range(len(change) - 1):
                if ident[t] and change[t + 1] <= AUTO_TAU_STABILITY:
                    return self.table["value"][t]
            column = "relative_eigengap"
        vals = np.asarray(self.table[column], dtype=float)
        ok = ident & np.isfinite(vals)
        if not ok.any():
            raise ValueError("No identified fit with a finite value in this column.")
        if column.removeprefix("score_") in _LOWER_IS_BETTER:
            vals = -vals
        vals = np.where(ok, vals, -np.inf)
        return self.table["value"][int(np.argmax(vals))]

    def plot(self, **kwargs: Any) -> Any:
        """Plot the sweep; see :func:`convexdp.plotting.plot_sweep`."""
        from .plotting import plot_sweep

        return plot_sweep(self, **kwargs)


def parameter_sweep(
    X: ArrayLike,
    param: str,
    values: Iterable[Any],
    *,
    estimator: Optional[CDP] = None,
    evaluate: bool = False,
    evaluate_kwargs: Optional[Mapping[str, Any]] = None,
) -> SweepResult:
    """Refit CDP once per value of one parameter and tabulate the results.

    Fits that are not identified are recorded (with NaN directions) rather
    than raising. ``estimator`` sets the other parameters (default ``CDP()``).
    """
    base = CDP() if estimator is None else estimator
    A = _as_float_array(X)
    cols = [
        "value",
        "identification",
        "n_detour_pairs",
        "eigengap",
        "relative_eigengap",
        "explained_detour_ratio",
        "change_from_previous",
    ]
    table: Dict[str, List[Any]] = {c: [] for c in cols}
    comps: List[Optional[NDArray[np.float64]]] = []
    prev: Optional[NDArray[np.float64]] = None
    for v in values:
        model = clone(base).set_params(**{param: v, "on_unidentified": "nan"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CDPWarning)
            model.fit(A)
        V = model.components_
        ok = model.identification_ == "identified" and np.all(np.isfinite(V))
        lam = model.all_eigenvalues_
        top = float(lam[0]) if len(lam) and lam[0] > 0 else np.nan
        table["value"].append(v)
        table["identification"].append(model.identification_)
        table["n_detour_pairs"].append(model.n_detour_pairs_)
        table["eigengap"].append(float(model.eigengap_))
        table["relative_eigengap"].append(float(model.eigengap_) / top if np.isfinite(top) else np.nan)
        table["explained_detour_ratio"].append(float(np.sum(model.explained_detour_ratio_)))
        change = (
            subspace_distance(prev, V)
            if ok and prev is not None and prev.shape == V.shape
            else np.nan
        )
        table["change_from_previous"].append(change)
        if evaluate:
            if ok:
                s = evaluate_projection(A, model.transform(A), **{"random_state": 0, **dict(evaluate_kwargs or {})})
            else:
                s = dict.fromkeys(_LOWER_IS_BETTER + _HIGHER_IS_BETTER + ("n_detour_pairs",), np.nan)
            for k, val in s.items():
                table.setdefault(f"score_{k}", []).append(val)
        comps.append(V.copy() if ok else None)
        prev = V.copy() if ok else None
    return SweepResult(param, table, comps)


def tau_sweep(
    X: ArrayLike,
    taus: Iterable[float] = (0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3),
    **kwargs: Any,
) -> SweepResult:
    """:func:`parameter_sweep` over ``tau`` (diameter fractions by default)."""
    return parameter_sweep(X, "tau", taus, **kwargs)


def neighbors_sweep(
    X: ArrayLike,
    n_neighbors: Iterable[int] = (5, 8, 10, 15, 20, 30),
    **kwargs: Any,
) -> SweepResult:
    """:func:`parameter_sweep` over ``n_neighbors``."""
    return parameter_sweep(X, "n_neighbors", n_neighbors, **kwargs)


# ---------------------------------------------------------- stability
@dataclass
class StabilityResult:
    """Result of :func:`bootstrap_stability`.

    Attributes
    ----------
    reference : ndarray of shape (n_components, n_features)
        Directions fitted on all of ``X``.
    distances : ndarray of shape (n_resamples,)
        ``subspace_distance`` between each refit and ``reference`` (NaN for
        unidentified refits). 0 = same subspace, 1 = some direction lost.
    axis_angles : ndarray of shape (n_resamples, n_components)
        Angle in degrees between each reference axis and the same-numbered
        refitted axis (sign ignored). Large angles with small ``distances``
        mean that axes swap or rotate inside a stable subspace.
    n_unidentified : int
        Refits that could not identify the subspace.
    """

    reference: NDArray[np.float64]
    distances: NDArray[np.float64]
    axis_angles: NDArray[np.float64]
    n_unidentified: int

    def summary(self) -> Dict[str, float]:
        d = self.distances[np.isfinite(self.distances)]
        if len(d) == 0:
            return {"median": np.nan, "q90": np.nan, "max": np.nan, "unidentified_share": 1.0}
        return {
            "median": float(np.median(d)),
            "q90": float(np.quantile(d, 0.9)),
            "max": float(d.max()),
            "unidentified_share": self.n_unidentified / len(self.distances),
        }

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"StabilityResult(n_resamples={len(self.distances)}, median_distance={s['median']:.3g}, "
            f"q90={s['q90']:.3g}, max={s['max']:.3g}, unidentified={self.n_unidentified})"
        )


def bootstrap_stability(
    X: ArrayLike,
    estimator: Optional[CDP] = None,
    *,
    n_resamples: int = 20,
    sample_fraction: float = 0.8,
    replace: bool = False,
    random_state: Any = None,
) -> StabilityResult:
    """Refit on random subsamples and measure how much the directions move.

    By default each refit uses a random 80 % of the points drawn *without*
    replacement (subsampling). Classical bootstrap resamples
    (``replace=True, sample_fraction=1``) are allowed, but repeated points
    become zero-length graph edges and make the graph denser than the data,
    so subsampling is the safer default for a graph-based method.
    """
    if not 0 < sample_fraction <= 1:
        raise ValueError(f"sample_fraction must lie in (0, 1], got {sample_fraction!r}.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1.")
    A = _as_float_array(X)
    base = CDP() if estimator is None else estimator
    rs = check_random_state(random_state)
    ref_model = clone(base).fit(A)
    ref = ref_model.components_
    q = ref.shape[0]
    m = max(2, int(round(sample_fraction * len(A))))
    dists = np.full(n_resamples, np.nan)
    angles = np.full((n_resamples, q), np.nan)
    bad = 0
    for r in range(n_resamples):
        idx = rs.choice(len(A), m, replace=replace)
        model = clone(base).set_params(on_unidentified="nan")
        if "n_components" in model.get_params():
            model.set_params(n_components=ref_model.n_components_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CDPWarning)
            try:
                model.fit(A[idx])
            except UnidentifiedProjectionError:  # pragma: no cover - "nan" mode
                bad += 1
                continue
        V = model.components_
        if model.identification_ != "identified" or not np.all(np.isfinite(V)):
            bad += 1
            continue
        dists[r] = subspace_distance(ref, V)
        cos = np.clip(np.abs(np.sum(ref * V, axis=1)), 0.0, 1.0)
        angles[r] = np.degrees(np.arccos(cos))
    return StabilityResult(ref, dists, angles, bad)
