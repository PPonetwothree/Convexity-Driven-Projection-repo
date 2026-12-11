"""Scikit-learn compatible Convexity-Driven Projection estimator."""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassNamePrefixFeaturesOutMixin, TransformerMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

try:  # scikit-learn >= 1.6
    from sklearn.utils.validation import validate_data
except ImportError:  # pragma: no cover - older scikit-learn

    def validate_data(estimator, X, **kwargs):  # type: ignore[no-redef]
        return estimator._validate_data(X, **kwargs)

from . import _graph
from ._core import (
    DetourPairs,
    accumulate_operator,
    density_reliability,
    detour_coefficients,
    mutual_reliability,
    Spectrum,
    spectrum,
)
from .metrics import subspace_distance
from .exceptions import (
    DisconnectedGraphWarning,
    UnidentifiedProjectionError,
    UnidentifiedProjectionWarning,
)

__all__ = ["CDP", "cdp_project"]

_STATUS_TEXT = {
    "zero_operator": "no pair of points within tau has a measurable detour, so the "
    "detour operator is zero",
    "rank_below_q": "the detour operator has fewer than n_components non-zero eigenvalues",
    "unseparated": "the eigengap after the last requested component is numerically zero, "
    "so the leading subspace is not unique",
}


#: Default grid of diameter-relative ``tau`` values tried by ``tau="auto"``.
DEFAULT_TAU_GRID = (0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25)
#: ``tau="auto"`` keeps the smallest ``tau`` whose subspace moves by at most
#: this ``subspace_distance`` when ``tau`` grows to the next grid value.
AUTO_TAU_STABILITY = 0.05


def _finite_keyword() -> str:
    import inspect

    from sklearn.utils.validation import check_array

    params = inspect.signature(check_array).parameters
    return "ensure_all_finite" if "ensure_all_finite" in params else "force_all_finite"


_FINITE_KW = _finite_keyword()


def _validate(estimator: Any, X: Any, *, reset: bool, allow_nan: bool) -> NDArray[np.float64]:
    """``validate_data`` that optionally lets NaN through, on any scikit-learn >= 1.2."""
    kwargs: dict = {"dtype": np.float64, "reset": reset}
    if reset:
        kwargs["ensure_min_samples"] = 2
    if allow_nan:
        kwargs[_FINITE_KW] = "allow-nan"
        out = validate_data(estimator, X, **kwargs)
    else:
        out = validate_data(estimator, X, **kwargs)
    return np.asarray(out, dtype=np.float64)


class CDP(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """Convexity-Driven Projection (CDP).

    CDP is a *linear* dimensionality-reduction method. It builds a k-nearest-
    neighbour graph of the data, finds pairs of points that are close in a
    straight line (Euclidean distance at most ``tau``) but far apart along the
    graph (a "detour" around a hole, wall or obstacle), and returns the
    directions along which those detour pairs are separated. Each pair is
    weighted by ``1 - euclidean / geodesic``.

    Parameters
    ----------
    n_components : int or float in (0, 1), default=2
        Number of projection directions to keep. A float keeps the smallest
        number of directions whose ``explained_detour_ratio_`` adds up to at
        least that share of the detour signal (like PCA's
        ``n_components=0.9``); the number chosen is in ``n_components_``.
    n_neighbors : int, default=15
        Neighbours per point in the graph used to estimate geodesic distances.
        Values larger than ``n_samples - 1`` are clipped.
    tau : float or "auto", default=0.1
        Largest Euclidean distance for a pair to count as "close". Interpreted
        according to ``tau_scale``. ``"auto"`` tries every value of
        ``tau_grid`` and keeps the one whose leading subspace is best separated
        (largest eigengap relative to the top eigenvalue); the candidates and
        their scores are in ``tau_path_``.
    tau_scale : {"diameter", "absolute"}, default="diameter"
        ``"diameter"`` multiplies ``tau`` by the diameter of the training data
        (largest pairwise distance), which makes CDP invariant to rescaling the
        data; ``"absolute"`` uses ``tau`` as given, in data units. The study in
        the accompanying paper rescales every data set to unit diameter and
        uses ``tau=0.1``.
    geodesic : {"exact", "landmark"}, default="exact"
        ``"exact"`` runs Dijkstra from every point that has a candidate pair.
        ``"landmark"`` approximates graph distances through ``n_landmarks``
        randomly chosen landmarks, an upper bound that is much faster on large
        data sets.
    n_landmarks : int, default=100
        Number of landmarks when ``geodesic="landmark"``.
    truncation_quantile : float in (0, 1] or None, default=None
        If set, discard detour pairs whose graph distance exceeds this
        quantile of the graph distances of all detour pairs. ``0.5`` is the
        paper's truncated-pair variant.
    reliability : {"density", "mutual"}, array-like of shape (n_samples,) or None, default=None
        Optional robust reweighting. Each pair weight is multiplied by
        ``sqrt(s_i * s_j)`` where ``s`` is a per-point score in ``[0, 1]``.
        ``"density"`` down-weights points in sparse regions; ``"mutual"`` uses
        the fraction of mutual nearest neighbours, which down-weights
        shortcut-prone outliers.
    standardize : bool, default=False
        Divide every feature by its standard deviation before fitting (and in
        :meth:`transform`). Use it when columns have different units. Leave it
        off when many columns are pure noise: standardising inflates them.
        ``components_`` then refer to the standardised features.
    missing : {"raise", "mean", "median"}, default="raise"
        How to treat NaN values. ``"raise"`` rejects them; ``"mean"`` and
        ``"median"`` replace each NaN by that statistic of its column in the
        training data (also in :meth:`transform`).
    tau_grid : sequence of float or None, default=None
        Candidate ``tau`` values for ``tau="auto"``, interpreted according to
        ``tau_scale``. They are sorted (and duplicates dropped) before use. ``None`` uses ``DEFAULT_TAU_GRID`` as fractions of the
        diameter.
    on_unidentified : {"raise", "warn", "nan"}, default="raise"
        What to do when the leading subspace is not uniquely determined (no
        detours, too few non-zero eigenvalues, or a zero eigengap).
        ``"raise"`` raises :class:`~convexdp.UnidentifiedProjectionError`;
        ``"warn"`` emits :class:`~convexdp.UnidentifiedProjectionWarning`
        and keeps the (arbitrary) leading eigenvectors; ``"nan"`` silently
        sets ``components_`` to NaN, as in the paper's study code.
    on_disconnected : {"warn", "raise", "ignore"}, default="warn"
        What to do when the neighbourhood graph is disconnected.
    store_pairs : bool, default=False
        Keep the candidate pairs and their weights in ``pairs_``.
    random_state : int, RandomState instance or None, default=None
        Seeds landmark selection.
    n_jobs : int or None, default=None
        Parallel jobs for the nearest-neighbour searches and, with
        ``geodesic="exact"``, worker processes for the shortest paths
        (``-1`` uses every core). Results do not depend on it.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Projection directions (orthonormal rows), ordered by eigenvalue.
    n_components_ : int
        Number of directions kept (differs from ``n_components`` when that is
        a float).
    eigenvalues_ : ndarray of shape (n_components,)
        Eigenvalues of the detour operator for the kept directions.
    explained_detour_ratio_ : ndarray of shape (n_components,)
        ``eigenvalues_`` divided by the trace of the operator: the share of
        total detour signal captured by each direction.
    all_eigenvalues_ : ndarray of shape (n_features,)
        Every eigenvalue of the operator in decreasing order.
    detour_operator_ : ndarray of shape (n_features, n_features)
        The symmetric positive semi-definite CDP operator ``S``.
    eigengap_ : float
        ``all_eigenvalues_[n_components-1] - all_eigenvalues_[n_components]``.
    identification_ : str
        ``"identified"``, ``"zero_operator"``, ``"rank_below_q"`` or
        ``"unseparated"``.
    tau_ : float
        The absolute distance threshold used.
    tau_path_ : dict or None
        With ``tau="auto"``: arrays ``tau`` (as given), ``tau_absolute``,
        ``n_detour_pairs``, ``relative_eigengap``, ``identified`` and
        ``change_to_next`` (one entry per candidate), and ``selected``, the
        position of the chosen value.
    diameter_ : float or None
        Diameter of the training data (when ``tau_scale="diameter"`` or
        ``tau="auto"``).
    mean_ : ndarray of shape (n_features,)
        Per-feature mean, subtracted in :meth:`transform`.
    scale_ : ndarray of shape (n_features,) or None
        Per-feature standard deviation when ``standardize=True``.
    fill_values_ : ndarray of shape (n_features,) or None
        Replacement value of each column when ``missing`` is not ``"raise"``.
    n_candidate_pairs_ : int
        Pairs with Euclidean distance at most ``tau_``.
    n_detour_pairs_ : int
        Pairs with a positive weight in the operator.
    n_graph_components_ : int
        Connected components of the neighbourhood graph.
    graph_ : scipy.sparse.csr_matrix of shape (n_samples, n_samples)
        Euclidean-weighted symmetric k-NN graph.
    landmarks_ : ndarray or None
        Indices of the landmarks when ``geodesic="landmark"``.
    rho_cutoff_ : float or None
        Graph-distance cut-off when ``truncation_quantile`` is set.
    pairs_ : DetourPairs or None
        Candidate pairs, if ``store_pairs=True``.
    feature_importances_ : ndarray of shape (n_features,)
        Share of the kept detour signal carried by each input feature (sums
        to 1). See the property's docstring.
    loadings_ : ndarray of shape (n_features, n_components)
        ``components_.T`` scaled by ``sqrt(eigenvalues_)``.
    n_features_in_ : int
    feature_names_in_ : ndarray of str, if the input had column names.

    Examples
    --------
    >>> from convexdp import CDP
    >>> from convexdp.datasets import make_annulus
    >>> X = make_annulus(500, random_state=0)
    >>> Y = CDP(n_components=2).fit_transform(X)
    >>> Y.shape
    (500, 2)
    """

    def __init__(
        self,
        n_components: Union[int, float] = 2,
        *,
        n_neighbors: int = 15,
        tau: Union[float, str] = 0.1,
        tau_scale: Literal["diameter", "absolute"] = "diameter",
        geodesic: Literal["exact", "landmark"] = "exact",
        n_landmarks: int = 100,
        truncation_quantile: Optional[float] = None,
        reliability: Union[None, str, ArrayLike] = None,
        standardize: bool = False,
        missing: Literal["raise", "mean", "median"] = "raise",
        tau_grid: Optional[Sequence[float]] = None,
        on_unidentified: Literal["raise", "warn", "nan"] = "raise",
        on_disconnected: Literal["warn", "raise", "ignore"] = "warn",
        store_pairs: bool = False,
        random_state: Any = None,
        n_jobs: Optional[int] = None,
    ) -> None:
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.tau = tau
        self.tau_scale = tau_scale
        self.geodesic = geodesic
        self.n_landmarks = n_landmarks
        self.truncation_quantile = truncation_quantile
        self.reliability = reliability
        self.standardize = standardize
        self.missing = missing
        self.tau_grid = tau_grid
        self.on_unidentified = on_unidentified
        self.on_disconnected = on_disconnected
        self.store_pairs = store_pairs
        self.random_state = random_state
        self.n_jobs = n_jobs

    # ------------------------------------------------------------------ checks
    def _max_components(self, n_samples: int, n_features: int) -> int:
        return n_features

    def _check_params(self, n_samples: int, n_features: int) -> None:
        def choice(name: str, value: Any, options: tuple) -> None:
            if not isinstance(value, str) or value not in options:
                raise ValueError(f"{name} must be one of {options}, got {value!r}.")

        def integer(name: str, value: Any, low: int) -> None:
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        nc = self.n_components
        if isinstance(nc, numbers.Real) and not isinstance(nc, (numbers.Integral, bool)):
            if not 0 < nc < 1:
                raise ValueError(
                    f"A float n_components must lie in (0, 1), got {nc!r}."
                )
        else:
            integer("n_components", nc, 1)
            limit = self._max_components(n_samples, n_features)
            if nc > limit:
                raise ValueError(f"n_components={nc} must be <= n_features={limit}.")
        integer("n_neighbors", self.n_neighbors, 1)
        integer("n_landmarks", self.n_landmarks, 1)
        if isinstance(self.tau, str):
            if self.tau != "auto":
                raise ValueError(f"tau must be a positive number or 'auto', got {self.tau!r}.")
        elif not isinstance(self.tau, numbers.Real) or not np.isfinite(self.tau) or self.tau <= 0:
            raise ValueError(f"tau must be a positive finite number or 'auto', got {self.tau!r}.")
        if self.tau_grid is not None:
            g = np.asarray(self.tau_grid, dtype=float).ravel()
            if g.size == 0 or not np.all(np.isfinite(g)) or np.any(g <= 0):
                raise ValueError("tau_grid must be a non-empty sequence of positive numbers.")
        choice("tau_scale", self.tau_scale, ("diameter", "absolute"))
        choice("geodesic", self.geodesic, ("exact", "landmark"))
        choice("missing", self.missing, ("raise", "mean", "median"))
        choice("on_unidentified", self.on_unidentified, ("raise", "warn", "nan"))
        choice("on_disconnected", self.on_disconnected, ("warn", "raise", "ignore"))
        if not isinstance(self.standardize, (bool, np.bool_)):
            raise ValueError(f"standardize must be True or False, got {self.standardize!r}.")
        q = self.truncation_quantile
        if q is not None and (not isinstance(q, numbers.Real) or not 0 < q <= 1):
            raise ValueError(f"truncation_quantile must lie in (0, 1], got {q!r}.")
        if n_samples < 2:
            raise ValueError(f"CDP needs at least 2 samples, got {n_samples}.")

    def _reliability_scores(self, n: int, idx: Any, dist: Any) -> Optional[NDArray[np.float64]]:
        r = self.reliability
        if r is None:
            return None
        if isinstance(r, str):
            if r == "density":
                return density_reliability(dist)
            if r == "mutual":
                return mutual_reliability(idx)
            raise ValueError(f"reliability must be 'density', 'mutual', an array or None, got {r!r}.")
        s = np.asarray(r, dtype=float)
        if s.shape != (n,) or not np.all(np.isfinite(s)) or np.any((s < 0) | (s > 1)):
            raise ValueError("reliability scores must have shape (n_samples,) and lie in [0, 1].")
        return s

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = self.missing != "raise"
        return tags

    def _more_tags(self) -> dict:  # scikit-learn < 1.6
        return {"allow_nan": self.missing != "raise"}

    # ---------------------------------------------------------- preprocessing
    def _fit_preprocess(self, X: ArrayLike) -> NDArray[np.float64]:
        """Validate ``X``, learn imputation and scaling, return the data CDP sees."""
        if self.missing not in ("raise", "mean", "median"):
            raise ValueError(
                f"missing must be one of ('raise', 'mean', 'median'), got {self.missing!r}."
            )
        allow_nan = self.missing != "raise"
        Xv = _validate(self, X, reset=True, allow_nan=allow_nan)
        self.fill_values_: Optional[NDArray[np.float64]] = None
        if allow_nan:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                stat = np.nanmean if self.missing == "mean" else np.nanmedian
                fill = stat(Xv, axis=0)
            if np.any(np.isnan(fill)):
                bad = np.flatnonzero(np.isnan(fill)).tolist()
                raise ValueError(f"Columns {bad} contain only missing values.")
            self.fill_values_ = fill
            Xv = self._impute(Xv)
        self.mean_ = Xv.mean(axis=0)
        self.scale_: Optional[NDArray[np.float64]] = None
        if self.standardize:
            sd = Xv.std(axis=0)
            sd[sd <= np.finfo(float).eps * np.maximum(1.0, np.abs(self.mean_))] = 1.0
            self.scale_ = sd
            return (Xv - self.mean_) / sd
        return Xv

    def _impute(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.fill_values_ is None:
            return X
        mask = np.isnan(X)
        if mask.any():
            X = X.copy()
            X[mask] = np.broadcast_to(self.fill_values_, X.shape)[mask]
        return X

    def _preprocess(self, X: ArrayLike) -> NDArray[np.float64]:
        """Validate, impute and scale new data the way the training data were."""
        allow_nan = getattr(self, "fill_values_", None) is not None
        Xv = self._impute(_validate(self, X, reset=False, allow_nan=allow_nan))
        if self.scale_ is not None:
            return (Xv - self.mean_) / self.scale_
        return Xv

    # -------------------------------------------------------------- fit hooks
    def _check_y(self, y: Any, n: int) -> Any:
        return None

    def _build_graph(self, X: NDArray[np.float64], y: Any) -> Tuple[Any, Any, Any]:
        idx, dist = _graph.knn_indices(X, self.n_neighbors, self.n_jobs)
        return idx, dist, _graph.knn_graph(idx, dist)

    def _edge_mask(self, G: Any, i: Any, j: Any, y: Any) -> NDArray[np.bool_]:
        return _graph.is_edge(G, i, j)

    def _operator_features(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """The coordinates in which the operator is built (``X`` for linear CDP)."""
        return X

    def _solve(self, S: NDArray[np.float64], q: int) -> Spectrum:
        return spectrum(S, q)

    def _resolve_q(self, eigenvalues: NDArray[np.float64]) -> int:
        nc = self.n_components
        if isinstance(nc, numbers.Integral):
            return int(nc)
        pos = np.clip(eigenvalues, 0.0, None)
        total = pos.sum()
        if total <= 0:
            return 1
        q = int(np.searchsorted(np.cumsum(pos) / total, float(nc) - 1e-12) + 1)
        return min(q, len(eigenvalues))

    # --------------------------------------------------------------------- fit
    def fit(self, X: ArrayLike, y: Any = None) -> "CDP":
        """Learn the CDP directions from ``X`` of shape (n_samples, n_features).

        ``y`` is ignored and present for pipeline compatibility.
        """
        Xp = self._fit_preprocess(X)
        n, d = Xp.shape
        self._check_params(n, d)
        self._fit_operator(Xp, self._check_y(y, n))
        return self

    def _fit_operator(self, X: NDArray[np.float64], y: Any) -> None:
        n, d = X.shape
        rs = check_random_state(self.random_state)

        idx, dist, G = self._build_graph(X, y)
        self.graph_ = G
        self.n_graph_components_ = _graph.n_graph_components(G)
        if self.n_graph_components_ > 1 and self.on_disconnected != "ignore":
            msg = (
                f"The {min(self.n_neighbors, n - 1)}-nearest-neighbour graph has "
                f"{self.n_graph_components_} connected components; pairs in different "
                "components are ignored. Consider increasing n_neighbors."
            )
            if self.on_disconnected == "raise":
                raise ValueError(msg)
            warnings.warn(msg, DisconnectedGraphWarning, stacklevel=3)

        auto = isinstance(self.tau, str)
        if self.tau_scale == "diameter" or (auto and self.tau_grid is None):
            self.diameter_: Optional[float] = _graph.diameter(X)
        else:
            self.diameter_ = None
        if auto:
            grid = np.asarray(
                DEFAULT_TAU_GRID if self.tau_grid is None else self.tau_grid, dtype=float
            ).ravel()
            grid = np.unique(grid)  # increasing, so "the next value" is the next larger tau
            relative = self.tau_scale == "diameter" or self.tau_grid is None
            taus = grid * self.diameter_ if relative else grid  # type: ignore[operator]
        else:
            grid = np.array([float(self.tau)])  # type: ignore[arg-type]
            taus = grid * self.diameter_ if self.tau_scale == "diameter" else grid  # type: ignore[operator]
        tau_max = float(np.max(taus))

        i, j = _graph.radius_pairs(X, tau_max, self.n_jobs)
        delta = np.linalg.norm(X[i] - X[j], axis=1)
        self.landmarks_ = None
        if self.geodesic == "exact":
            rho = _graph.exact_pair_distances(G, i, j, self.n_jobs)
        else:
            self.landmarks_ = np.sort(rs.choice(n, min(self.n_landmarks, n), replace=False))
            rho = _graph.landmark_pair_distances(G, i, j, self.landmarks_)

        scores = self._reliability_scores(n, idx, dist)
        omega = None if scores is None else np.sqrt(scores[i] * scores[j])
        edge = self._edge_mask(G, i, j, y)
        F = self._operator_features(X)

        def weights(tau_abs: float) -> Tuple[NDArray[np.float64], Optional[float]]:
            c = detour_coefficients(delta, rho, tau_abs, edge, omega)
            cutoff = None
            if self.truncation_quantile is not None:
                if np.any(c > 0):
                    cutoff = float(np.quantile(rho[c > 0], self.truncation_quantile))
                    c[rho > cutoff] = 0.0
                else:
                    cutoff = float("nan")
            return c, cutoff

        self.tau_path_: Optional[dict] = None
        if auto:
            min_pairs = max(20, 2 * F.shape[1])
            npairs, relgap, ident, subspaces = [], [], [], []
            for t_abs in taus:
                c, _ = weights(float(t_abs))
                S_t = accumulate_operator(F, i, j, c)
                eig = np.linalg.eigvalsh(S_t)[::-1]
                q_t = self._resolve_q(eig)
                spec_t = spectrum(S_t, q_t)
                top = eig[0] if len(eig) else 0.0
                if top <= 0:
                    rel = 0.0
                elif q_t < len(eig):
                    rel = float((eig[q_t - 1] - eig[q_t]) / top)
                else:
                    rel = float(eig[q_t - 1] / top)
                npairs.append(int(np.count_nonzero(c)))
                relgap.append(rel)
                ident.append(spec_t.identified)
                subspaces.append(spec_t.eigenvectors[:, :q_t].T)
            ok = np.array(ident) & (np.array(npairs) >= min_pairs)
            change = np.full(len(taus), np.nan)
            for t in range(len(taus) - 1):
                if ok[t] and ok[t + 1] and subspaces[t].shape == subspaces[t + 1].shape:
                    change[t] = subspace_distance(subspaces[t], subspaces[t + 1])
            # Smallest tau whose answer no longer changes when tau grows;
            # otherwise the best-separated subspace; otherwise the largest gap.
            stable = np.flatnonzero(change <= AUTO_TAU_STABILITY)
            if len(stable):
                best = int(stable[0])
            elif ok.any():
                best = int(np.argmax(np.where(ok, relgap, -np.inf)))
            else:
                best = int(np.argmax(relgap))
            self.tau_path_ = {
                "tau": grid,
                "tau_absolute": np.asarray(taus, dtype=float),
                "n_detour_pairs": np.array(npairs),
                "relative_eigengap": np.array(relgap),
                "identified": np.array(ident),
                "change_to_next": change,
                "selected": best,
            }
            self.tau_ = float(taus[best])
        else:
            self.tau_ = float(taus[0])

        c, self.rho_cutoff_ = weights(self.tau_)
        S = accumulate_operator(F, i, j, c)
        q = self._resolve_q(np.linalg.eigvalsh(S)[::-1])
        spec = self._solve(S, q)

        self.n_components_ = q
        self.detour_operator_ = S
        self.all_eigenvalues_ = spec.eigenvalues if spec.extras.get("all") is None else spec.extras["all"]
        self.eigenvalues_ = spec.eigenvalues[:q].copy()
        trace = float(np.trace(S))
        self.explained_detour_ratio_ = (
            self.eigenvalues_ / trace if trace > 0 else np.zeros(q)
        )
        self.eigengap_ = spec.eigengap
        self.identification_ = spec.status
        cand = delta <= self.tau_ if auto else np.ones(len(i), dtype=bool)
        self.n_candidate_pairs_ = int(np.count_nonzero(cand))
        self.n_detour_pairs_ = int(np.count_nonzero(c))
        self.pairs_ = (
            DetourPairs(i[cand], j[cand], delta[cand], rho[cand], c[cand]) if self.store_pairs else None
        )
        self.components_ = spec.eigenvectors[:, :q].T.copy()
        self._n_features_out = q

        if not spec.identified:
            msg = (
                f"CDP could not identify a unique {q}-dimensional subspace: "
                f"{_STATUS_TEXT[spec.status]} ({self.n_detour_pairs_} detour pairs "
                f"among {self.n_candidate_pairs_} candidates). Try a larger tau, "
                "a different n_neighbors or fewer n_components."
            )
            if self.on_unidentified == "raise":
                raise UnidentifiedProjectionError(msg, spec.status, spec.eigenvalues)
            if self.on_unidentified == "warn":
                warnings.warn(msg, UnidentifiedProjectionWarning, stacklevel=3)
            else:
                self.components_[:] = np.nan

    # --------------------------------------------------------------- transform
    def _projection_input(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._preprocess(X)

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` onto the learned directions (after centring)."""
        check_is_fitted(self, "components_")
        Xp = self._preprocess(X)
        if self.scale_ is not None:  # already centred by _preprocess
            return Xp @ self.components_.T
        return (Xp - self.mean_) @ self.components_.T

    def inverse_transform(self, Y: ArrayLike) -> NDArray[np.float64]:
        """Map projected points back to the original feature space."""
        check_is_fitted(self, "components_")
        Y = np.asarray(Y, dtype=np.float64)
        Z = Y @ self.components_
        scale = getattr(self, "scale_", None)
        if scale is not None:
            return Z * scale + self.mean_
        return Z + self.mean_

    # ---------------------------------------------------------- interpretation
    @property
    def feature_importances_(self) -> NDArray[np.float64]:
        """Share of the kept detour signal carried by each input feature.

        ``sum_k eigenvalues_[k] * components_[k, f]**2 / sum_k eigenvalues_[k]``:
        an eigenvalue-weighted average of the squared loadings, so the values
        are non-negative and sum to 1. With ``standardize=True`` they refer to
        the standardised features.
        """
        check_is_fitted(self, "components_")
        lam = np.clip(self.eigenvalues_, 0.0, None)
        V2 = self.components_**2
        if lam.sum() <= 0 or not np.all(np.isfinite(V2)):
            return np.full(self.components_.shape[1], np.nan)
        imp = lam @ V2 / lam.sum()
        return imp / imp.sum()

    @property
    def loadings_(self) -> NDArray[np.float64]:
        """``components_.T * sqrt(eigenvalues_)``, shape (n_features, n_components)."""
        check_is_fitted(self, "components_")
        return self.components_.T * np.sqrt(np.clip(self.eigenvalues_, 0.0, None))

    def loadings_frame(self, scaled: bool = False) -> Any:
        """Loadings as a pandas DataFrame (features as rows, ``cdp0, ...`` as columns).

        ``scaled=False`` gives ``components_.T``; ``scaled=True`` gives
        :attr:`loadings_`. An ``importance`` column holds
        :attr:`feature_importances_`. Needs pandas.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("loadings_frame needs pandas: pip install pandas") from exc
        check_is_fitted(self, "components_")
        names = getattr(self, "feature_names_in_", None)
        index = list(names) if names is not None else [f"x{f}" for f in range(self.components_.shape[1])]
        values = self.loadings_ if scaled else self.components_.T
        df = pd.DataFrame(values, index=index, columns=list(self.get_feature_names_out()))
        df["importance"] = self.feature_importances_
        return df

    # --------------------------------------------------------- scoring and I/O
    def score(self, X: ArrayLike, y: Any = None) -> float:
        """Negative detour error of the projection of ``X`` (higher is better).

        Lets ``GridSearchCV`` and ``cross_val_score`` tune CDP without a
        ``scoring`` argument. See :func:`convexdp.analysis.detour_scorer`.
        """
        from .analysis import detour_scorer

        return float(detour_scorer()(self, X, y))

    def save(self, path: Any, *, compact: bool = False) -> None:
        """Save the fitted model to ``path``; see :func:`convexdp.save`."""
        from .persistence import save

        save(self, path, compact=compact)


def cdp_project(X: ArrayLike, n_components: Union[int, float] = 2, **params: Any) -> NDArray[np.float64]:
    """Fit :class:`CDP` on ``X`` and return the projected data.

    Shorthand for ``CDP(n_components, **params).fit_transform(X)``.
    """
    return CDP(n_components, **params).fit_transform(X)
