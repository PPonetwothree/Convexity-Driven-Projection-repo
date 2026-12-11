"""Scikit-learn compatible Convexity-Driven Projection estimator."""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Literal, Optional, Union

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
    spectrum,
)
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
    n_components : int, default=2
        Number of projection directions to keep.
    n_neighbors : int, default=15
        Neighbours per point in the graph used to estimate geodesic distances.
        Values larger than ``n_samples - 1`` are clipped.
    tau : float, default=0.1
        Largest Euclidean distance for a pair to count as "close". Interpreted
        according to ``tau_scale``.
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
        Parallel jobs for the nearest-neighbour searches.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Projection directions (orthonormal rows), ordered by eigenvalue.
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
    diameter_ : float or None
        Diameter of the training data (only when ``tau_scale="diameter"``).
    mean_ : ndarray of shape (n_features,)
        Per-feature mean, subtracted in :meth:`transform`.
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
        n_components: int = 2,
        *,
        n_neighbors: int = 15,
        tau: float = 0.1,
        tau_scale: Literal["diameter", "absolute"] = "diameter",
        geodesic: Literal["exact", "landmark"] = "exact",
        n_landmarks: int = 100,
        truncation_quantile: Optional[float] = None,
        reliability: Union[None, str, ArrayLike] = None,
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
        self.on_unidentified = on_unidentified
        self.on_disconnected = on_disconnected
        self.store_pairs = store_pairs
        self.random_state = random_state
        self.n_jobs = n_jobs

    # ------------------------------------------------------------------ checks
    def _check_params(self, n_samples: int, n_features: int) -> None:
        def choice(name: str, value: Any, options: tuple) -> None:
            if not isinstance(value, str) or value not in options:
                raise ValueError(f"{name} must be one of {options}, got {value!r}.")

        def integer(name: str, value: Any, low: int) -> None:
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {value!r}.")

        integer("n_components", self.n_components, 1)
        if self.n_components > n_features:
            raise ValueError(
                f"n_components={self.n_components} must be <= n_features={n_features}."
            )
        integer("n_neighbors", self.n_neighbors, 1)
        integer("n_landmarks", self.n_landmarks, 1)
        if not isinstance(self.tau, numbers.Real) or not np.isfinite(self.tau) or self.tau <= 0:
            raise ValueError(f"tau must be a positive finite number, got {self.tau!r}.")
        choice("tau_scale", self.tau_scale, ("diameter", "absolute"))
        choice("geodesic", self.geodesic, ("exact", "landmark"))
        choice("on_unidentified", self.on_unidentified, ("raise", "warn", "nan"))
        choice("on_disconnected", self.on_disconnected, ("warn", "raise", "ignore"))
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

    # --------------------------------------------------------------------- fit
    def fit(self, X: ArrayLike, y: Any = None) -> "CDP":
        """Learn the CDP directions from ``X`` of shape (n_samples, n_features).

        ``y`` is ignored and present for pipeline compatibility.
        """
        X = np.asarray(validate_data(self, X, dtype=np.float64, ensure_min_samples=2))
        n, d = X.shape
        self._check_params(n, d)
        rs = check_random_state(self.random_state)

        idx, dist = _graph.knn_indices(X, self.n_neighbors, self.n_jobs)
        G = _graph.knn_graph(idx, dist)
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
            warnings.warn(msg, DisconnectedGraphWarning, stacklevel=2)

        if self.tau_scale == "diameter":
            self.diameter_: Optional[float] = _graph.diameter(X)
            self.tau_ = float(self.tau) * self.diameter_
        else:
            self.diameter_ = None
            self.tau_ = float(self.tau)

        i, j = _graph.radius_pairs(X, self.tau_, self.n_jobs)
        delta = np.linalg.norm(X[i] - X[j], axis=1)
        self.landmarks_ = None
        if self.geodesic == "exact":
            rho = _graph.exact_pair_distances(G, i, j)
        else:
            self.landmarks_ = np.sort(rs.choice(n, min(self.n_landmarks, n), replace=False))
            rho = _graph.landmark_pair_distances(G, i, j, self.landmarks_)

        scores = self._reliability_scores(n, idx, dist)
        omega = None if scores is None else np.sqrt(scores[i] * scores[j])
        c = detour_coefficients(delta, rho, self.tau_, _graph.is_edge(G, i, j), omega)

        self.rho_cutoff_ = None
        if self.truncation_quantile is not None:
            if np.any(c > 0):
                self.rho_cutoff_ = float(np.quantile(rho[c > 0], self.truncation_quantile))
                c[rho > self.rho_cutoff_] = 0.0
            else:
                self.rho_cutoff_ = float("nan")

        S = accumulate_operator(X, i, j, c)
        spec = spectrum(S, self.n_components)
        q = self.n_components

        self.mean_ = X.mean(axis=0)
        self.detour_operator_ = S
        self.all_eigenvalues_ = spec.eigenvalues
        self.eigenvalues_ = spec.eigenvalues[:q].copy()
        trace = float(np.trace(S))
        self.explained_detour_ratio_ = (
            self.eigenvalues_ / trace if trace > 0 else np.zeros(q)
        )
        self.eigengap_ = spec.eigengap
        self.identification_ = spec.status
        self.n_candidate_pairs_ = int(len(i))
        self.n_detour_pairs_ = int(np.count_nonzero(c))
        self.pairs_ = DetourPairs(i, j, delta, rho, c) if self.store_pairs else None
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
                warnings.warn(msg, UnidentifiedProjectionWarning, stacklevel=2)
            else:
                self.components_[:] = np.nan
        return self

    # --------------------------------------------------------------- transform
    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` onto the learned directions (after centring)."""
        check_is_fitted(self, "components_")
        X = np.asarray(validate_data(self, X, dtype=np.float64, reset=False))
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Y: ArrayLike) -> NDArray[np.float64]:
        """Map projected points back to the original feature space."""
        check_is_fitted(self, "components_")
        Y = np.asarray(Y, dtype=np.float64)
        return Y @ self.components_ + self.mean_


def cdp_project(X: ArrayLike, n_components: int = 2, **params: Any) -> NDArray[np.float64]:
    """Fit :class:`CDP` on ``X`` and return the projected data.

    Shorthand for ``CDP(n_components, **params).fit_transform(X)``.
    """
    return CDP(n_components, **params).fit_transform(X)
