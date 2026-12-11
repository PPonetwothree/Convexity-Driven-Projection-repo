"""Outlier and novelty scores based on detours.

A point sitting inside a hole, or on the far side of a wall from most of its
neighbours, is surrounded by points that are close to each other in a
straight line but far apart through the data: its neighbours form detour
pairs. :class:`DetourOutlierDetector` scores every point by how much its
nearest training neighbours detour around each other, combined with how far
it is from them compared with typical neighbour distances.
"""

from __future__ import annotations

import numbers
from typing import Any, Literal, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

try:  # scikit-learn >= 1.6
    from sklearn.utils.validation import validate_data
except ImportError:  # pragma: no cover - older scikit-learn

    def validate_data(estimator, X, **kwargs):  # type: ignore[no-redef]
        return estimator._validate_data(X, **kwargs)

from . import _graph

__all__ = ["DetourOutlierDetector"]


class DetourOutlierDetector(OutlierMixin, BaseEstimator):
    """Outlier and novelty detection from detours in the neighbourhood graph.

    For a point ``x`` with nearest training neighbours ``N(x)``:

    * **detour score**: the mean of ``1 - |a - b| / rho(a, b)`` over pairs
      ``a, b`` in ``N(x)``, where ``rho`` is the walking distance in the
      training graph. Near 0 when the neighbours can reach each other
      directly (``x`` is inside the data); near 1 when they are on opposite
      sides of an obstacle (``x`` bridges a hole or a wall).
    * **distance score**: ``1 - h_typ / h(x)`` clipped at 0, where ``h(x)`` is
      the distance to the k-th neighbour and ``h_typ`` its median over the
      training data. Near 0 in dense regions, near 1 far from the data. This
      catches far-away points, whose neighbours do not detour.

    ``method="combined"`` (default) is ``1 - (1 - detour) * (1 - distance)``.
    Following scikit-learn, :meth:`score_samples` returns the *negated*
    score (higher = more normal) and :meth:`predict` gives ``-1`` for
    outliers and ``1`` for inliers.

    Parameters
    ----------
    n_neighbors : int, default=15
        Neighbours of each point, used both for the training graph and for
        the scores.
    method : {"combined", "detour", "distance"}, default="combined"
    contamination : float in (0, 0.5] or "auto", default="auto"
        Expected share of outliers, which sets ``threshold_`` (the score
        above which :meth:`predict` says outlier). ``"auto"`` uses 0.5.
    novelty : bool, default=False
        ``False``: use :meth:`fit_predict` on the training data, each point
        scored without itself. ``True``: score new data with
        :meth:`predict`, :meth:`decision_function` and :meth:`score_samples`.
    n_jobs : int or None, default=None

    Attributes
    ----------
    graph_ : scipy.sparse.csr_matrix
        Training k-NN graph.
    training_scores_ : ndarray of shape (n_samples,)
        Outlier score of every training point (higher = more outlying).
    threshold_ : float
    offset_ : float
        ``-threshold_``, so that ``decision_function = score_samples - offset_``.
    """

    _needs_graph = True

    def __init__(
        self,
        n_neighbors: int = 15,
        *,
        method: Literal["combined", "detour", "distance"] = "combined",
        contamination: Any = "auto",
        novelty: bool = False,
        n_jobs: Optional[int] = None,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.method = method
        self.contamination = contamination
        self.novelty = novelty
        self.n_jobs = n_jobs

    def _check_params(self) -> None:
        k = self.n_neighbors
        if not isinstance(k, numbers.Integral) or isinstance(k, bool) or k < 2:
            raise ValueError(f"n_neighbors must be an integer >= 2, got {k!r}.")
        if self.method not in ("combined", "detour", "distance"):
            raise ValueError(f"score must be 'combined', 'detour' or 'distance', got {self.method!r}.")
        c = self.contamination
        if not (c == "auto" or (isinstance(c, numbers.Real) and 0 < c <= 0.5)):
            raise ValueError(f"contamination must be 'auto' or in (0, 0.5], got {c!r}.")

    def fit(self, X: ArrayLike, y: Any = None) -> "DetourOutlierDetector":
        self._check_params()
        A = np.asarray(validate_data(self, X, dtype=np.float64, ensure_min_samples=3))
        idx, dist = _graph.knn_indices(A, self.n_neighbors, self.n_jobs)
        self.X_fit_ = A
        self.graph_ = _graph.knn_graph(idx, dist)
        self.typical_radius_ = float(np.median(dist[:, -1])) if dist.shape[1] else 0.0
        self.training_scores_ = self._scores(idx, dist)
        if self.contamination == "auto":
            self.threshold_ = 0.5
        else:
            self.threshold_ = float(np.quantile(self.training_scores_, 1.0 - float(self.contamination)))
        self.offset_ = -self.threshold_
        return self

    def _scores(self, idx: NDArray[np.intp], dist: NDArray[np.float64]) -> NDArray[np.float64]:
        n, k = idx.shape
        out_detour = np.zeros(n)
        if self.method != "distance" and k >= 2:
            a, b = np.triu_indices(k, 1)
            I = idx[:, a].ravel()
            J = idx[:, b].ravel()
            lo, hi = np.minimum(I, J), np.maximum(I, J)
            same = lo == hi
            key = lo.astype(np.int64) * len(self.X_fit_) + hi
            uniq, inv = np.unique(key, return_inverse=True)
            ui, uj = (uniq // len(self.X_fit_)).astype(np.intp), (uniq % len(self.X_fit_)).astype(np.intp)
            delta = np.linalg.norm(self.X_fit_[ui] - self.X_fit_[uj], axis=1)
            rho = _graph.exact_pair_distances(self.graph_, ui, uj, self.n_jobs)
            with np.errstate(divide="ignore", invalid="ignore"):
                c = np.where(np.isfinite(rho) & (rho > 0), 1.0 - delta / rho, 1.0)
            c = np.clip(c, 0.0, 1.0)
            c[delta == 0] = 0.0
            cc = c[inv]
            cc[same] = 0.0
            out_detour = cc.reshape(n, -1).mean(axis=1)
        if self.method == "detour":
            return out_detour
        h = dist[:, -1] if k else np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            out_dist = np.where(h > 0, np.clip(1.0 - self.typical_radius_ / h, 0.0, 1.0), 0.0)
        if self.method == "distance":
            return out_dist
        return 1.0 - (1.0 - out_detour) * (1.0 - out_dist)

    def _query(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "graph_")
        A = np.asarray(validate_data(self, X, dtype=np.float64, reset=False))
        from sklearn.neighbors import NearestNeighbors

        k = min(self.n_neighbors, len(self.X_fit_))
        nn = NearestNeighbors(n_neighbors=k, n_jobs=self.n_jobs).fit(self.X_fit_)
        dist, idx = nn.kneighbors(A)
        return self._scores(idx.astype(np.intp), dist)

    def outlier_score(self, X: Optional[ArrayLike] = None) -> NDArray[np.float64]:
        """Outlier score in [0, 1] (higher = more outlying); training scores if ``X`` is None."""
        if X is None:
            check_is_fitted(self, "graph_")
            return self.training_scores_
        return self._query(X)

    def _novelty(self) -> bool:
        if not self.novelty:
            raise AttributeError(
                "score_samples, decision_function and predict are only available with "
                "novelty=True; use fit_predict or training_scores_ for the training data."
            )
        return True

    @available_if(_novelty)
    def score_samples(self, X: ArrayLike) -> NDArray[np.float64]:
        """Negated outlier score of new data (higher = more normal)."""
        return -self._query(X)

    @available_if(_novelty)
    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """``score_samples(X) - offset_``: negative for outliers."""
        return -self._query(X) - self.offset_

    @available_if(_novelty)
    def predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """``-1`` for outliers, ``1`` for inliers (new data, ``novelty=True``)."""
        return np.where(self._query(X) > self.threshold_, -1, 1)

    def _not_novelty(self) -> bool:
        if self.novelty:
            raise AttributeError("fit_predict is not available with novelty=True; use fit and predict.")
        return True

    @available_if(_not_novelty)
    def fit_predict(self, X: ArrayLike, y: Any = None) -> NDArray[np.intp]:
        """Fit and label the training points themselves (``-1`` = outlier)."""
        self.fit(X)
        return np.where(self.training_scores_ > self.threshold_, -1, 1)
