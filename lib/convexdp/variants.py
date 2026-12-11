"""Extensions of CDP: non-linear (kernel), sparse and supervised.

All three are scikit-learn estimators with the same parameters as
:class:`~convexdp.CDP` plus their own, and they reuse its graph, pairs and
detour weights unchanged. Only one step differs in each:

* :class:`KernelCDP` builds the operator in a kernel feature space instead
  of the input space, so the projection can bend.
* :class:`SparseCDP` replaces the eigenvectors by sparse directions that use
  only a few input features each.
* :class:`SupervisedCDP` lengthens graph edges between points with different
  labels, so class boundaries act like walls.
"""

from __future__ import annotations

import numbers
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.utils.validation import check_is_fitted

from . import _graph
from ._core import SPECTRAL_ABSOLUTE_TOLERANCE, SPECTRAL_RELATIVE_TOLERANCE, Spectrum, spectrum
from .estimator import CDP

__all__ = ["KernelCDP", "SparseCDP", "SupervisedCDP"]

# ----------------------------------------------------------------- kernel
class KernelCDP(CDP):
    """Non-linear CDP through an approximate kernel feature map.

    Detour weights are computed exactly as in linear CDP, from the graph of
    the input data: they describe where the obstacles are. The operator,
    however, is built from the unit vectors between the two points of each
    pair *in a kernel feature space* (a Nystroem approximation of an RBF,
    polynomial, ... kernel), and the directions are its leading eigenvectors
    there. The resulting projection is a non-linear function of the input,
    which can separate detours that no straight direction separates (for
    example several holes at different places).

    Parameters
    ----------
    kernel : str or callable, default="rbf"
        Any kernel accepted by :class:`sklearn.kernel_approximation.Nystroem`.
    gamma : float or None, default=None
        Kernel coefficient. ``None`` uses ``1 / (n_features * X.var())``, the
        scikit-learn ``"scale"`` heuristic for RBF kernels.
    degree, coef0 : kernel parameters for polynomial and sigmoid kernels.
    n_kernel_features : int, default=200
        Size of the Nystroem approximation (capped at ``n_samples``). More is
        more accurate and slower (the operator is
        ``n_kernel_features x n_kernel_features``).

    Notes
    -----
    ``components_`` live in the kernel feature space, so
    ``inverse_transform``, ``feature_importances_`` and ``loadings_`` are not
    available. ``tau``, ``n_neighbors`` and the identification check mean the
    same as in :class:`~convexdp.CDP`.
    """

    def __init__(
        self,
        n_components: Union[int, float] = 2,
        *,
        kernel: Any = "rbf",
        gamma: Optional[float] = None,
        degree: int = 3,
        coef0: float = 1.0,
        n_kernel_features: int = 200,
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
        super().__init__(
            n_components, n_neighbors=n_neighbors, tau=tau, tau_scale=tau_scale,
            geodesic=geodesic, n_landmarks=n_landmarks, truncation_quantile=truncation_quantile,
            reliability=reliability, standardize=standardize, missing=missing, tau_grid=tau_grid,
            on_unidentified=on_unidentified, on_disconnected=on_disconnected,
            store_pairs=store_pairs, random_state=random_state, n_jobs=n_jobs,
        )
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.n_kernel_features = n_kernel_features

    def _max_components(self, n_samples: int, n_features: int) -> int:
        return min(int(self.n_kernel_features), n_samples)

    def _check_params(self, n_samples: int, n_features: int) -> None:
        k = self.n_kernel_features
        if not isinstance(k, numbers.Integral) or isinstance(k, bool) or k < 1:
            raise ValueError(f"n_kernel_features must be an integer >= 1, got {k!r}.")
        super()._check_params(n_samples, n_features)

    def _operator_features(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        from sklearn.kernel_approximation import Nystroem

        gamma = self.gamma
        if gamma is None and self.kernel in ("rbf", "laplacian", "chi2", "sigmoid", "poly", "polynomial"):
            var = float(X.var())
            gamma = 1.0 / (X.shape[1] * var) if var > 0 else 1.0
        self.feature_map_ = Nystroem(
            kernel=self.kernel, gamma=gamma, degree=self.degree, coef0=self.coef0,
            n_components=min(int(self.n_kernel_features), X.shape[0]),
            random_state=self.random_state,
        ).fit(X)
        Z = self.feature_map_.transform(X)
        self.kernel_mean_ = Z.mean(axis=0)
        return Z

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Map ``X`` into the kernel feature space and project it."""
        check_is_fitted(self, "components_")
        Z = self.feature_map_.transform(self._preprocess(X))
        return (Z - self.kernel_mean_) @ self.components_.T

    def inverse_transform(self, Y: ArrayLike) -> NDArray[np.float64]:
        raise NotImplementedError("KernelCDP has no inverse transform (its directions are in kernel space).")

    @property
    def feature_importances_(self) -> NDArray[np.float64]:  # type: ignore[override]
        raise AttributeError("KernelCDP directions live in kernel space; feature_importances_ is not defined.")

    @property
    def loadings_(self) -> NDArray[np.float64]:  # type: ignore[override]
        raise AttributeError("KernelCDP directions live in kernel space; loadings_ is not defined.")


# ----------------------------------------------------------------- sparse
def truncated_power_directions(
    S: NDArray[np.float64], q: int, n_nonzero: int, *, max_iter: int = 500, tol: float = 1e-10
) -> tuple:
    """Sparse leading directions of a PSD matrix by the truncated power method.

    Each direction maximises ``v^T S v`` over unit vectors with at most
    ``n_nonzero`` non-zero entries (Yuan and Zhang, 2013), started from the
    leading eigenvector with its smallest entries cut. Later directions use
    the projection-deflated ``(I - v v^T) S (I - v v^T)``, which keeps them
    orthogonal to the earlier ones in most practical cases. Returns
    ``(V, values)`` with ``V`` of shape ``(d, q)`` and ``values[k] = v_k^T S v_k``.
    """
    d = S.shape[0]
    k = min(int(n_nonzero), d)
    R = S.copy()
    V = np.zeros((d, q))
    vals = np.zeros(q)
    for t in range(q):
        w, U = np.linalg.eigh((R + R.T) / 2)
        v = U[:, -1].copy()
        for _ in range(max_iter):
            keep = np.argsort(-np.abs(v), kind="stable")[:k]
            vt = np.zeros(d)
            vt[keep] = v[keep]
            nrm = np.linalg.norm(vt)
            if nrm == 0:
                break
            vt /= nrm
            nxt = R @ vt
            nn = np.linalg.norm(nxt)
            if nn == 0:
                v = vt
                break
            nxt /= nn
            keep = np.argsort(-np.abs(nxt), kind="stable")[:k]
            v_new = np.zeros(d)
            v_new[keep] = nxt[keep]
            v_new /= max(np.linalg.norm(v_new), 1e-300)
            done = min(np.linalg.norm(v_new - v), np.linalg.norm(v_new + v)) < tol
            v = v_new
            if done:
                break
        keep = np.argsort(-np.abs(v), kind="stable")[:k]
        mask = np.zeros(d, dtype=bool)
        mask[keep] = True
        v[~mask] = 0.0
        v /= max(np.linalg.norm(v), 1e-300)
        piv = int(np.argmax(np.abs(v)))
        if v[piv] < 0:
            v = -v
        V[:, t] = v
        vals[t] = float(v @ S @ v)
        P = np.eye(d) - np.outer(v, v)
        R = P @ R @ P
    return V, vals


class SparseCDP(CDP):
    """CDP whose directions each use only a few input features.

    The operator is the same as in :class:`~convexdp.CDP`; the directions
    maximise the detour signal ``v^T S v`` under a limit on the number of
    non-zero loadings (truncated power method with deflation, see
    :func:`truncated_power_directions`). Use it when you want axes you can
    name ("this axis is mostly sensors 3 and 7").

    Parameters
    ----------
    n_nonzero : int or None, default=None
        Non-zero loadings per direction. ``None`` uses
        ``max(2, round(sqrt(n_features)))``.

    Notes
    -----
    ``eigenvalues_`` hold ``v^T S v`` for each sparse direction (at most the
    true eigenvalues). ``eigengap_`` is NaN. ``identification_`` is
    ``"identified"`` when every direction carries a positive share of the
    signal and ``"rank_below_q"`` otherwise. The problem is non-convex: the
    answer is a good local optimum, started from the leading eigenvector.
    Directions are orthogonal when their supports do not overlap and nearly
    so otherwise.
    """

    def __init__(
        self,
        n_components: Union[int, float] = 2,
        *,
        n_nonzero: Optional[int] = None,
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
        super().__init__(
            n_components, n_neighbors=n_neighbors, tau=tau, tau_scale=tau_scale,
            geodesic=geodesic, n_landmarks=n_landmarks, truncation_quantile=truncation_quantile,
            reliability=reliability, standardize=standardize, missing=missing, tau_grid=tau_grid,
            on_unidentified=on_unidentified, on_disconnected=on_disconnected,
            store_pairs=store_pairs, random_state=random_state, n_jobs=n_jobs,
        )
        self.n_nonzero = n_nonzero

    def _sparsity(self, d: int) -> int:
        k = self.n_nonzero
        if k is None:
            return min(d, max(2, int(round(np.sqrt(d)))))
        if not isinstance(k, numbers.Integral) or isinstance(k, bool) or k < 1:
            raise ValueError(f"n_nonzero must be a positive integer or None, got {k!r}.")
        return min(int(k), d)

    def _solve(self, S: NDArray[np.float64], q: int) -> Spectrum:
        full = spectrum(S, q)
        k = self._sparsity(S.shape[0])
        V, vals = truncated_power_directions(S, q, k)
        scale = max(abs(full.eigenvalues[0]), abs(full.eigenvalues[-1])) if len(full.eigenvalues) else 0.0
        tol = max(SPECTRAL_ABSOLUTE_TOLERANCE, SPECTRAL_RELATIVE_TOLERANCE * scale)
        if scale <= SPECTRAL_ABSOLUTE_TOLERANCE:
            status = "zero_operator"
        elif np.any(vals <= tol):
            status = "rank_below_q"
        else:
            status = "identified"
        return Spectrum(vals, V, float("nan"), status, tol, extras={"all": full.eigenvalues})


# --------------------------------------------------------------- supervised
class SupervisedCDP(CDP):
    """CDP that also treats class boundaries as obstacles.

    Labels change the neighbourhood graph only: an edge between two points
    with different labels is made ``1 + label_penalty`` times longer. Walking
    across a class boundary then costs extra, so pairs that are close but on
    different sides of it get a detour weight of up to
    ``1 - 1 / (1 + label_penalty)``, and CDP keeps the directions that
    separate the classes *in addition to* the physical obstacles. With
    ``label_penalty=0`` it is ordinary CDP.

    Parameters
    ----------
    label_penalty : float >= 0, default=1.0
        Extra length factor for edges joining different labels.
    unlabeled : scalar, default=-1
        Label value meaning "unknown" (semi-supervised use): edges touching
        such a point are never penalised.

    Notes
    -----
    ``y`` must hold class labels (any hashable values); for a continuous
    target, bin it first (for example with ``numpy.digitize``). Pairs that
    are direct graph edges normally get weight 0, because their walking
    distance equals their length; penalised edges are exempt from this rule.
    ``transform`` needs no labels.
    """

    def __init__(
        self,
        n_components: Union[int, float] = 2,
        *,
        label_penalty: float = 1.0,
        unlabeled: Any = -1,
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
        super().__init__(
            n_components, n_neighbors=n_neighbors, tau=tau, tau_scale=tau_scale,
            geodesic=geodesic, n_landmarks=n_landmarks, truncation_quantile=truncation_quantile,
            reliability=reliability, standardize=standardize, missing=missing, tau_grid=tau_grid,
            on_unidentified=on_unidentified, on_disconnected=on_disconnected,
            store_pairs=store_pairs, random_state=random_state, n_jobs=n_jobs,
        )
        self.label_penalty = label_penalty
        self.unlabeled = unlabeled

    def _check_y(self, y: Any, n: int) -> Any:
        if y is None:
            raise ValueError("SupervisedCDP.fit needs labels y.")
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != n:
            raise ValueError(f"y must be 1-D with {n} entries, got shape {y.shape}.")
        p = self.label_penalty
        if not isinstance(p, numbers.Real) or not np.isfinite(p) or p < 0:
            raise ValueError(f"label_penalty must be a finite number >= 0, got {p!r}.")
        _, codes = np.unique(y, return_inverse=True)
        known = y != self.unlabeled
        self.classes_ = np.unique(y[known])
        return np.where(known, codes, -1)

    def fit(self, X: ArrayLike, y: Any = None) -> "SupervisedCDP":
        """Learn the directions from ``X`` and class labels ``y``."""
        return super().fit(X, y)  # type: ignore[return-value]

    def _cross(self, codes: NDArray[np.intp], a: NDArray[np.intp], b: NDArray[np.intp]) -> NDArray[np.bool_]:
        return (codes[a] >= 0) & (codes[b] >= 0) & (codes[a] != codes[b])

    def _build_graph(self, X: NDArray[np.float64], y: Any) -> tuple:
        idx, dist = _graph.knn_indices(X, self.n_neighbors, self.n_jobs)
        rows = np.repeat(np.arange(len(X)), idx.shape[1]).reshape(idx.shape)
        w = np.where(self._cross(y, rows, idx), dist * (1.0 + float(self.label_penalty)), dist)
        return idx, dist, _graph.knn_graph(idx, w)

    def _edge_mask(self, G: Any, i: Any, j: Any, y: Any) -> NDArray[np.bool_]:
        return _graph.is_edge(G, i, j) & ~self._cross(y, i, j)
