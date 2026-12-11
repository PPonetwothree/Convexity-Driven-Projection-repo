"""Mini-batch and streaming CDP for data that do not fit in one graph.

The CDP operator is an average over pairs of points,
``S = (1/N) sum_{pairs} c_ij u_ij u_ij^T``. :class:`MiniBatchCDP` estimates it
batch by batch: every batch gets its own k-NN graph and shortest paths, and
the batch operators are averaged with weights equal to their numbers of pairs.
Only a ``(n_features, n_features)`` matrix is kept between batches, so memory
depends on ``batch_size`` and not on the total number of points, and
:meth:`~MiniBatchCDP.partial_fit` can follow a stream.

What this approximates, and its limits:

* Only pairs *within* a batch are seen. Pairs are local (``delta <= tau``),
  so random batches still contain plenty of them, but each batch's graph is
  sparser than the full one and its walking distances are rougher. Batches of
  a few thousand points usually give directions close to a full fit; check
  with :func:`~convexdp.subspace_distance` on a sample.
* Batches should be random samples of the same domain. A batch that covers
  only one corner sees only that corner's obstacles (fine for streams that
  revisit the whole domain, misleading for sorted data: shuffle first).
* ``tau`` is fixed in data units by the first batch (``tau * diameter`` of
  that batch when ``tau_scale="diameter"``); ``tau="auto"``,
  ``standardize``, ``missing`` and per-sample ``reliability`` arrays are not
  available. Scale the data beforehand if needed.
"""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Literal, Optional, Union

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import clone
from sklearn.utils import check_random_state

from . import _graph
from ._core import spectrum
from .estimator import CDP, _STATUS_TEXT, _validate
from .exceptions import CDPWarning, UnidentifiedProjectionError, UnidentifiedProjectionWarning

__all__ = ["MiniBatchCDP"]


class MiniBatchCDP(CDP):
    """CDP fitted in mini-batches, with :meth:`partial_fit` for streams.

    Parameters are those of :class:`~convexdp.CDP` (see there), plus:

    batch_size : int, default=2000
        Points per batch in :meth:`fit`. :meth:`partial_fit` uses whatever it
        is given.
    shuffle : bool, default=True
        Shuffle the rows before splitting them into batches in :meth:`fit`.

    Attributes
    ----------
    Those of :class:`~convexdp.CDP` (except ``graph_``, ``pairs_`` and
    ``tau_path_``, which are ``None``), plus ``n_samples_seen_``,
    ``n_batches_seen_`` and ``n_pairs_seen_`` (pairs that entered the
    average). ``n_graph_components_`` is the largest number of components of
    any batch graph.
    """

    standardize = False
    missing = "raise"
    tau_grid = None
    store_pairs = False

    def __init__(
        self,
        n_components: int = 2,
        *,
        batch_size: int = 2000,
        n_neighbors: int = 15,
        tau: float = 0.1,
        tau_scale: Literal["diameter", "absolute"] = "diameter",
        geodesic: Literal["exact", "landmark"] = "exact",
        n_landmarks: int = 100,
        truncation_quantile: Optional[float] = None,
        reliability: Union[None, str] = None,
        on_unidentified: Literal["raise", "warn", "nan"] = "raise",
        on_disconnected: Literal["warn", "raise", "ignore"] = "warn",
        shuffle: bool = True,
        random_state: Any = None,
        n_jobs: Optional[int] = None,
    ) -> None:
        self.n_components = n_components
        self.batch_size = batch_size
        self.n_neighbors = n_neighbors
        self.tau = tau
        self.tau_scale = tau_scale
        self.geodesic = geodesic
        self.n_landmarks = n_landmarks
        self.truncation_quantile = truncation_quantile
        self.reliability = reliability
        self.on_unidentified = on_unidentified
        self.on_disconnected = on_disconnected
        self.shuffle = shuffle
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _check_minibatch_params(self, n_features: int) -> None:
        if isinstance(self.tau, str):
            raise ValueError("MiniBatchCDP does not support tau='auto'; pick tau with tau_sweep on a sample.")
        if not isinstance(self.n_components, numbers.Integral) or isinstance(self.n_components, bool):
            raise ValueError("MiniBatchCDP needs an integer n_components.")
        if not isinstance(self.batch_size, numbers.Integral) or self.batch_size < 2:
            raise ValueError(f"batch_size must be an integer >= 2, got {self.batch_size!r}.")
        if self.reliability is not None and not isinstance(self.reliability, str):
            raise ValueError("MiniBatchCDP accepts reliability='density', 'mutual' or None.")
        self._check_params(2, n_features)

    def _reset(self) -> None:
        for attr in ("_S_sum", "_x_sum", "n_samples_seen_", "n_batches_seen_", "n_pairs_seen_", "tau_"):
            if hasattr(self, attr):
                delattr(self, attr)

    def fit(self, X: ArrayLike, y: Any = None) -> "MiniBatchCDP":
        """Fit on ``X`` in batches of ``batch_size`` rows."""
        self._reset()
        A = _validate(self, X, reset=True, allow_nan=False)
        self._check_minibatch_params(A.shape[1])
        rs = self._rs = check_random_state(self.random_state)
        order = rs.permutation(len(A)) if self.shuffle else np.arange(len(A))
        n_batches = max(1, int(np.ceil(len(A) / self.batch_size)))
        # Spread rows evenly so that no batch is tiny.
        for chunk in np.array_split(order, n_batches):
            self._update(A[chunk], rs)
        self._finish(check=True)
        return self

    def partial_fit(self, X: ArrayLike, y: Any = None) -> "MiniBatchCDP":
        """Add one batch (at least 2 rows) and update the directions.

        The identification check (``on_unidentified``) runs after every
        update. With ``"raise"``, the batch is still added before the error is
        raised, so a stream can catch the error and keep going.
        """
        first = not hasattr(self, "_S_sum")
        A = _validate(self, X, reset=first, allow_nan=False)
        if len(A) < 2:
            raise ValueError("A batch needs at least 2 rows.")
        if first:
            self._check_minibatch_params(A.shape[1])
            self._rs = check_random_state(self.random_state)
        self._update(A, self._rs)
        self._finish(check=True)
        return self

    def _update(self, A: Any, rs: Any) -> None:
        n, d = A.shape
        if not hasattr(self, "_S_sum"):
            self._S_sum = np.zeros((d, d))
            self._x_sum = np.zeros(d)
            self.n_samples_seen_ = 0
            self.n_batches_seen_ = 0
            self.n_pairs_seen_ = 0
            self.n_detour_pairs_ = 0
            self.n_candidate_pairs_ = 0
            self.n_graph_components_ = 1
            if self.tau_scale == "diameter":
                self.diameter_: Optional[float] = _graph.diameter(A)
                self.tau_ = float(self.tau) * self.diameter_
            else:
                self.diameter_ = None
                self.tau_ = float(self.tau)
        self._x_sum += A.sum(axis=0)
        self.n_samples_seen_ += n
        self.n_batches_seen_ += 1
        if n < 2:
            return
        sub = CDP(
            d,
            n_neighbors=self.n_neighbors,
            tau=self.tau_,
            tau_scale="absolute",
            geodesic=self.geodesic,
            n_landmarks=self.n_landmarks,
            truncation_quantile=self.truncation_quantile,
            reliability=self.reliability,
            on_unidentified="nan",
            on_disconnected="ignore",
            random_state=rs.randint(np.iinfo(np.int32).max),
            n_jobs=self.n_jobs,
        )
        sub.fit(A)
        if sub.n_graph_components_ > 1 and self.on_disconnected != "ignore":
            msg = (
                f"A batch's neighbourhood graph has {sub.n_graph_components_} connected "
                "components; increase batch_size or n_neighbors."
            )
            if self.on_disconnected == "raise":
                raise ValueError(msg)
            warnings.warn(msg, CDPWarning, stacklevel=3)
        pairs = n * (n - 1) // 2
        self._S_sum += sub.detour_operator_ * pairs
        self.n_pairs_seen_ += pairs
        self.n_detour_pairs_ += sub.n_detour_pairs_
        self.n_candidate_pairs_ += sub.n_candidate_pairs_
        self.n_graph_components_ = max(self.n_graph_components_, sub.n_graph_components_)

    def _finish(self, check: bool) -> None:
        q = int(self.n_components)
        S = self._S_sum / max(self.n_pairs_seen_, 1)
        spec = spectrum(S, q)
        self.mean_ = self._x_sum / self.n_samples_seen_
        self.scale_ = None
        self.fill_values_ = None
        self.detour_operator_ = S
        self.all_eigenvalues_ = spec.eigenvalues
        self.eigenvalues_ = spec.eigenvalues[:q].copy()
        trace = float(np.trace(S))
        self.explained_detour_ratio_ = self.eigenvalues_ / trace if trace > 0 else np.zeros(q)
        self.eigengap_ = spec.eigengap
        self.identification_ = spec.status
        self.components_ = spec.eigenvectors[:, :q].T.copy()
        self.n_components_ = q
        self._n_features_out = q
        self.graph_ = None
        self.pairs_ = None
        self.tau_path_ = None
        self.landmarks_ = None
        self.rho_cutoff_ = None
        if check and not spec.identified:
            msg = (
                f"MiniBatchCDP could not identify a unique {q}-dimensional subspace after "
                f"{self.n_batches_seen_} batch(es): {_STATUS_TEXT[spec.status]}."
            )
            if self.on_unidentified == "raise":
                raise UnidentifiedProjectionError(msg, spec.status, spec.eigenvalues)
            if self.on_unidentified == "warn":
                warnings.warn(msg, UnidentifiedProjectionWarning, stacklevel=3)
            else:
                self.components_[:] = np.nan
