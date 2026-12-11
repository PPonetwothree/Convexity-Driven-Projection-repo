"""Detour coefficients, the CDP operator and its spectral identification.

Notation follows the accompanying manuscript. For a pair of points ``(i, j)``
with Euclidean distance ``delta`` and graph distance ``rho``, the detour
coefficient is ``c = 1 - delta / rho`` when ``delta <= tau`` and zero
otherwise. The CDP operator is

    S = (1 / N) * sum_{i<j} c_ij * u_ij u_ij^T,   u_ij = (x_i - x_j) / delta_ij,

with ``N = n (n - 1) / 2``, and the projection directions are its leading
eigenvectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

#: Coefficients at or below this value are treated as numerical zero.
EPSILON_NUM = 1e-12
SPECTRAL_ABSOLUTE_TOLERANCE = 1e-15
SPECTRAL_RELATIVE_TOLERANCE = 1e-10


@dataclass(frozen=True)
class DetourPairs:
    """Candidate pairs examined by CDP and their detour weights.

    Every array has one entry per unordered pair ``i < j`` whose Euclidean
    distance is at most ``tau``. ``weight`` is the coefficient that enters the
    operator (zero for pairs that are graph edges, disconnected, duplicated,
    truncated or numerically negligible).
    """

    i: IntArray
    j: IntArray
    euclidean: FloatArray
    geodesic: FloatArray
    weight: FloatArray

    def __len__(self) -> int:
        return len(self.i)

    @property
    def detour_ratio(self) -> FloatArray:
        """``geodesic / euclidean``: how much longer the walk is than the chord."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.geodesic / self.euclidean

    def admissible(self) -> "DetourPairs":
        """Only the pairs with a strictly positive weight."""
        m = self.weight > 0
        return DetourPairs(self.i[m], self.j[m], self.euclidean[m], self.geodesic[m], self.weight[m])

    def strongest(self, n: int = 30) -> "DetourPairs":
        """The ``n`` pairs with the largest positive weights, strongest first."""
        pos = np.flatnonzero(self.weight > 0)
        top = pos[np.argsort(-self.weight[pos], kind="stable")[: max(0, int(n))]]
        return DetourPairs(self.i[top], self.j[top], self.euclidean[top], self.geodesic[top], self.weight[top])


def detour_coefficients(
    delta: FloatArray,
    rho: FloatArray,
    tau: float,
    edge: Optional[NDArray[np.bool_]] = None,
    reliability: Optional[FloatArray] = None,
) -> FloatArray:
    """Detour weights ``c = 1 - delta / rho`` for pairs with ``delta <= tau``.

    Pairs with a zero or non-finite graph distance, duplicated points, graph
    edges and negligible weights receive zero.
    """
    valid = np.isfinite(rho) & (rho > 0) & (delta > 0)
    bad = valid & (rho < delta - 64 * np.finfo(float).eps * np.maximum(1, delta))
    if bad.any():
        raise ValueError(
            "A graph distance is smaller than the corresponding Euclidean "
            "distance; the neighbourhood graph must use Euclidean edge weights."
        )
    r = np.ones_like(delta)
    r[valid] = np.clip(delta[valid] / rho[valid], 0.0, 1.0)
    c = np.where(valid & (delta <= tau), 1.0 - r, 0.0)
    if reliability is not None:
        c = c * reliability
    if edge is not None:
        c[edge] = 0.0
    c[c <= EPSILON_NUM] = 0.0
    return c


def accumulate_operator(X: FloatArray, i: IntArray, j: IntArray, c: FloatArray) -> FloatArray:
    """Return ``S`` for the given pairs and weights (normalised by ``n(n-1)/2``)."""
    n, d = X.shape
    S = np.zeros((d, d))
    m = c > 0
    i, j, c = i[m], j[m], c[m]
    step = max(1, (1 << 22) // max(d, 1))
    for s in range(0, len(i), step):
        diff = X[i[s : s + step]] - X[j[s : s + step]]
        norm = np.linalg.norm(diff, axis=1)
        norm[norm == 0] = 1.0  # coincident points contribute nothing
        U = diff / norm[:, None]
        S += (U * c[s : s + step, None]).T @ U
    S /= max(n * (n - 1) // 2, 1)
    return (S + S.T) / 2


@dataclass
class Spectrum:
    eigenvalues: FloatArray
    eigenvectors: FloatArray
    eigengap: float
    status: str
    tolerance: float
    extras: dict = field(default_factory=dict)

    @property
    def identified(self) -> bool:
        return self.status == "identified"


def spectrum(S: FloatArray, q: int) -> Spectrum:
    """Eigen-decompose ``S`` and decide whether its top-``q`` subspace is identified."""
    eig, V = np.linalg.eigh((S + S.T) / 2)
    eig, V = eig[::-1], V[:, ::-1]
    scale = max(abs(eig[0]), abs(eig[-1])) if len(eig) else 0.0
    tol = max(SPECTRAL_ABSOLUTE_TOLERANCE, SPECTRAL_RELATIVE_TOLERANCE * scale)
    gap = float(eig[q - 1] - eig[q]) if len(eig) > q else float("inf")
    if scale <= SPECTRAL_ABSOLUTE_TOLERANCE:
        status = "zero_operator"
    elif eig[q - 1] <= tol:
        status = "rank_below_q"
    elif len(eig) > q and gap <= tol:
        status = "unseparated"
    else:
        status = "identified"
    # Deterministic signs: largest-magnitude loading of each vector is positive.
    pivot = np.argmax(np.abs(V), axis=0)
    signs = np.sign(V[pivot, np.arange(V.shape[1])])
    signs[signs == 0] = 1
    return Spectrum(eig, V * signs, gap, status, tol)


def density_reliability(knn_dist: FloatArray) -> FloatArray:
    """Endpoint scores that down-weight points in sparse regions."""
    if knn_dist.shape[1] == 0:
        return np.ones(knn_dist.shape[0])
    h = knn_dist[:, -1]
    return np.minimum(1.0, np.median(h) / np.maximum(h, 1e-12))


def mutual_reliability(knn_idx: IntArray) -> FloatArray:
    """Fraction of each point's neighbours that list it as a neighbour too."""
    n, k = knn_idx.shape
    if k == 0:
        return np.ones(n)
    from scipy.sparse import csr_matrix

    A = csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), knn_idx.ravel())), shape=(n, n))
    return np.asarray(A.multiply(A.T).sum(axis=1)).ravel() / k
