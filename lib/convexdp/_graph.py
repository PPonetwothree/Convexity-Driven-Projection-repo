"""Neighbourhood graphs, candidate pairs and graph (geodesic) distances."""

from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from sklearn.neighbors import NearestNeighbors

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

# Default working-memory budget (in float64 entries) for dense temporary blocks.
_BLOCK_ENTRIES = 1 << 23  # 8.4M floats = 64 MiB


def knn_indices(
    X: FloatArray, n_neighbors: int, n_jobs: Optional[int] = None
) -> Tuple[IntArray, FloatArray]:
    """Return the ``k`` nearest neighbours of every point, excluding itself.

    The point itself is removed by identity rather than by position, so that
    exact duplicate points are still connected to each other.
    """
    n = X.shape[0]
    k = min(n_neighbors, n - 1)
    if k < 1:
        return np.empty((n, 0), dtype=np.intp), np.empty((n, 0))
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=n_jobs).fit(X)
    idx = nn.kneighbors(X, return_distance=False)
    is_self = idx == np.arange(n)[:, None]
    # Rows where duplicates pushed the point itself out of its own list:
    # drop the farthest neighbour instead.
    missing = ~is_self.any(axis=1)
    is_self[missing, -1] = True
    idx = idx[~is_self].reshape(n, k).astype(np.intp)
    dist = np.linalg.norm(X[:, None, :] - X[idx], axis=2)
    return idx, dist


def knn_graph(idx: IntArray, dist: FloatArray) -> csr_matrix:
    """Symmetric, Euclidean-weighted k-NN graph from neighbour lists.

    Zero-length edges between duplicate points are stored explicitly so that
    graph algorithms treat them as edges.
    """
    n, k = idx.shape
    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    w = dist.ravel()
    r = np.concatenate([rows, cols])
    c = np.concatenate([cols, rows])
    w = np.concatenate([w, w])
    keys, first = np.unique(r.astype(np.int64) * n + c, return_index=True)
    G = csr_matrix((w[first], (keys // n, keys % n)), shape=(n, n))
    G.has_canonical_format = True
    return G


def n_graph_components(G: csr_matrix) -> int:
    return int(connected_components(G, directed=False)[0])


def is_edge(G: csr_matrix, i: IntArray, j: IntArray) -> NDArray[np.bool_]:
    """Whether each pair ``(i[t], j[t])`` is a stored edge of ``G``."""
    if G.nnz == 0 or len(i) == 0:
        return np.zeros(len(i), dtype=bool)
    n = G.shape[0]
    coo = G.tocoo()
    edge_keys = np.sort(coo.row.astype(np.int64) * n + coo.col)
    keys = i.astype(np.int64) * n + j
    pos = np.minimum(np.searchsorted(edge_keys, keys), len(edge_keys) - 1)
    return edge_keys[pos] == keys


def radius_pairs(X: FloatArray, radius: float, n_jobs: Optional[int] = None) -> Tuple[IntArray, IntArray]:
    """All unordered pairs ``i < j`` with Euclidean distance ``<= radius``."""
    n = X.shape[0]
    if n < 2 or radius <= 0:
        e = np.empty(0, dtype=np.intp)
        return e, e
    nn = NearestNeighbors(radius=radius, n_jobs=n_jobs).fit(X)
    A = nn.radius_neighbors_graph(X, mode="connectivity").tocoo()
    keep = A.row < A.col
    i = A.row[keep].astype(np.intp)
    j = A.col[keep].astype(np.intp)
    order = np.lexsort((j, i))
    return i[order], j[order]


def all_pairs(n: int) -> Iterator[Tuple[IntArray, IntArray]]:
    """Yield every unordered pair ``i < j`` in memory-bounded blocks."""
    step = max(1, _BLOCK_ENTRIES // max(n, 1))
    for start in range(0, n - 1, step):
        rows = np.arange(start, min(start + step, n - 1))
        i = np.repeat(rows, n - 1 - rows)
        j = np.concatenate([np.arange(r + 1, n) for r in rows]) if len(rows) else rows
        yield i.astype(np.intp), j.astype(np.intp)


def diameter(X: FloatArray) -> float:
    """Exact maximum pairwise Euclidean distance, computed in bounded memory."""
    n = X.shape[0]
    if n < 2:
        return 0.0
    # Centre first: the Gram-matrix formula below loses precision to
    # cancellation when the data carry a large common offset.
    X = X - X.mean(axis=0)
    sq = np.einsum("ij,ij->i", X, X)
    best = 0.0
    step = max(1, _BLOCK_ENTRIES // n)
    for s in range(0, n, step):
        B = X[s : s + step]
        d2 = sq[s : s + step, None] + sq[None, :] - 2.0 * (B @ X.T)
        best = max(best, float(d2.max()))
    return float(np.sqrt(max(best, 0.0)))


def _pair_block(G: csr_matrix, block: IntArray, counts: IntArray, targets: IntArray) -> FloatArray:
    """Distances from each source in ``block`` to its own targets."""
    D = dijkstra(G, directed=False, indices=block)
    row = np.repeat(np.arange(len(block)), counts)
    return D[row, targets]


def exact_pair_distances(
    G: csr_matrix, i: IntArray, j: IntArray, n_jobs: Optional[int] = None
) -> FloatArray:
    """Exact shortest-path distances for the given pairs.

    Dijkstra is run from the distinct sources in blocks, so memory stays at
    ``O(block * n)`` rather than ``O(n**2)``. With ``n_jobs`` other than
    ``None`` or ``1``, the blocks are shared out over worker processes; the
    distances are identical either way.
    """
    n = G.shape[0]
    out = np.empty(len(i))
    if len(i) == 0:
        return out
    order = np.argsort(i, kind="stable")
    si, sj = i[order], j[order]
    sources, starts = np.unique(si, return_index=True)
    starts = np.append(starts, len(si))
    counts = np.diff(starts)
    step = max(1, _BLOCK_ENTRIES // max(n, 1))
    workers = _effective_jobs(n_jobs)
    if workers > 1 and len(sources) > 1:
        # Smaller blocks so that every worker gets several.
        step = max(1, min(step, -(-len(sources) // (4 * workers))))
    blocks = [(b, min(b + step, len(sources))) for b in range(0, len(sources), step)]
    if workers > 1 and len(blocks) > 1:
        from joblib import Parallel, delayed

        parts = Parallel(n_jobs=workers)(
            delayed(_pair_block)(G, sources[a:b], counts[a:b], sj[starts[a] : starts[b]])
            for a, b in blocks
        )
        for (a, b), vals in zip(blocks, parts):
            out[order[starts[a] : starts[b]]] = vals
        return out
    for a, b in blocks:
        out[order[starts[a] : starts[b]]] = _pair_block(
            G, sources[a:b], counts[a:b], sj[starts[a] : starts[b]]
        )
    return out


def _effective_jobs(n_jobs: Optional[int]) -> int:
    if n_jobs is None or n_jobs == 1:
        return 1
    from joblib import cpu_count

    return max(1, cpu_count() + 1 + n_jobs if n_jobs < 0 else n_jobs)


def landmark_pair_distances(
    G: csr_matrix, i: IntArray, j: IntArray, landmarks: IntArray
) -> FloatArray:
    """Landmark upper bound ``min_l rho(i, l) + rho(l, j)`` for the given pairs."""
    D = dijkstra(G, directed=False, indices=landmarks)
    out = np.empty(len(i))
    step = max(1, _BLOCK_ENTRIES // max(len(landmarks), 1))
    for s in range(0, len(i), step):
        a, b = i[s : s + step], j[s : s + step]
        out[s : s + step] = (D[:, a] + D[:, b]).min(axis=0)
    return out
