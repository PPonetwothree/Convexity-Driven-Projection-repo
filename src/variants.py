import numpy as np
from scipy.sparse.csgraph import dijkstra

from src.cdp import (
    build_knn_graph,
    compute_graph_distances,
)


def _eigendecompose_cdp_matrix(S, X, q):
    """
    Eigendecompose a CDP structure matrix and return projection details.
    """
    S = 0.5 * (S + S.T)

    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(eigvals)[::-1]

    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    Vq = eigvecs[:, :q]
    Y = X @ Vq

    return eigvals, eigvecs, Vq, Y


def _cdp_from_distance_matrix(X, rho, q=2, tau=0.10):
    """
    Build CDP from a supplied graph-distance matrix.

    This uses candidate-pair normalization:
        denominator = n(n-1)/2
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape

    iu, ju = np.triu_indices(n, k=1)
    N_pairs = len(iu)

    diff = X[iu] - X[ju]
    delta = np.linalg.norm(diff, axis=1)
    graph_dist = rho[iu, ju]

    valid = np.isfinite(graph_dist) & (graph_dist > 1e-12) & (delta > 1e-12)

    r = np.ones_like(delta)
    r[valid] = delta[valid] / graph_dist[valid]

    admissible = valid & (delta <= tau) & (r > 0.0) & (r < 1.0)

    S = np.zeros((d, d), dtype=float)

    if np.any(admissible):
        U = diff[admissible] / delta[admissible, None]
        weights = 1.0 - r[admissible]

        S = (U * weights[:, None]).T @ U
        S = S / N_pairs

    eigvals, eigvecs, Vq, Y = _eigendecompose_cdp_matrix(S, X, q)

    return {
        "S": S,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "Vq": Vq,
        "Y": Y,
        "N_pairs": N_pairs,
        "n_admissible": int(np.sum(admissible)),
        "p_admissible": float(np.sum(admissible) / N_pairs),
        "trace": float(np.trace(S)),
        "admissible": admissible,
        "r": r,
    }


def sparse_graph_cdp(
    X,
    q=2,
    knn=15,
    tau=0.10,
    knn_sparse=9,
):
    """
    Sparse-graph CDP using a sparser neighborhood graph.

    Exact CDP computes weighted shortest paths on the primary kNN graph.
    Sparse-graph CDP constructs a second symmetrized kNN graph with
    k_s < k and computes exact weighted shortest paths on that graph.
    No separate shortest-path approximation algorithm or tolerance is used.
    """
    X = np.asarray(X, dtype=float)

    knn_sparse = min(knn_sparse, knn)
    knn_sparse = max(2, knn_sparse)

    G_sparse = build_knn_graph(X, knn=knn_sparse)
    rho_sparse = compute_graph_distances(G_sparse)

    result = _cdp_from_distance_matrix(
        X,
        rho_sparse,
        q=q,
        tau=tau,
    )

    result["knn_reference"] = knn
    result["knn_sparse"] = knn_sparse

    return result

def truncated_pair_cdp(
    X,
    q=2,
    knn=15,
    tau=0.10,
    rho_quantile=0.50,
):
    """
    Truncated-pair CDP.

    This computes exact graph distances, forms the usual admissible detour
    pairs, and then retains only the shorter graph-radius portion of those
    admissible pairs.

    Difference from sparse-graph CDP:
    - Sparse-graph CDP changes the neighborhood graph before exact shortest paths are computed.
    - Truncated-pair CDP keeps the reference graph and exact distances but filters contributing pairs.
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape

    G = build_knn_graph(X, knn=knn)
    rho = compute_graph_distances(G)

    iu, ju = np.triu_indices(n, k=1)
    N_pairs = len(iu)

    diff = X[iu] - X[ju]
    delta = np.linalg.norm(diff, axis=1)
    graph_dist = rho[iu, ju]

    valid = np.isfinite(graph_dist) & (graph_dist > 1e-12) & (delta > 1e-12)

    r = np.ones_like(delta)
    r[valid] = delta[valid] / graph_dist[valid]

    base_admissible = valid & (delta <= tau) & (r > 0.0) & (r < 1.0)

    if np.any(base_admissible):
        cutoff = np.quantile(graph_dist[base_admissible], rho_quantile)
        admissible = base_admissible & (graph_dist <= cutoff)
    else:
        cutoff = np.nan
        admissible = base_admissible

    S = np.zeros((d, d), dtype=float)

    if np.any(admissible):
        U = diff[admissible] / delta[admissible, None]
        weights = 1.0 - r[admissible]

        S = (U * weights[:, None]).T @ U
        S = S / N_pairs

    eigvals, eigvecs, Vq, Y = _eigendecompose_cdp_matrix(S, X, q)

    return {
        "S": S,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "Vq": Vq,
        "Y": Y,
        "N_pairs": N_pairs,
        "n_admissible": int(np.sum(admissible)),
        "p_admissible": float(np.sum(admissible) / N_pairs),
        "trace": float(np.trace(S)),
        "rho_cutoff": float(cutoff) if np.isfinite(cutoff) else np.nan,
        "base_n_admissible": int(np.sum(base_admissible)),
        "retained_fraction": (
            float(np.sum(admissible) / np.sum(base_admissible))
            if np.sum(base_admissible) > 0
            else np.nan
        ),
    }

def landmark_cdp(
    X,
    q=2,
    knn=15,
    tau=0.10,
    n_landmarks=100,
    seed=0,
):
    """
    Landmark CDP.

    This uses landmark-mediated graph distances:

        rho_L(i,j) = min_l rho(i,l) + rho(l,j)

    This is the landmark approximation described separately from sparse-graph CDP.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]

    rng = np.random.default_rng(seed)
    n_landmarks = min(n_landmarks, n)

    landmarks = rng.choice(n, size=n_landmarks, replace=False)

    G = build_knn_graph(X, knn=knn)

    dist_landmarks = dijkstra(
        G,
        directed=False,
        indices=landmarks,
        unweighted=False,
    )

    rho_landmark = np.full((n, n), np.inf, dtype=float)

    for ell in range(n_landmarks):
        dvec = dist_landmarks[ell]
        rho_landmark = np.minimum(
            rho_landmark,
            dvec[:, None] + dvec[None, :],
        )

    result = _cdp_from_distance_matrix(
        X,
        rho_landmark,
        q=q,
        tau=tau,
    )

    result["n_landmarks"] = n_landmarks

    return result