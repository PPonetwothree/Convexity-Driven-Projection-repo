import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import NearestNeighbors


def build_knn_graph(X, knn=15):
    """
    Build a symmetrized weighted kNN graph with Euclidean edge weights.

    If an edge appears multiple times, keep the smallest Euclidean weight
    rather than summing duplicate sparse entries.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]

    knn_eff = min(knn + 1, n)

    nn = NearestNeighbors(
        n_neighbors=knn_eff,
        metric="euclidean",
    )
    nn.fit(X)

    distances, indices = nn.kneighbors(X)

    edge_weights = {}

    for i in range(n):
        for dist, j in zip(distances[i, 1:], indices[i, 1:]):
            i = int(i)
            j = int(j)
            dist = float(dist)

            if i == j:
                continue

            # Store both directions explicitly.
            for a, b in [(i, j), (j, i)]:
                key = (a, b)
                if key not in edge_weights:
                    edge_weights[key] = dist
                else:
                    edge_weights[key] = min(edge_weights[key], dist)

    rows = []
    cols = []
    data = []

    for (i, j), dist in edge_weights.items():
        rows.append(i)
        cols.append(j)
        data.append(dist)

    G = csr_matrix(
        (data, (rows, cols)),
        shape=(n, n),
    )

    return G

def compute_graph_distances(G):
    """
    Dense all-pairs graph shortest-path distance matrix.
    Suitable for the controlled paper experiments.
    """
    return shortest_path(G, directed=False, unweighted=False)


def exact_cdp(
    X,
    q=2,
    knn=15,
    tau=0.10,
    return_details=True,
):
    """
    Exact CDP using candidate-pair normalization.

    Important:
    The matrix is divided by N_pairs = n(n-1)/2, not by the number
    of admissible pairs. This matches the current paper formulation.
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

    admissible = valid & (delta <= tau) & (r > 0.0) & (r < 1.0)

    S = np.zeros((d, d), dtype=float)

    if np.any(admissible):
        U = diff[admissible] / delta[admissible, None]
        weights = 1.0 - r[admissible]

        # Candidate-pair normalization
        S = (U * weights[:, None]).T @ U
        S = S / N_pairs

    # Symmetrize for numerical safety
    S = 0.5 * (S + S.T)

    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    Vq = eigvecs[:, :q]
    Y = X @ Vq

    if not return_details:
        return Y

    details = {
        "S": S,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "Vq": Vq,
        "Y": Y,
        "N_pairs": N_pairs,
        "n_admissible": int(np.sum(admissible)),
        "p_admissible": float(np.sum(admissible) / N_pairs),
        "trace": float(np.trace(S)),
        "iu": iu,
        "ju": ju,
        "delta": delta,
        "rho": graph_dist,
        "r": r,
        "admissible": admissible,
        "knn": knn,
        "tau": tau,
    }

    return details


def eigengap(eigvals, q=2):
    """
    Eigengap lambda_q - lambda_{q+1}; q is mathematical dimension.
    """
    if len(eigvals) <= q:
        return np.nan
    return float(eigvals[q - 1] - eigvals[q])


def relative_eigengap(eigvals, q=2):
    gap = eigengap(eigvals, q=q)
    denom = max(float(eigvals[q - 1]), 1e-12)
    return float(gap / denom)