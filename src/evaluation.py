import numpy as np
from sklearn.manifold import trustworthiness

from src.cdp import build_knn_graph, compute_graph_distances


def normalize_embedding(Y):
    """
    Center and scale an embedding to unit diameter.

    This makes projected distances comparable across methods.
    """
    Y = np.asarray(Y, dtype=float)
    Y = Y - np.mean(Y, axis=0, keepdims=True)

    if len(Y) <= 1:
        return Y

    n = Y.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    dist = np.linalg.norm(Y[iu] - Y[ju], axis=1)

    diam = np.max(dist)

    if diam > 1e-12:
        Y = Y / diam

    return Y


def fixed_eval_pairs(n, m_pairs=20000, seed=0):
    """
    Draw fixed evaluation pairs.

    These pairs are drawn before method evaluation and are held fixed
    across all methods for a given benchmark-seed run.
    """
    rng = np.random.default_rng(seed)

    total_pairs = n * (n - 1) // 2
    m_eff = min(m_pairs, total_pairs)

    i = rng.integers(0, n, size=m_eff)
    j = rng.integers(0, n - 1, size=m_eff)
    j = np.where(j >= i, j + 1, j)

    return i, j


def baseline_metrics(
    X,
    Y,
    knn=15,
    tau=0.10,
    m_pairs=20000,
    seed=0,
    shortcut_alpha=0.05,
):
    """
    Compute baseline-comparison metrics for one fitted embedding.

    Metrics reported in Table 4:
    - shortcut_rate
    - detour_error
    - graph_stress
    - trustworthiness

    Shortcut rate is computed on the fixed detour-evaluation pairs using
    a common projected-detour-ratio threshold:

        projected_detour_ratio = ||Y_i - Y_j|| / rho_ij

    A shortcut is counted when projected_detour_ratio <= shortcut_alpha.

    Lower shortcut_rate is better.
    Lower detour_error is better.
    Lower graph_stress is better.
    Higher trustworthiness is better.
    """
    X = np.asarray(X, dtype=float)
    Y = normalize_embedding(Y)

    n = X.shape[0]

    G = build_knn_graph(X, knn=knn)
    rho = compute_graph_distances(G)

    i, j = fixed_eval_pairs(
        n,
        m_pairs=m_pairs,
        seed=seed,
    )

    delta = np.linalg.norm(X[i] - X[j], axis=1)
    graph_dist = rho[i, j]
    ydist = np.linalg.norm(Y[i] - Y[j], axis=1)

    valid = (
        np.isfinite(graph_dist)
        & (graph_dist > 1e-12)
        & (delta > 1e-12)
        & np.isfinite(ydist)
    )

    if not np.any(valid):
        return {
            "shortcut_rate": np.nan,
            "detour_error": np.nan,
            "graph_stress": np.nan,
            "trustworthiness": np.nan,
            "continuity": np.nan,
            "projected_detour_ratio_median": np.nan,
            "projected_detour_ratio_mean": np.nan,
            "n_eval_pairs": len(i),
            "n_detour_pairs": 0,
        }

    delta = delta[valid]
    graph_dist = graph_dist[valid]
    ydist = ydist[valid]

    r = delta / graph_dist

    # Fixed detour-evaluation set.
    detour = (delta <= tau) & (r > 0.0) & (r < 1.0)

    if np.any(detour):
        gd = graph_dist[detour]
        yd = ydist[detour]

        # Projected detour ratio:
        # smaller values mean stronger shortcut collapse in the projection.
        projected_detour_ratio = yd / (gd + 1e-12)

        # Shortcut rate:
        # fraction of true detour pairs that collapse below a fixed threshold.
        # This threshold is common across all methods.
        shortcut_rate = float(
            np.mean(projected_detour_ratio <= shortcut_alpha)
        )

        projected_detour_ratio_median = float(
            np.median(projected_detour_ratio)
        )
        projected_detour_ratio_mean = float(
            np.mean(projected_detour_ratio)
        )

        # Detour error:
        # graph-distance distortion restricted to detour pairs.
        gd_scaled = gd / np.max(gd) if np.max(gd) > 1e-12 else gd
        yd_scaled = yd / np.max(yd) if np.max(yd) > 1e-12 else yd

        detour_error = float(
            np.linalg.norm(yd_scaled - gd_scaled)
            / (np.linalg.norm(gd_scaled) + 1e-12)
        )

    else:
        shortcut_rate = np.nan
        detour_error = np.nan
        projected_detour_ratio_median = np.nan
        projected_detour_ratio_mean = np.nan

    # Graph stress:
    # graph-distance distortion over all fixed valid evaluation pairs.
    gd_all = graph_dist / np.max(graph_dist)

    if np.max(ydist) > 1e-12:
        yd_all = ydist / np.max(ydist)
    else:
        yd_all = ydist

    graph_stress = float(
        np.linalg.norm(yd_all - gd_all)
        / (np.linalg.norm(gd_all) + 1e-12)
    )

    try:
        tw = float(
            trustworthiness(
                X,
                Y,
                n_neighbors=knn,
            )
        )
    except Exception:
        tw = np.nan

    # Continuity is computed as trustworthiness in the reverse direction.
    # It is saved for diagnostics, although Table 4 currently reports trustworthiness.
    try:
        cont = float(
            trustworthiness(
                Y,
                X,
                n_neighbors=knn,
            )
        )
    except Exception:
        cont = np.nan

    return {
        "shortcut_rate": shortcut_rate,
        "detour_error": detour_error,
        "graph_stress": graph_stress,
        "trustworthiness": tw,
        "continuity": cont,
        "projected_detour_ratio_median": projected_detour_ratio_median,
        "projected_detour_ratio_mean": projected_detour_ratio_mean,
        "n_eval_pairs": len(i),
        "n_detour_pairs": int(np.sum(detour)),
    }