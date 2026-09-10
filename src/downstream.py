"""
Downstream task metrics for controlled CDP benchmarks.

The tasks are transductive evaluations on the same controlled point cloud:

1. Route-cost error:
   Measures how well embedding distances approximate graph-shortest-path
   distances on fixed evaluation pairs. Lower is better.

2. Reachability AUC:
   Measures how well embedding distance predicts whether a pair is reachable
   within a graph-distance threshold. Higher is better.

3. Clustering fidelity:
   Measures whether clusters in the embedding agree with benchmark-specific
   geometric region labels. Higher is better.

These metrics are intended for Table 5 in the paper.
"""

from __future__ import annotations

import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score


def normalize_embedding(Y: np.ndarray) -> np.ndarray:
    """
    Centre and scale an embedding for metric evaluation.

    The scaling is only for comparability of distances across methods.
    """
    Y = np.asarray(Y, dtype=float)

    if Y.ndim != 2:
        raise ValueError("Y must be a 2D array.")

    if Y.shape[1] > 2:
        Y = Y[:, :2]

    Y = Y - Y.mean(axis=0, keepdims=True)

    norms = np.linalg.norm(Y, axis=1)
    scale = np.max(norms)

    if scale > 1e-12:
        Y = Y / scale

    return Y


def fixed_eval_pairs(n: int, m_pairs: int = 20000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Draw fixed evaluation pairs with replacement.

    The same benchmark-seed pair set should be used across all methods.
    """
    rng = np.random.default_rng(seed)

    i = rng.integers(0, n, size=m_pairs)
    j = rng.integers(0, n - 1, size=m_pairs)

    # Ensure j != i
    j = j + (j >= i)

    return i, j


def route_cost_error(
    Y: np.ndarray,
    rho: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray],
) -> float:
    """
    Route-cost error between embedding distances and graph-shortest-path distances.

    A single least-squares scale factor is fitted so that the comparison does
    not penalize arbitrary global scaling of the embedding.

    Lower is better.
    """
    Y = normalize_embedding(Y)
    i, j = pairs

    graph_dist = rho[i, j]
    emb_dist = np.linalg.norm(Y[i] - Y[j], axis=1)

    valid = np.isfinite(graph_dist) & (graph_dist > 1e-12)

    if valid.sum() < 10:
        return np.nan

    g = graph_dist[valid]
    e = emb_dist[valid]

    # Normalize graph distances for stable scale
    g = g / np.max(g)

    if np.max(e) > 1e-12:
        e = e / np.max(e)

    # Least-squares scale from embedding distance to graph distance
    denom = float(np.dot(e, e))
    if denom <= 1e-12:
        return np.nan

    alpha = float(np.dot(e, g) / denom)
    pred = alpha * e

    return float(np.mean(np.abs(pred - g)))


def reachability_auc(
    Y: np.ndarray,
    rho: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray],
    threshold_quantile: float = 0.25,
) -> float:
    """
    Reachability prediction AUC.

    A pair is treated as reachable if its graph distance is below a fixed
    quantile of finite graph distances among the evaluation pairs.

    Embedding distance is used as the score, with smaller distance indicating
    higher reachability.

    Higher is better.
    """
    Y = normalize_embedding(Y)
    i, j = pairs

    graph_dist = rho[i, j]
    emb_dist = np.linalg.norm(Y[i] - Y[j], axis=1)

    valid = np.isfinite(graph_dist) & (graph_dist > 1e-12)

    if valid.sum() < 10:
        return np.nan

    g = graph_dist[valid]
    e = emb_dist[valid]

    threshold = np.quantile(g, threshold_quantile)
    labels = (g <= threshold).astype(int)

    # AUC undefined if only one class is present
    if len(np.unique(labels)) < 2:
        return np.nan

    # Smaller embedding distance means more reachable, so score is -distance
    scores = -e

    return float(roc_auc_score(labels, scores))


def benchmark_region_labels(benchmark: str, Xcanon: np.ndarray) -> np.ndarray:
    """
    Construct benchmark-specific geometric region labels.

    These labels are not external ground truth. They are controlled
    benchmark-derived region labels used only for transductive downstream
    evaluation.
    """
    Xcanon = np.asarray(Xcanon, dtype=float)

    if Xcanon.ndim != 2:
        raise ValueError("Xcanon must be a 2D array.")

    x = Xcanon[:, 0]
    y = Xcanon[:, 1] if Xcanon.shape[1] >= 2 else np.zeros_like(x)

    if benchmark == "annulus":
        theta = np.arctan2(y, x)
        labels = np.floor(((theta + np.pi) / (2 * np.pi)) * 4).astype(int)
        return np.clip(labels, 0, 3)

    if benchmark == "u_shaped_domain":
        # Three coarse regions: left arm, bottom/base, right arm.
        x_med = np.median(x)
        y_med = np.median(y)

        labels = np.zeros(len(x), dtype=int)
        labels[(x <= x_med) & (y > y_med)] = 0
        labels[y <= y_med] = 1
        labels[(x > x_med) & (y > y_med)] = 2
        return labels

    if benchmark == "two_room_layout":
        # Left room versus right room.
        return (x > np.median(x)).astype(int)

    if benchmark == "warehouse_layout":
        # Four coarse spatial zones.
        labels = (x > np.median(x)).astype(int) + 2 * (y > np.median(y)).astype(int)
        return labels

    if benchmark == "punctured_swiss_roll":
        # Use the unrolled angular coordinate if available through x-z geometry.
        if Xcanon.shape[1] >= 3:
            z = Xcanon[:, 2]
            theta = np.arctan2(z, x)
        else:
            theta = np.arctan2(y, x)

        labels = np.floor(((theta + np.pi) / (2 * np.pi)) * 4).astype(int)
        return np.clip(labels, 0, 3)

    if benchmark == "torus":
        # Major angular sectors.
        theta = np.arctan2(y, x)
        labels = np.floor(((theta + np.pi) / (2 * np.pi)) * 4).astype(int)
        return np.clip(labels, 0, 3)

    # Fallback: spatial quadrants.
    labels = (x > np.median(x)).astype(int) + 2 * (y > np.median(y)).astype(int)
    return labels


def clustering_fidelity(
    Y: np.ndarray,
    labels: np.ndarray,
    seed: int = 0,
) -> float:
    """
    Clustering fidelity using normalized mutual information.

    K-means is run in the embedding with the number of clusters equal to the
    number of benchmark-derived labels.

    Higher is better.
    """
    Y = normalize_embedding(Y)
    labels = np.asarray(labels)

    unique_labels = np.unique(labels)
    k = len(unique_labels)

    if k < 2:
        return np.nan

    if len(labels) != len(Y):
        raise ValueError("labels and Y must have the same number of rows.")

    model = KMeans(
        n_clusters=k,
        random_state=seed,
        n_init=20,
    )

    pred = model.fit_predict(Y)

    return float(normalized_mutual_info_score(labels, pred))


def downstream_metrics(
    benchmark: str,
    Y: np.ndarray,
    Xcanon: np.ndarray,
    rho: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray],
    seed: int = 0,
) -> dict:
    """
    Compute all downstream metrics for one embedding.
    """
    labels = benchmark_region_labels(benchmark, Xcanon)

    return {
        "route_cost_error": route_cost_error(Y, rho, pairs),
        "reachability_auc": reachability_auc(Y, rho, pairs),
        "clustering_fidelity": clustering_fidelity(Y, labels, seed=seed),
    }