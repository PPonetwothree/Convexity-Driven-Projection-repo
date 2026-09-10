from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DAMB_MAIN, Q_MAIN, TAU_MAIN, KNN_MAIN
from src.benchmarks import generate_benchmark
from src.baselines import run_baseline_method


def normalize(Y):
    Y = np.asarray(Y, dtype=float)
    Y = Y - Y.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(Y, axis=1))
    if scale > 1e-12:
        Y = Y / scale
    return Y


for benchmark in [
    "annulus",
    "u_shaped_domain",
    "two_room_layout",
    "punctured_swiss_roll",
    "torus",
    "warehouse_layout",
]:
    X, Xcanon = generate_benchmark(
        name=benchmark,
        n=1000,
        seed=42,
        damb=DAMB_MAIN,
    )

    Y_pca = run_baseline_method(
        X=X,
        method="PCA",
        seed=42,
        q=Q_MAIN,
        knn=KNN_MAIN,
        tau=TAU_MAIN,
    )

    Y_cdp = run_baseline_method(
        X=X,
        method="CDP",
        seed=42,
        q=Q_MAIN,
        knn=KNN_MAIN,
        tau=TAU_MAIN,
    )

    Y_pca = normalize(Y_pca)
    Y_cdp = normalize(Y_cdp)

    direct_diff = np.linalg.norm(Y_pca - Y_cdp)

    # Compare pairwise distances, because embeddings may differ by rotation/sign.
    rng = np.random.default_rng(2026)
    i = rng.integers(0, len(X), size=5000)
    j = rng.integers(0, len(X), size=5000)

    d_pca = np.linalg.norm(Y_pca[i] - Y_pca[j], axis=1)
    d_cdp = np.linalg.norm(Y_cdp[i] - Y_cdp[j], axis=1)

    pairwise_diff = np.mean(np.abs(d_pca - d_cdp))

    print(
        f"{benchmark:22s} "
        f"direct_diff={direct_diff:.6f} "
        f"pairwise_dist_diff={pairwise_diff:.8f}"
    )