"""
Create Fig. 7.4: representative 2D projections for CDP and baseline methods.

This script generates one representative run using the frozen benchmark,
preprocessing, and method settings.

Expected output:
    paper_outputs/figures/Fig07_4_representative_projections.pdf
"""

from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PAPER_FIGURES_DIR, FIGURE_FILES, DAMB_MAIN, Q_MAIN, TAU_MAIN, KNN_MAIN
from src.benchmarks import generate_benchmark
from src.baselines import run_baseline_method


BENCHMARKS_FOR_FIG = [
    "annulus",
    "two_room_layout",
    "punctured_swiss_roll",
]

BENCHMARK_DISPLAY = {
    "annulus": "Annulus",
    "two_room_layout": "Two-room layout",
    "punctured_swiss_roll": "Punctured Swiss roll",
}

METHODS = [
    "PCA",
    "Random projection",
    "Isomap",
    "LLE",
    "Laplacian eigenmaps",
    "UMAP",
    "t-SNE",
    "CDP",
]

METHOD_DISPLAY = {
    "PCA": "PCA",
    "Random projection": "Rand. proj.",
    "Isomap": "Isomap",
    "LLE": "LLE",
    "Laplacian eigenmaps": "Lap. eig.",
    "UMAP": "UMAP",
    "t-SNE": "t-SNE",
    "CDP": "CDP",
}


def normalize_plot(Y):
    """
    Center and scale a 2D embedding for visual comparison only.
    """
    Y = np.asarray(Y, dtype=float)

    if Y.shape[1] > 2:
        Y = Y[:, :2]

    Y = Y - Y.mean(axis=0, keepdims=True)

    scale = np.max(np.linalg.norm(Y, axis=1))
    if scale > 1e-12:
        Y = Y / scale

    return Y


def make_fig05():
    n = 1000
    seed = 42

    nrows = len(BENCHMARKS_FOR_FIG)
    ncols = len(METHODS)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(1.75 * ncols, 1.85 * nrows),
        squeeze=False,
    )

    for row_idx, benchmark in enumerate(BENCHMARKS_FOR_FIG):
        Xcanon, X = generate_benchmark(
    name=benchmark,
    n=n,
    seed=seed,
    damb=DAMB_MAIN,
)

        # Colour points by first canonical coordinate.
        colour = Xcanon[:, 0]

        for col_idx, method in enumerate(METHODS):
            ax = axes[row_idx, col_idx]

            try:
                Y = run_baseline_method(
                    method=method,
                    X=X,
                    q=Q_MAIN,
                    knn=KNN_MAIN,
                    tau=TAU_MAIN,
                    seed=seed,
                )

                Y = normalize_plot(Y)

                ax.scatter(
                    Y[:, 0],
                    Y[:, 1],
                    c=colour,
                    s=3,
                    alpha=0.85,
                    linewidths=0,
                )

            except Exception as exc:
                ax.text(
                    0.5,
                    0.5,
                    "Failed",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8,
                )
                print(f"WARNING: {method} failed on {benchmark}: {exc}")

            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("auto")

            if row_idx == 0:
                ax.set_title(METHOD_DISPLAY[method], fontsize=8)

            if col_idx == 0:
                ax.set_ylabel(BENCHMARK_DISPLAY[benchmark], fontsize=8)

    fig.tight_layout()

    out_path = PAPER_FIGURES_DIR / FIGURE_FILES["fig05"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved Fig. 7.4 to: {out_path}")


if __name__ == "__main__":
    make_fig05()