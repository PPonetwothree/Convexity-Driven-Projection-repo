import inspect
import numpy as np
from src.cdp.config import CFG

from sklearn.decomposition import PCA
from sklearn.random_projection import GaussianRandomProjection
from sklearn.manifold import Isomap
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.manifold import SpectralEmbedding
from sklearn.manifold import TSNE

from src.cdp.cdp import exact_cdp


def _safe_tsne(X, seed=0):
    """
    Run t-SNE with compatibility across scikit-learn versions.
    """
    kwargs = {
        "n_components": 2,
        "perplexity": CFG["baseline_settings"]["tsne_perplexity"],
        "learning_rate": CFG["baseline_settings"]["tsne_learning_rate"],
        "init": CFG["baseline_settings"]["tsne_init"],
        "random_state": seed,
    }

    sig = inspect.signature(TSNE)
    if "max_iter" in sig.parameters:
        kwargs["max_iter"] = CFG["baseline_settings"]["tsne_max_iter"]
    else:
        kwargs["n_iter"] = CFG["baseline_settings"]["tsne_max_iter"]

    model = TSNE(**kwargs)
    return model.fit_transform(X)


def _safe_umap(X, seed=0):
    """
    Run UMAP if umap-learn is installed.
    """
    try:
        import umap
    except ImportError as exc:
        raise ImportError(
            "UMAP is not installed. Install with: pip install umap-learn"
        ) from exc

    model = umap.UMAP(
        n_components=2,
        n_neighbors=CFG["knn"],
        min_dist=CFG["baseline_settings"]["umap_min_dist"],
        metric="euclidean",
        random_state=seed,
    )

    return model.fit_transform(X)


def run_baseline_method(
    X,
    method,
    seed=0,
    q=2,
    knn=15,
    tau=0.10,
):
    """
    Fit one baseline method and return 2D coordinates.
    """
    X = np.asarray(X, dtype=float)

    if method == "PCA":
        return PCA(n_components=q).fit_transform(X)

    if method == "Random projection":
        return GaussianRandomProjection(
            n_components=q,
            random_state=seed,
        ).fit_transform(X)

    if method == "Isomap":
        return Isomap(
            n_neighbors=knn,
            n_components=q,
        ).fit_transform(X)

    if method == "LLE":
        return LocallyLinearEmbedding(
            n_neighbors=knn,
            n_components=q,
            method=CFG["baseline_settings"]["lle_method"],
            eigen_solver=CFG["baseline_settings"]["lle_eigen_solver"],
            random_state=seed,
        ).fit_transform(X)

    if method == "Laplacian eigenmaps":
        return SpectralEmbedding(
            n_components=q,
            n_neighbors=knn,
            random_state=seed,
            affinity="nearest_neighbors",
        ).fit_transform(X)

    if method == "UMAP":
        return _safe_umap(X, seed=seed)

    if method == "t-SNE":
        return _safe_tsne(X, seed=seed)

    if method == "CDP":
        fit = exact_cdp(
            X,
            q=q,
            knn=knn,
            tau=tau,
            return_details=True,
        )
        return fit["Y"]

    raise ValueError(f"Unknown method: {method}")