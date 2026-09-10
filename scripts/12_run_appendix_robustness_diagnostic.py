from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import subspace_angles
from sklearn.neighbors import NearestNeighbors

from src.config import (
    BENCHMARKS,
    BENCHMARK_DISPLAY_NAMES,
    DAMB_MAIN,
    Q_MAIN,
    KNN_MAIN,
    TAU_MAIN,
    SEEDS_10,
)
from src.benchmarks import generate_benchmark
from src.cdp import build_knn_graph


RESULTS_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
PAPER_TABLES_DIR = PROJECT_ROOT / "paper_outputs" / "tables"


def choose_lifted_data(result):
    """
    Some versions of generate_benchmark return (X, Xcanon);
    older versions may return (Xcanon, X). Choose the array with damb columns.
    """

    A, B = result

    if A.shape[1] == DAMB_MAIN:
        return A

    if B.shape[1] == DAMB_MAIN:
        return B

    return A


def local_noise_scale(X, knn):
    """
    Use the median kNN radius as a geometry-aware noise scale.
    This keeps the noise level comparable across normalized benchmarks.
    """

    nbrs = NearestNeighbors(n_neighbors=knn + 1).fit(X)
    distances, _ = nbrs.kneighbors(X)

    # Column 0 is distance to itself.
    kth_distances = distances[:, -1]
    return float(np.median(kth_distances))


def add_gaussian_noise(X, rng, sigma_factor=0.15, knn=15):
    """
    Add isotropic Gaussian noise scaled by the median local kNN radius.
    sigma_factor=0.15 means noise standard deviation is 15% of median kNN radius.
    """

    scale = local_noise_scale(X, knn=knn)
    sigma = sigma_factor * scale
    return X + rng.normal(loc=0.0, scale=sigma, size=X.shape), sigma


def local_reciprocity_scores(X, knn):
    """
    Reliability score based on mutual-neighbour stability.

    score_i = fraction of i's k nearest neighbours j such that
              i is also among j's k nearest neighbours.
    """

    nbrs = NearestNeighbors(n_neighbors=knn + 1).fit(X)
    _, indices = nbrs.kneighbors(X)

    # Remove self-neighbour.
    neigh = indices[:, 1:]

    neigh_sets = [set(row.tolist()) for row in neigh]

    scores = np.zeros(X.shape[0], dtype=float)

    for i in range(X.shape[0]):
        count = 0
        for j in neigh[i]:
            if i in neigh_sets[j]:
                count += 1
        scores[i] = count / knn

    return np.clip(scores, 0.0, 1.0)


def local_density_scores(X, knn):
    """
    Reliability score based on local density.

    Points in unusually sparse regions receive smaller reliability.
    The kth-neighbour radius is used as an inverse-density proxy.
    """

    nbrs = NearestNeighbors(n_neighbors=knn + 1).fit(X)
    distances, _ = nbrs.kneighbors(X)

    kth_radius = distances[:, -1]
    median_radius = np.median(kth_radius)

    # Sparse point: large radius -> score below 1.
    scores = median_radius / np.maximum(kth_radius, 1e-12)

    return np.clip(scores, 0.0, 1.0)


def compute_cdp_operator(X, q=2, knn=15, tau=0.10, variant="exact"):
    """
    Compute exact or reliability-weighted CDP operator.

    Variants:
    - exact: ordinary CDP weights
    - mutual_knn: endpoint reliability from mutual-neighbour stability
    - density_corrected: endpoint reliability from local-density scores
    - trimmed: removes the largest 5% detour weights among admissible pairs
    """

    n, d = X.shape
    n_pairs = n * (n - 1) // 2

    G = build_knn_graph(X, knn=knn)
    rho = shortest_path(G, directed=False, unweighted=False)

    delta = squareform(pdist(X, metric="euclidean"))

    iu, ju = np.triu_indices(n, k=1)

    delta_pairs = delta[iu, ju]
    rho_pairs = rho[iu, ju]

    valid = (
        np.isfinite(rho_pairs)
        & (rho_pairs > 1e-12)
        & (delta_pairs > 1e-12)
    )

    r = np.full_like(delta_pairs, fill_value=np.nan, dtype=float)
    r[valid] = delta_pairs[valid] / rho_pairs[valid]

    admissible = valid & (delta_pairs <= tau) & (r > 0.0) & (r < 1.0)

    S = np.zeros((d, d), dtype=float)

    if admissible.sum() == 0:
        eigvals = np.zeros(d)
        eigvecs = np.eye(d)
        V = eigvecs[:, :q]
        return {
            "S": S,
            "eigvals": eigvals,
            "V": V,
            "n_pairs": n_pairs,
            "n_admissible": 0,
            "p_admissible": 0.0,
            "trace": 0.0,
        }

    ia = iu[admissible]
    ja = ju[admissible]

    diff = X[ia] - X[ja]
    norms = np.linalg.norm(diff, axis=1)
    U = diff / np.maximum(norms[:, None], 1e-12)

    r_adm = r[admissible]
    base_weights = 1.0 - r_adm

    if variant == "exact":
        omega = np.ones_like(base_weights)

    elif variant == "mutual_knn":
        scores = local_reciprocity_scores(X, knn=knn)
        omega = np.sqrt(scores[ia] * scores[ja])

    elif variant == "density_corrected":
        scores = local_density_scores(X, knn=knn)
        omega = np.sqrt(scores[ia] * scores[ja])

    elif variant == "trimmed":
        cutoff = np.quantile(base_weights, 0.95)
        omega = (base_weights <= cutoff).astype(float)

    else:
        raise ValueError(f"Unknown variant: {variant}")

    weights = omega * base_weights

    S = (U.T @ (weights[:, None] * U)) / n_pairs

    S = 0.5 * (S + S.T)

    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    V = eigvecs[:, :q]

    return {
        "S": S,
        "eigvals": eigvals,
        "V": V,
        "n_pairs": n_pairs,
        "n_admissible": int(admissible.sum()),
        "p_admissible": float(admissible.sum() / n_pairs),
        "trace": float(np.trace(S)),
    }


def subspace_distance(V_ref, V):
    """
    Principal-angle subspace distance.
    Returns sin of the largest principal angle.
    """

    angles = subspace_angles(V_ref, V)
    return float(np.sin(np.max(angles)))


def relative_operator_error(S_ref, S):
    denom = np.linalg.norm(S_ref, ord=2)
    if denom <= 1e-12:
        return np.nan
    return float(np.linalg.norm(S - S_ref, ord=2) / denom)


def summarize_cell(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return "--"

    med = np.median(values)
    q25 = np.quantile(values, 0.25)
    q75 = np.quantile(values, 0.75)

    return f"{med:.4f} [{q25:.4f}, {q75:.4f}]"


def make_summary_table(raw):
    methods = [
        "Exact CDP",
        "Mutual-kNN CDP",
        "Density-corrected CDP",
        "Trimmed CDP",
    ]

    method_to_col = {
        "Exact CDP": "Exact",
        "Mutual-kNN CDP": "Mutual-kNN",
        "Density-corrected CDP": "Density corrected",
        "Trimmed CDP": "Trimmed",
    }

    rows = []

    for benchmark in BENCHMARKS:
        brow = raw[raw["benchmark"] == benchmark]

        row = {
            "Benchmark": BENCHMARK_DISPLAY_NAMES.get(benchmark, benchmark),
            "Perturbation": "Gaussian noise",
        }

        for method in methods:
            vals = brow[brow["method"] == method]["subspace_error_to_clean"].values
            row[method_to_col[method]] = summarize_cell(vals)

        rows.append(row)

    return pd.DataFrame(rows)


def make_latex_table(summary, output_tex):
    lines = []

    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\caption[Robustness diagnostic under Gaussian noise.]{")
    lines.append(r"Robustness diagnostic under Gaussian coordinate noise. Each entry reports")
    lines.append(r"the median subspace error to the clean exact-CDP subspace, with interquartile")
    lines.append(r"range in brackets, across ten seeds. Smaller values indicate that the noisy")
    lines.append(r"variant remains closer to the clean CDP subspace.")
    lines.append(r"}")
    lines.append(r"\label{tab:app_robustness_diagnostic}")
    lines.append(r"\scriptsize")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\begin{tabular}{llcccc}")
    lines.append(r"\toprule")
    lines.append(
        r"Benchmark & Perturbation & Exact & Mutual-$k$NN & Density corrected & Trimmed \\"
    )
    lines.append(r"\midrule")

    for _, row in summary.iterrows():
        lines.append(
            f"{row['Benchmark']} & "
            f"{row['Perturbation']} & "
            f"{row['Exact']} & "
            f"{row['Mutual-kNN']} & "
            f"{row['Density corrected']} & "
            f"{row['Trimmed']} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    output_tex.write_text("\n".join(lines), encoding="utf-8")


def main():
    n = 1000
    q = Q_MAIN
    knn = KNN_MAIN
    tau = TAU_MAIN
    sigma_factor = 0.15

    variants = [
        ("Exact CDP", "exact"),
        ("Mutual-kNN CDP", "mutual_knn"),
        ("Density-corrected CDP", "density_corrected"),
        ("Trimmed CDP", "trimmed"),
    ]

    raw_rows = []

    print("Appendix robustness diagnostic")
    print(f"n = {n}, q = {q}, knn = {knn}, tau = {tau}")
    print(f"Gaussian noise sigma_factor = {sigma_factor} x median kNN radius")
    print()

    for benchmark in BENCHMARKS:
        print(f"Benchmark: {benchmark}")

        for seed in SEEDS_10:
            rng = np.random.default_rng(seed + 10000)

            X_clean = choose_lifted_data(
                generate_benchmark(
                    benchmark,
                    n=n,
                    seed=seed,
                    damb=DAMB_MAIN,
                )
            )

            clean_fit = compute_cdp_operator(
                X_clean,
                q=q,
                knn=knn,
                tau=tau,
                variant="exact",
            )

            X_noisy, sigma = add_gaussian_noise(
                X_clean,
                rng=rng,
                sigma_factor=sigma_factor,
                knn=knn,
            )

            for method_name, variant_name in variants:
                noisy_fit = compute_cdp_operator(
                    X_noisy,
                    q=q,
                    knn=knn,
                    tau=tau,
                    variant=variant_name,
                )

                dsub = subspace_distance(clean_fit["V"], noisy_fit["V"])
                rel_op = relative_operator_error(clean_fit["S"], noisy_fit["S"])

                trace_clean = clean_fit["trace"]
                if trace_clean > 1e-12:
                    trace_ratio = noisy_fit["trace"] / trace_clean
                else:
                    trace_ratio = np.nan

                raw_rows.append(
                    {
                        "benchmark": benchmark,
                        "benchmark_display": BENCHMARK_DISPLAY_NAMES.get(
                            benchmark, benchmark
                        ),
                        "seed": seed,
                        "n": n,
                        "q": q,
                        "knn": knn,
                        "tau": tau,
                        "perturbation": "gaussian_noise",
                        "sigma_factor": sigma_factor,
                        "sigma": sigma,
                        "method": method_name,
                        "variant": variant_name,
                        "subspace_error_to_clean": dsub,
                        "relative_operator_error_to_clean": rel_op,
                        "trace_clean": clean_fit["trace"],
                        "trace_noisy": noisy_fit["trace"],
                        "trace_ratio": trace_ratio,
                        "p_admissible_clean": clean_fit["p_admissible"],
                        "p_admissible_noisy": noisy_fit["p_admissible"],
                        "n_admissible_clean": clean_fit["n_admissible"],
                        "n_admissible_noisy": noisy_fit["n_admissible"],
                    }
                )

        print("  done")

    raw = pd.DataFrame(raw_rows)

    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    raw_csv = RESULTS_TABLES_DIR / "E7_robustness_diagnostic_raw.csv"
    summary_csv = PAPER_TABLES_DIR / "Appendix_TableA06_robustness_diagnostic.csv"
    summary_tex = PAPER_TABLES_DIR / "Appendix_TableA06_robustness_diagnostic.tex"

    raw.to_csv(raw_csv, index=False)

    summary = make_summary_table(raw)
    summary.to_csv(summary_csv, index=False)
    make_latex_table(summary, summary_tex)

    print()
    print(f"Saved raw: {raw_csv}")
    print(f"Saved summary CSV: {summary_csv}")
    print(f"Saved LaTeX: {summary_tex}")
    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()