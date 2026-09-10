import sys
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import numpy as np
import pandas as pd

from src.config import (
    BENCHMARKS,
    BENCHMARK_DISPLAY_NAMES,
    SEEDS_10,
    DAMB_MAIN,
    Q_MAIN,
    TAU_MAIN,
    KNN_MAIN,
    RAW_TABLE_FILES,
    TABLE_FILES,
    FIGURE_FILES,
    PAPER_FIGURES_DIR,
)

from src.benchmarks import generate_benchmark
from src.cdp import exact_cdp, build_knn_graph, compute_graph_distances
from src.metrics import (
    retention_factor,
    rayleigh_quotient,
    certificate_bounds_from_spectrum,
    additive_certificate_gap,
)
from src.plotting import save_fig03_heldout_retention


def heldout_admissible_pairs(X, knn=15, tau=0.10):
    """
    Build graph only on held-out points and extract held-out admissible pairs.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]

    G = build_knn_graph(X, knn=knn)
    rho = compute_graph_distances(G)

    iu, ju = np.triu_indices(n, k=1)

    diff = X[iu] - X[ju]
    delta = np.linalg.norm(diff, axis=1)
    graph_dist = rho[iu, ju]

    valid = np.isfinite(graph_dist) & (graph_dist > 1e-12) & (delta > 1e-12)

    r = np.ones_like(delta)
    r[valid] = delta[valid] / graph_dist[valid]

    admissible = valid & (delta <= tau) & (r > 0.0) & (r < 1.0)

    if not np.any(admissible):
        return None

    Udir = diff[admissible] / delta[admissible, None]

    return {
        "Udir": Udir,
        "delta": delta[admissible],
        "rho": graph_dist[admissible],
        "r": r[admissible],
        "n_pairs": len(iu),
        "n_admissible": int(np.sum(admissible)),
        "p_admissible": float(np.sum(admissible) / len(iu)),
    }


def run_one(benchmark, seed, n=1000, train_fraction=0.80):
    """
    Fit CDP on training points and evaluate retention certificates
    on held-out points.
    """
    _, X = generate_benchmark(
        benchmark,
        n=n,
        seed=seed,
        damb=DAMB_MAIN,
    )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)

    n_train = int(train_fraction * n)
    train_idx = indices[:n_train]
    cal_idx = indices[n_train:]

    X_train = X[train_idx]
    X_cal = X[cal_idx]

    fit = exact_cdp(
        X_train,
        q=Q_MAIN,
        knn=KNN_MAIN,
        tau=TAU_MAIN,
        return_details=True,
    )

    heldout = heldout_admissible_pairs(
        X_cal,
        knn=KNN_MAIN,
        tau=TAU_MAIN,
    )

    if heldout is None:
        return {
            "benchmark": benchmark,
            "seed": seed,
            "n": n,
            "n_train": len(X_train),
            "n_cal": len(X_cal),
            "q": Q_MAIN,
            "damb": DAMB_MAIN,
            "knn": KNN_MAIN,
            "tau": TAU_MAIN,
            "n_heldout_pairs": len(X_cal) * (len(X_cal) - 1) // 2,
            "n_heldout_admissible": 0,
            "p_heldout_admissible": 0.0,
            "coverage": np.nan,
            "gap_median": np.nan,
            "gap_p90": np.nan,
            "gap_p95": np.nan,
            "strong_gap_median": np.nan,
            "strong_gap_p90": np.nan,
            "phi_median": np.nan,
            "phi_p10": np.nan,
            "phi_p90": np.nan,
            "L_median": np.nan,
            "U_median": np.nan,
        }

    Udir = heldout["Udir"]

    # Actual retention of held-out detour directions
    phi = retention_factor(Udir, fit["Vq"])

    # Rayleigh score against fitted CDP operator
    Q = rayleigh_quotient(Udir, fit["S"])

    # Spectral lower and upper certificate bounds
    L, U = certificate_bounds_from_spectrum(Q, fit["eigvals"], q=Q_MAIN)

    # Two-sided additive certificate gap
    gap = additive_certificate_gap(phi, L, U)

    # Coverage should be 1 up to numerical tolerance because the bounds are deterministic
    coverage = np.mean((phi >= L - 1e-10) & (phi <= U + 1e-10))

    # Strong detours = lowest 10% detour ratios
    r = heldout["r"]
    threshold = np.quantile(r, 0.10)
    strong = r <= threshold

    if np.any(strong):
        strong_gap_median = np.median(gap[strong])
        strong_gap_p90 = np.quantile(gap[strong], 0.90)
    else:
        strong_gap_median = np.nan
        strong_gap_p90 = np.nan

    return {
        "benchmark": benchmark,
        "seed": seed,
        "n": n,
        "n_train": len(X_train),
        "n_cal": len(X_cal),
        "q": Q_MAIN,
        "damb": DAMB_MAIN,
        "knn": KNN_MAIN,
        "tau": TAU_MAIN,
        "n_heldout_pairs": heldout["n_pairs"],
        "n_heldout_admissible": heldout["n_admissible"],
        "p_heldout_admissible": heldout["p_admissible"],
        "coverage": coverage,
        "gap_median": np.median(gap),
        "gap_p90": np.quantile(gap, 0.90),
        "gap_p95": np.quantile(gap, 0.95),
        "strong_gap_median": strong_gap_median,
        "strong_gap_p90": strong_gap_p90,
        "phi_median": np.median(phi),
        "phi_p10": np.quantile(phi, 0.10),
        "phi_p90": np.quantile(phi, 0.90),
        "L_median": np.median(L),
        "U_median": np.median(U),
    }


def run_e2(quick=False):
    if quick:
        benchmarks = ["annulus", "two_room_layout"]
        seeds = [42, 0, 1]
        print("Running QUICK E2 held-out retention test...")
    else:
        benchmarks = BENCHMARKS
        seeds = SEEDS_10
        print("Running FULL E2 held-out retention experiment...")

    rows = []

    for benchmark in benchmarks:
        for seed in seeds:
            print(f"Benchmark={benchmark}, seed={seed}")
            row = run_one(benchmark, seed)
            rows.append(row)

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(RAW_TABLE_FILES["e2_raw"], index=False)

    summary = (
        raw_df
        .groupby("benchmark", as_index=False)
        .agg(
            n_runs=("seed", "count"),
            n_heldout_admissible_mean=("n_heldout_admissible", "mean"),
            p_heldout_admissible_mean=("p_heldout_admissible", "mean"),
            coverage_mean=("coverage", "mean"),
            gap_median=("gap_median", "median"),
            gap_p90=("gap_p90", "median"),
            gap_p95=("gap_p95", "median"),
            strong_gap_median=("strong_gap_median", "median"),
            strong_gap_p90=("strong_gap_p90", "median"),
            phi_median=("phi_median", "median"),
            L_median=("L_median", "median"),
            U_median=("U_median", "median"),
        )
    )

    summary.to_csv(RAW_TABLE_FILES["e2_summary"], index=False)

    # This is not main-paper Table 3.
    # Main-paper Table 3 is reserved for runtime/scalable variants.
    # Held-out retention numeric summary is saved as an appendix table.
    table_a01 = summary[[
        "benchmark",
        "n_heldout_admissible_mean",
        "p_heldout_admissible_mean",
        "coverage_mean",
        "gap_median",
        "gap_p90",
        "gap_p95",
        "strong_gap_median",
        "strong_gap_p90",
    ]].copy()

    table_a01.to_csv(TABLE_FILES["appendix_table_a01"], index=False)

    save_fig03_heldout_retention(
        table_a01,
        BENCHMARK_DISPLAY_NAMES,
        PAPER_FIGURES_DIR / FIGURE_FILES["fig04"],
    )

    print("\nSaved raw E2:", RAW_TABLE_FILES["e2_raw"])
    print("Saved summary E2:", RAW_TABLE_FILES["e2_summary"])
    print("Saved Appendix Table A.4:", TABLE_FILES["appendix_table_a01"])
    print(
    "Saved paper Fig. 7.3:",
    PAPER_FIGURES_DIR / FIGURE_FILES["fig04"],
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small quick test instead of full E2.",
    )
    args = parser.parse_args()

    run_e2(quick=args.quick)


if __name__ == "__main__":
    main()