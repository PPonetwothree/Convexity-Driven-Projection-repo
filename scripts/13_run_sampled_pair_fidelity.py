import sys
from pathlib import Path
import argparse
import time

ROOT = Path(__file__).resolve().parents[0]
# If this file is copied into CDP_Paper_Code/scripts/, reset ROOT to project root.
if (ROOT / "src").exists():
    PROJECT_ROOT = ROOT
elif (ROOT.parent / "src").exists():
    PROJECT_ROOT = ROOT.parent
else:
    # Normal intended location: CDP_Paper_Code/scripts/13_run_sampled_pair_fidelity.py
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    BENCHMARKS,
    BENCHMARK_DISPLAY_NAMES,
    SEEDS_10,
    DAMB_MAIN,
    Q_MAIN,
    TAU_MAIN,
    KNN_MAIN,
    TABLES_DIR,
    PAPER_TABLES_DIR,
    PAPER_FIGURES_DIR,
)
from src.benchmarks import generate_benchmark
from src.cdp import exact_cdp, eigengap
from src.metrics import subspace_distance


# -----------------------------------------------------------------------------
# Frozen sampled-pair experiment design
# -----------------------------------------------------------------------------
N_MAIN = 1000
M_GRID = [1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000]
N_PAIR_REPLICATES = 20
BASE_PAIR_SEED = 20260823
NUMERICAL_TOL = 1e-10

RAW_OUT = TABLES_DIR / "E3b_sampled_pair_fidelity_raw.csv"
MEAN_OUT = TABLES_DIR / "E3b_sampled_pair_mean_operator_check.csv"
SUMMARY_OUT = TABLES_DIR / "E3b_sampled_pair_fidelity_summary.csv"
SLOPE_OUT = TABLES_DIR / "E3b_sampled_pair_rate_diagnostic.csv"

PAPER_TABLE_OUT = PAPER_TABLES_DIR / "Appendix_TableA03_sampled_pair_fidelity.csv"
PAPER_TABLE_TEX_OUT = PAPER_TABLES_DIR / "Appendix_TableA03_sampled_pair_fidelity.tex"
FIG_PDF_OUT = PAPER_FIGURES_DIR / "Appendix_FigA01_sampled_pair_fidelity.pdf"
FIG_PNG_OUT = PAPER_FIGURES_DIR / "Appendix_FigA01_sampled_pair_fidelity.png"


# -----------------------------------------------------------------------------
# Core sampled-pair estimator
# -----------------------------------------------------------------------------
def sampled_pair_cdp_from_exact_details(X, exact, M, rng, q=2):
    """
    Sampled-pair CDP conditional on a fixed observed point cloud and graph.

    This matches Proposition sampled_pair_concentration exactly:

        1. draw M unordered candidate pairs independently and uniformly
           WITH replacement from all N_n = n(n-1)/2 pairs;
        2. inadmissible sampled pairs contribute the zero matrix;
        3. divide by M, not by the number of admissible sampled pairs.

    The graph-derived admissibility indicators and weights are taken from
    the already fitted exact graph CDP object, so this function isolates the
    Monte Carlo candidate-pair approximation studied in the proposition.
    """
    X = np.asarray(X, dtype=float)
    d = X.shape[1]

    N_pairs = int(exact["N_pairs"])
    draw = rng.integers(0, N_pairs, size=int(M), endpoint=False)

    sampled_admissible = exact["admissible"][draw]
    S = np.zeros((d, d), dtype=float)

    if np.any(sampled_admissible):
        idx = draw[sampled_admissible]

        i = exact["iu"][idx]
        j = exact["ju"][idx]

        diff = X[i] - X[j]
        delta = exact["delta"][idx]
        U = diff / delta[:, None]
        weights = 1.0 - exact["r"][idx]

        S = (U * weights[:, None]).T @ U
        S = S / float(M)

    S = 0.5 * (S + S.T)

    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    Vq = eigvecs[:, :q]

    return {
        "S": S,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "Vq": Vq,
        "M": int(M),
        "sampled_admissible_count": int(np.sum(sampled_admissible)),
        "sampled_admissible_fraction": float(np.mean(sampled_admissible)),
    }


def make_pair_rng(benchmark_index, benchmark_seed, M, replicate):
    """Deterministic RNG with no dependence on Python's randomized hash()."""
    ss = np.random.SeedSequence(
        [
            BASE_PAIR_SEED,
            int(benchmark_index),
            int(benchmark_seed),
            int(M),
            int(replicate),
        ]
    )
    return np.random.default_rng(ss)


# -----------------------------------------------------------------------------
# Metrics aligned with the theory
# -----------------------------------------------------------------------------
def absolute_operator_error(S_sampled, S_exact):
    return float(np.linalg.norm(S_sampled - S_exact, ord=2))


def relative_operator_error(S_sampled, S_exact):
    denom = max(float(np.linalg.norm(S_exact, ord=2)), 1e-12)
    return float(np.linalg.norm(S_sampled - S_exact, ord=2) / denom)


def median_iqr(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    return (
        float(np.median(x)),
        float(np.quantile(x, 0.25)),
        float(np.quantile(x, 0.75)),
    )


# -----------------------------------------------------------------------------
# One benchmark-seed fit
# -----------------------------------------------------------------------------
def run_one_exact_fit(
    benchmark,
    benchmark_index,
    seed,
    M_grid,
    n_pair_replicates,
):
    _, X = generate_benchmark(
        benchmark,
        n=N_MAIN,
        seed=seed,
        damb=DAMB_MAIN,
    )

    # Exact graph CDP is fitted ONCE. All sampled-pair replicates condition on
    # this same observed point cloud and graph-derived coefficient array.
    exact = exact_cdp(
        X,
        q=Q_MAIN,
        knn=KNN_MAIN,
        tau=TAU_MAIN,
        return_details=True,
    )

    S_exact = exact["S"]
    V_exact = exact["Vq"]
    gap = eigengap(exact["eigvals"], q=Q_MAIN)
    exact_opnorm = float(np.linalg.norm(S_exact, ord=2))

    rows = []
    mean_rows = []

    for M in M_grid:
        sampled_matrices = []

        for rep in range(n_pair_replicates):
            rng = make_pair_rng(benchmark_index, seed, M, rep)

            start = time.perf_counter()
            sampled = sampled_pair_cdp_from_exact_details(
                X,
                exact,
                M=M,
                rng=rng,
                q=Q_MAIN,
            )
            elapsed = time.perf_counter() - start

            S_M = sampled["S"]
            V_M = sampled["Vq"]
            sampled_matrices.append(S_M)

            E_op = absolute_operator_error(S_M, S_exact)
            E_S = relative_operator_error(S_M, S_exact)
            E_V = subspace_distance(V_M, V_exact)

            dk_eligible = bool(np.isfinite(gap) and gap > 0 and E_op <= gap / 2.0)
            if np.isfinite(gap) and gap > 0:
                dk_envelope = float(2.0 * E_op / gap)
            else:
                dk_envelope = np.nan

            if dk_eligible:
                dk_holds = bool(E_V <= dk_envelope + NUMERICAL_TOL)
            else:
                dk_holds = np.nan

            rows.append(
                {
                    "benchmark": benchmark,
                    "benchmark_display": BENCHMARK_DISPLAY_NAMES[benchmark],
                    "seed": seed,
                    "pair_replicate": rep,
                    "n": N_MAIN,
                    "damb": DAMB_MAIN,
                    "q": Q_MAIN,
                    "knn": KNN_MAIN,
                    "tau": TAU_MAIN,
                    "M": int(M),
                    "N_pairs": exact["N_pairs"],
                    "exact_n_admissible": exact["n_admissible"],
                    "exact_p_admissible": exact["p_admissible"],
                    "exact_operator_norm": exact_opnorm,
                    "exact_eigengap": gap,
                    "sampled_admissible_count": sampled["sampled_admissible_count"],
                    "sampled_admissible_fraction": sampled["sampled_admissible_fraction"],
                    "E_op": E_op,
                    "E_S": E_S,
                    "E_V": E_V,
                    "sqrtM_E_op": float(np.sqrt(M) * E_op),
                    "dk_eligible": dk_eligible,
                    "dk_envelope": dk_envelope,
                    "dk_holds": dk_holds,
                    # Conditional runtime: sampling + matrix construction +
                    # eigendecomposition, with the observed graph held fixed.
                    "sampled_operator_runtime_s": float(elapsed),
                }
            )

        S_bar = np.mean(np.stack(sampled_matrices, axis=0), axis=0)
        E_mean = absolute_operator_error(S_bar, S_exact)

        mean_rows.append(
            {
                "benchmark": benchmark,
                "benchmark_display": BENCHMARK_DISPLAY_NAMES[benchmark],
                "seed": seed,
                "M": int(M),
                "n_pair_replicates": int(n_pair_replicates),
                "E_mean": E_mean,
                "sqrtM_E_mean": float(np.sqrt(M) * E_mean),
                "exact_eigengap": gap,
            }
        )

    return rows, mean_rows


# -----------------------------------------------------------------------------
# Summaries and rate diagnostic
# -----------------------------------------------------------------------------
def summarize_raw(raw_df):
    rows = []

    for M, g in raw_df.groupby("M", sort=True):
        Eop_med, Eop_q1, Eop_q3 = median_iqr(g["E_op"])
        ES_med, ES_q1, ES_q3 = median_iqr(g["E_S"])
        EV_med, EV_q1, EV_q3 = median_iqr(g["E_V"])
        rt_med, rt_q1, rt_q3 = median_iqr(g["sampled_operator_runtime_s"])
        scaled_med, scaled_q1, scaled_q3 = median_iqr(g["sqrtM_E_op"])

        eligible = g["dk_eligible"].astype(bool)
        eligible_rate = float(np.mean(eligible))

        if np.any(eligible):
            dk_holds_rate = float(np.mean(g.loc[eligible, "dk_holds"].astype(bool)))
        else:
            dk_holds_rate = np.nan

        rows.append(
            {
                "M": int(M),
                "E_op_median": Eop_med,
                "E_op_q1": Eop_q1,
                "E_op_q3": Eop_q3,
                "E_S_median": ES_med,
                "E_S_q1": ES_q1,
                "E_S_q3": ES_q3,
                "E_V_median": EV_med,
                "E_V_q1": EV_q1,
                "E_V_q3": EV_q3,
                "sqrtM_E_op_median": scaled_med,
                "sqrtM_E_op_q1": scaled_q1,
                "sqrtM_E_op_q3": scaled_q3,
                "dk_eligible_rate": eligible_rate,
                "dk_holds_rate_given_eligible": dk_holds_rate,
                "runtime_median_s": rt_med,
                "runtime_q1_s": rt_q1,
                "runtime_q3_s": rt_q3,
                "n_records": int(len(g)),
            }
        )

    return pd.DataFrame(rows)


def rate_diagnostics(raw_df, summary_df):
    """
    Descriptive log-log slopes only. The theorem predicts an O(M^{-1/2})
    leading scale; it does not assert an exact finite-sample empirical slope.
    """
    rows = []

    # Overall slope from the across-record median at each M.
    x = np.log(summary_df["M"].to_numpy(dtype=float))
    y = np.log(summary_df["E_op_median"].to_numpy(dtype=float))
    finite = np.isfinite(x) & np.isfinite(y)
    overall_slope = float(np.polyfit(x[finite], y[finite], 1)[0])
    rows.append({"scope": "overall", "benchmark": "ALL", "loglog_slope_E_op": overall_slope})

    # Benchmark-specific slopes after pooling its seeds and pair replicates.
    for benchmark, gb in raw_df.groupby("benchmark", sort=False):
        med = gb.groupby("M")["E_op"].median().reset_index()
        x = np.log(med["M"].to_numpy(dtype=float))
        y = np.log(med["E_op"].to_numpy(dtype=float))
        finite = np.isfinite(x) & np.isfinite(y)
        slope = float(np.polyfit(x[finite], y[finite], 1)[0])
        rows.append(
            {
                "scope": "benchmark",
                "benchmark": benchmark,
                "loglog_slope_E_op": slope,
            }
        )

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Paper outputs
# -----------------------------------------------------------------------------
def make_paper_table(summary_df):
    out = summary_df.copy()

    def fmt_iqr(row, stem, digits):
        return (
            f"{row[f'{stem}_median']:.{digits}g} "
            f"[{row[f'{stem}_q1']:.{digits}g}, {row[f'{stem}_q3']:.{digits}g}]"
        )

    table = pd.DataFrame(
        {
            "M": out["M"].astype(int),
            "E_op [IQR]": out.apply(lambda r: fmt_iqr(r, "E_op", 4), axis=1),
            "E_S [IQR]": out.apply(lambda r: fmt_iqr(r, "E_S", 4), axis=1),
            "E_V [IQR]": out.apply(lambda r: fmt_iqr(r, "E_V", 4), axis=1),
            "Pr(E_op <= gap/2)": out["dk_eligible_rate"].map(lambda x: f"{x:.3f}"),
            "Runtime, s [IQR]": out.apply(
                lambda r: (
                    f"{r['runtime_median_s']:.6f} "
                    f"[{r['runtime_q1_s']:.6f}, {r['runtime_q3_s']:.6f}]"
                ),
                axis=1,
            ),
        }
    )

    table.to_csv(PAPER_TABLE_OUT, index=False)
    PAPER_TABLE_TEX_OUT.write_text(
        table.to_latex(index=False, escape=False),
        encoding="utf-8",
    )
    return table


def make_figure(summary_df):
    M = summary_df["M"].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))

    # Panel A: absolute operator error
    ax = axes[0]
    med = summary_df["E_op_median"].to_numpy(dtype=float)
    q1 = summary_df["E_op_q1"].to_numpy(dtype=float)
    q3 = summary_df["E_op_q3"].to_numpy(dtype=float)
    ax.plot(M, med, marker="o")
    ax.fill_between(M, q1, q3, alpha=0.20)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sampled candidate pairs $M$")
    ax.set_ylabel(r"$\|\widehat S_{n,M}^{\mathrm{nc}}-\widehat S_n^{\mathrm{nc}}\|_{\mathrm{op}}$")
    ax.set_title("Operator fidelity")

    # Panel B: subspace error
    ax = axes[1]
    med = summary_df["E_V_median"].to_numpy(dtype=float)
    q1 = summary_df["E_V_q1"].to_numpy(dtype=float)
    q3 = summary_df["E_V_q3"].to_numpy(dtype=float)
    ax.plot(M, med, marker="o")
    ax.fill_between(M, q1, q3, alpha=0.20)
    ax.set_xscale("log")
    ax.set_xlabel("Sampled candidate pairs $M$")
    ax.set_ylabel(r"$\|\sin\Theta(\widehat V_{q,M},\widehat V_q)\|_{\mathrm{op}}$")
    ax.set_title("Subspace fidelity")

    # Panel C: conditional sampled-pair operator runtime
    ax = axes[2]
    med = summary_df["runtime_median_s"].to_numpy(dtype=float)
    q1 = summary_df["runtime_q1_s"].to_numpy(dtype=float)
    q3 = summary_df["runtime_q3_s"].to_numpy(dtype=float)
    ax.plot(M, med, marker="o")
    ax.fill_between(M, q1, q3, alpha=0.20)
    ax.set_xscale("log")
    ax.set_xlabel("Sampled candidate pairs $M$")
    ax.set_ylabel("Conditional operator runtime (s)")
    ax.set_title("Pair-sampling cost")

    fig.tight_layout()
    fig.savefig(FIG_PDF_OUT, bbox_inches="tight")
    fig.savefig(FIG_PNG_OUT, dpi=600, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------
def run_experiment(quick=False):
    if quick:
        benchmarks = ["annulus", "two_room_layout"]
        seeds = [42, 0]
        M_grid = [1_000, 5_000]
        n_pair_replicates = 3
        print("Running QUICK sampled-pair fidelity test...")
    else:
        benchmarks = BENCHMARKS
        seeds = SEEDS_10
        M_grid = M_GRID
        n_pair_replicates = N_PAIR_REPLICATES
        print("Running FULL sampled-pair fidelity experiment...")

    all_rows = []
    all_mean_rows = []

    for b_idx, benchmark in enumerate(benchmarks):
        for seed in seeds:
            print(f"Benchmark={benchmark}, seed={seed}")
            rows, mean_rows = run_one_exact_fit(
                benchmark=benchmark,
                benchmark_index=b_idx,
                seed=seed,
                M_grid=M_grid,
                n_pair_replicates=n_pair_replicates,
            )
            all_rows.extend(rows)
            all_mean_rows.extend(mean_rows)

    raw_df = pd.DataFrame(all_rows)
    mean_df = pd.DataFrame(all_mean_rows)

    raw_df.to_csv(RAW_OUT, index=False)
    mean_df.to_csv(MEAN_OUT, index=False)

    summary_df = summarize_raw(raw_df)
    summary_df.to_csv(SUMMARY_OUT, index=False)

    slope_df = rate_diagnostics(raw_df, summary_df)
    slope_df.to_csv(SLOPE_OUT, index=False)

    make_paper_table(summary_df)
    make_figure(summary_df)

    print("\nSaved:")
    print(" raw results                 ", RAW_OUT)
    print(" replicate-mean check        ", MEAN_OUT)
    print(" summary                     ", SUMMARY_OUT)
    print(" rate diagnostic             ", SLOPE_OUT)
    print(" appendix table CSV          ", PAPER_TABLE_OUT)
    print(" appendix table LaTeX        ", PAPER_TABLE_TEX_OUT)
    print(" paper Fig. 7 PDF             ", FIG_PDF_OUT)
    print(" paper Fig. 7 PNG             ", FIG_PNG_OUT)

    print("\nDescriptive log-log slopes:")
    print(slope_df.to_string(index=False))

    # Strong sanity check: whenever the theorem's empirical gap condition is
    # met, the deterministic Davis-Kahan inequality should hold numerically.
    eligible = raw_df[raw_df["dk_eligible"].astype(bool)]
    if len(eligible) > 0:
        violations = eligible[~eligible["dk_holds"].astype(bool)]
        if len(violations) > 0:
            raise RuntimeError(
                f"Davis-Kahan numerical check failed in {len(violations)} eligible records."
            )
        print(f"\nDavis-Kahan check passed for all {len(eligible)} eligible records.")
    else:
        print("\nNo records satisfied E_op <= eigengap/2 in this run.")


def main():
    parser = argparse.ArgumentParser(
        description="Sampled-pair CDP fidelity experiment aligned with the conditional concentration proposition."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small smoke test instead of the full six-benchmark experiment.",
    )
    args = parser.parse_args()
    run_experiment(quick=args.quick)


if __name__ == "__main__":
    main()
