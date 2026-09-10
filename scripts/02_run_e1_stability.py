import sys
from pathlib import Path
from itertools import combinations
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd

from src.config import (
    BENCHMARKS,
    BENCHMARK_DISPLAY_NAMES,
    SEEDS_10,
    SAMPLE_SIZES_E1,
    DAMB_MAIN,
    Q_MAIN,
    TAU_MAIN,
    theory_kn,
    RAW_TABLE_FILES,
    TABLE_FILES,
    FIGURE_FILES,
)

from src.benchmarks import generate_benchmark
from src.cdp import exact_cdp, eigengap, relative_eigengap
from src.metrics import subspace_distance, pairwise_u_jackknife_ci
from src.plotting import save_fig02_subspace_stability


def run_e1(quick=False):
    if quick:
        benchmarks = ["annulus", "two_room_layout"]
        sample_sizes = [500, 1000]
        seeds = [42, 0, 1]
        print("Running QUICK E1 test...")
    else:
        benchmarks = BENCHMARKS
        sample_sizes = SAMPLE_SIZES_E1
        seeds = SEEDS_10
        print("Running FULL E1 stability experiment...")

    raw_rows = []

    for benchmark in benchmarks:
        for n in sample_sizes:
            knn = theory_kn(n)

            fitted = {}

            print(f"\nBenchmark={benchmark}, n={n}, knn={knn}")

            for seed in seeds:
                print(f"  seed={seed}")

                _, X = generate_benchmark(
                    benchmark,
                    n=n,
                    seed=seed,
                    damb=DAMB_MAIN,
                )

                result = exact_cdp(
                    X,
                    q=Q_MAIN,
                    knn=knn,
                    tau=TAU_MAIN,
                    return_details=True,
                )

                fitted[seed] = result

                raw_rows.append({
                    "benchmark": benchmark,
                    "n": n,
                    "seed": seed,
                    "q": Q_MAIN,
                    "damb": DAMB_MAIN,
                    "knn": knn,
                    "tau": TAU_MAIN,
                    "N_pairs": result["N_pairs"],
                    "n_admissible": result["n_admissible"],
                    "p_admissible": result["p_admissible"],
                    "trace": result["trace"],
                    "eigengap": eigengap(result["eigvals"], q=Q_MAIN),
                    "relative_eigengap": relative_eigengap(result["eigvals"], q=Q_MAIN),
                })

            # Pairwise subspace distances across seeds
            for seed_a, seed_b in combinations(seeds, 2):
                V_a = fitted[seed_a]["Vq"]
                V_b = fitted[seed_b]["Vq"]
                dsub = subspace_distance(V_a, V_b)

                raw_rows.append({
                    "benchmark": benchmark,
                    "n": n,
                    "seed": f"{seed_a}-{seed_b}",
                    "q": Q_MAIN,
                    "damb": DAMB_MAIN,
                    "knn": knn,
                    "tau": TAU_MAIN,
                    "N_pairs": None,
                    "n_admissible": None,
                    "p_admissible": None,
                    "trace": None,
                    "eigengap": None,
                    "relative_eigengap": None,
                    "Dsub": dsub,
                })

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(RAW_TABLE_FILES["e1_raw"], index=False)

    summary_rows = []

    for benchmark in raw_df["benchmark"].unique():
        for n in sorted(raw_df["n"].dropna().unique()):
            df_bn = raw_df[(raw_df["benchmark"] == benchmark) & (raw_df["n"] == n)]

            fit_rows = df_bn[df_bn["Dsub"].isna()] if "Dsub" in df_bn else df_bn
            dist_rows = df_bn[df_bn["Dsub"].notna()] if "Dsub" in df_bn else pd.DataFrame()

            pair_records = []
            for _, row in dist_rows.iterrows():
                seed_a, seed_b = str(row["seed"]).split("-", 1)
                pair_records.append((seed_a, seed_b, row["Dsub"]))

            Dsub_mean, Dsub_low, Dsub_high, Dsub_se = pairwise_u_jackknife_ci(
                pair_records,
                confidence=0.95,
            )

            summary_rows.append({
                "benchmark": benchmark,
                "n": int(n),
                "q": Q_MAIN,
                "damb": DAMB_MAIN,
                "knn": int(fit_rows["knn"].iloc[0]),
                "tau": TAU_MAIN,
                "p_admissible_mean": fit_rows["p_admissible"].mean(),
                "trace_mean": fit_rows["trace"].mean(),
                "eigengap_mean": fit_rows["eigengap"].mean(),
                "relative_eigengap_mean": fit_rows["relative_eigengap"].mean(),
                "Dsub_mean": Dsub_mean,
                "Dsub_ci_low": Dsub_low,
                "Dsub_ci_high": Dsub_high,
                "Dsub_jackknife_se": Dsub_se,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RAW_TABLE_FILES["e1_summary"], index=False)

    # Final paper Table 2: n=5000 endpoint if full, otherwise largest n available
    n_table = max(summary_df["n"])
    table2 = summary_df[summary_df["n"] == n_table].copy()

    table2 = table2[[
        "benchmark",
        "p_admissible_mean",
        "trace_mean",
        "eigengap_mean",
        "relative_eigengap_mean",
        "Dsub_mean",
        "Dsub_ci_low",
        "Dsub_ci_high",
    ]]

    table2.to_csv(TABLE_FILES["table02"], index=False)

    fig02_pdf = ROOT / "paper_outputs" / "figures" / FIGURE_FILES["fig02"]
    fig02_png = fig02_pdf.with_suffix(".png")
    save_fig02_subspace_stability(summary_df, BENCHMARK_DISPLAY_NAMES, fig02_pdf)
    save_fig02_subspace_stability(summary_df, BENCHMARK_DISPLAY_NAMES, fig02_png)

    print("\nSaved raw E1:", RAW_TABLE_FILES["e1_raw"])
    print("Saved summary E1:", RAW_TABLE_FILES["e1_summary"])
    print("Saved paper Table 2:", TABLE_FILES["table02"])
    print("Saved paper Fig. 7.1 PDF:", fig02_pdf)
    print("Saved paper Fig. 7.1 PNG:", fig02_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small quick test instead of full E1.",
    )
    args = parser.parse_args()

    run_e1(quick=args.quick)


if __name__ == "__main__":
    main()