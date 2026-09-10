import sys
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import numpy as np
import pandas as pd

from src.config import (
    BENCHMARKS,
    SEEDS_10,
    DAMB_MAIN,
    Q_MAIN,
    TAU_MAIN,
    KNN_MAIN,
    RAW_TABLE_FILES,
    TABLE_FILES,
)

from src.benchmarks import generate_benchmark
from src.baselines import run_baseline_method
from src.evaluation import baseline_metrics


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


def clustered_bootstrap_mean_ci(
    df,
    metric,
    n_boot=5000,
    seed=2026,
):
    """
    Two-stage clustered bootstrap CI for one method and one metric.

    Stage 1 resamples benchmarks with replacement.
    Stage 2 resamples seed-level runs with replacement within each selected
    benchmark. The reported point estimate is the mean over the original
    benchmark-seed runs.
    """
    clean = df.loc[:, ["benchmark", "seed", metric]].copy()
    clean = clean[np.isfinite(clean[metric])]

    if clean.empty:
        return np.nan, np.nan, np.nan

    observed = float(clean[metric].mean())
    benchmarks = clean["benchmark"].unique()
    rng = np.random.default_rng(seed)

    boot = np.empty(n_boot, dtype=float)

    for bidx in range(n_boot):
        sampled_benchmarks = rng.choice(
            benchmarks,
            size=len(benchmarks),
            replace=True,
        )

        vals = []
        for benchmark in sampled_benchmarks:
            sub = clean.loc[
                clean["benchmark"] == benchmark,
                metric,
            ].to_numpy(dtype=float)

            sampled_seeds = rng.choice(
                sub,
                size=len(sub),
                replace=True,
            )
            vals.extend(sampled_seeds.tolist())

        boot[bidx] = float(np.mean(vals))

    lo, hi = np.quantile(boot, [0.025, 0.975])
    return observed, float(lo), float(hi)


def paired_hierarchical_bootstrap_ci(
    raw_df,
    metric,
    method_a,
    method_b,
    n_boot=5000,
    seed=2026,
):
    """
    Paired two-stage hierarchical bootstrap for method_a - method_b.

    Pairing is established first within each benchmark-seed run. The bootstrap
    then resamples benchmarks with replacement and, within each selected
    benchmark, resamples the paired seed-level differences with replacement.
    """
    sub = raw_df[
        (raw_df["method"].isin([method_a, method_b]))
        & (raw_df["status"] == "ok")
    ].copy()

    pivot = sub.pivot_table(
        index=["benchmark", "seed"],
        columns="method",
        values=metric,
        aggfunc="mean",
    )

    if method_a not in pivot.columns or method_b not in pivot.columns:
        return {
            "contrast": f"{method_a} - {method_b}",
            "metric": metric,
            "mean_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "n_pairs": 0,
            "n_benchmarks": 0,
        }

    pivot = pivot.dropna(subset=[method_a, method_b]).reset_index()

    if pivot.empty:
        return {
            "contrast": f"{method_a} - {method_b}",
            "metric": metric,
            "mean_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "n_pairs": 0,
            "n_benchmarks": 0,
        }

    pivot["diff"] = pivot[method_a] - pivot[method_b]
    observed = float(pivot["diff"].mean())

    benchmarks = pivot["benchmark"].unique()
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)

    for bidx in range(n_boot):
        sampled_benchmarks = rng.choice(
            benchmarks,
            size=len(benchmarks),
            replace=True,
        )

        diffs = []
        for benchmark in sampled_benchmarks:
            sub_b = pivot.loc[
                pivot["benchmark"] == benchmark,
                "diff",
            ].to_numpy(dtype=float)

            sampled_seeds = rng.choice(
                sub_b,
                size=len(sub_b),
                replace=True,
            )
            diffs.extend(sampled_seeds.tolist())

        boot[bidx] = float(np.mean(diffs))

    lo, hi = np.quantile(boot, [0.025, 0.975])

    return {
        "contrast": f"{method_a} - {method_b}",
        "metric": metric,
        "mean_diff": observed,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_pairs": int(len(pivot)),
        "n_benchmarks": int(len(benchmarks)),
    }

def run_e4(quick=False, allow_missing_umap=True, n_boot=5000):
    if quick:
        benchmarks = ["annulus", "two_room_layout"]
        seeds = [42, 0]
        print("Running QUICK E4 baseline comparison...")
    else:
        benchmarks = BENCHMARKS
        seeds = SEEDS_10
        print("Running FULL E4 baseline comparison...")

    rows = []

    for benchmark in benchmarks:
        for seed in seeds:
            print(f"\nBenchmark={benchmark}, seed={seed}")

            _, X = generate_benchmark(
                benchmark,
                n=1000,
                seed=seed,
                damb=DAMB_MAIN,
            )

            eval_seed = 100000 + seed

            for method in METHODS:
                print(f"  Method={method}")

                try:
                    Y = run_baseline_method(
                        X,
                        method=method,
                        seed=seed,
                        q=Q_MAIN,
                        knn=KNN_MAIN,
                        tau=TAU_MAIN,
                    )

                    metrics = baseline_metrics(
    X,
    Y,
    knn=KNN_MAIN,
    tau=TAU_MAIN,
    m_pairs=5000 if quick else 20000,
    seed=eval_seed,
    shortcut_alpha=0.05,
)

                    row = {
                        "benchmark": benchmark,
                        "seed": seed,
                        "method": method,
                        "status": "ok",
                    }
                    row.update(metrics)
                    rows.append(row)

                except ImportError as exc:
                    if method == "UMAP" and allow_missing_umap:
                        print("  WARNING: UMAP skipped because umap-learn is not installed.")
                        rows.append({
                            "benchmark": benchmark,
                            "seed": seed,
                            "method": method,
                            "status": "missing_umap",
                            "shortcut_rate": np.nan,
                            "detour_error": np.nan,
                            "graph_stress": np.nan,
                            "trustworthiness": np.nan,
                            "continuity": np.nan,
                            "n_eval_pairs": np.nan,
                            "n_detour_pairs": np.nan,
                        })
                    else:
                        raise exc

                except Exception as exc:
                    print(f"  WARNING: {method} failed: {exc}")
                    rows.append({
                        "benchmark": benchmark,
                        "seed": seed,
                        "method": method,
                        "status": f"failed: {exc}",
                        "shortcut_rate": np.nan,
                        "detour_error": np.nan,
                        "graph_stress": np.nan,
                        "trustworthiness": np.nan,
                        "continuity": np.nan,
                        "n_eval_pairs": np.nan,
                        "n_detour_pairs": np.nan,
                    })

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(RAW_TABLE_FILES["e4_raw"], index=False)

    summary_rows = []

    for method in METHODS:
        dfm = raw_df[(raw_df["method"] == method) & (raw_df["status"] == "ok")]

        sr_mean, sr_low, sr_high = clustered_bootstrap_mean_ci(
            dfm, "shortcut_rate", n_boot=n_boot, seed=2026
        )
        de_mean, de_low, de_high = clustered_bootstrap_mean_ci(
            dfm, "detour_error", n_boot=n_boot, seed=2026
        )
        gs_mean, gs_low, gs_high = clustered_bootstrap_mean_ci(
            dfm, "graph_stress", n_boot=n_boot, seed=2026
        )
        tw_mean, tw_low, tw_high = clustered_bootstrap_mean_ci(
            dfm, "trustworthiness", n_boot=n_boot, seed=2026
        )

        summary_rows.append({
            "method": method,
            "n_runs": int(len(dfm)),
            "shortcut_rate_mean": sr_mean,
            "shortcut_rate_ci_low": sr_low,
            "shortcut_rate_ci_high": sr_high,
            "detour_error_mean": de_mean,
            "detour_error_ci_low": de_low,
            "detour_error_ci_high": de_high,
            "graph_stress_mean": gs_mean,
            "graph_stress_ci_low": gs_low,
            "graph_stress_ci_high": gs_high,
            "trustworthiness_mean": tw_mean,
            "trustworthiness_ci_low": tw_low,
            "trustworthiness_ci_high": tw_high,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RAW_TABLE_FILES["e4_summary"], index=False)

    contrasts = [
        paired_hierarchical_bootstrap_ci(
            raw_df,
            metric="shortcut_rate",
            method_a="CDP",
            method_b="PCA",
            n_boot=n_boot,
            seed=2026,
        ),
        paired_hierarchical_bootstrap_ci(
            raw_df,
            metric="graph_stress",
            method_a="CDP",
            method_b="Isomap",
            n_boot=n_boot,
            seed=2026,
        ),
    ]

    contrast_df = pd.DataFrame(contrasts)
    contrast_df.to_csv(RAW_TABLE_FILES["e4_contrasts"], index=False)
    contrast_df.to_csv(TABLE_FILES["table04_contrasts"], index=False)

    table4 = summary_df.copy()

    table4["Shortcut rate"] = table4["shortcut_rate_mean"].map(
        lambda x: f"{x:.4f}" if np.isfinite(x) else "NA"
    )
    table4["Detour error"] = table4["detour_error_mean"].map(
        lambda x: f"{x:.4f}" if np.isfinite(x) else "NA"
    )
    table4["Graph stress"] = table4["graph_stress_mean"].map(
        lambda x: f"{x:.4f}" if np.isfinite(x) else "NA"
    )
    table4["Trustworthiness"] = table4["trustworthiness_mean"].map(
        lambda x: f"{x:.4f}" if np.isfinite(x) else "NA"
    )

    table4 = table4[[
        "method",
        "n_runs",
        "Shortcut rate",
        "Detour error",
        "Graph stress",
        "Trustworthiness",
    ]]

    table4.to_csv(TABLE_FILES["table04"], index=False)

    print("\nSaved raw E4:", RAW_TABLE_FILES["e4_raw"])
    print("Saved summary E4:", RAW_TABLE_FILES["e4_summary"])
    print("Saved contrasts E4:", RAW_TABLE_FILES["e4_contrasts"])
    print("Saved paper Table 7.3:", TABLE_FILES["table04"])
    print("Saved Table 7.3 contrasts:", TABLE_FILES["table04_contrasts"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small quick test instead of full E4.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=5000,
        help="Number of hierarchical-bootstrap repetitions.",
    )
    args = parser.parse_args()

    run_e4(quick=args.quick, n_boot=args.n_boot)


if __name__ == "__main__":
    main()