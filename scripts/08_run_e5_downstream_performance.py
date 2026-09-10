"""
Run E5: downstream performance on controlled benchmark point clouds.

This experiment supports Table 7.4 in the paper.

Metrics:
    Route-cost error       Lower is better
    Reachability AUC       Higher is better
    Clustering fidelity    Higher is better

Evaluation mode:
    Transductive controlled-benchmark evaluation.

Outputs:
    results/tables/E5_downstream_performance_raw.csv
    results/tables/E5_downstream_performance_summary.csv
    results/tables/E5_downstream_performance_contrasts.csv
    paper_outputs/tables/Table07_4_downstream_performance.csv
"""

from __future__ import annotations

from pathlib import Path
import sys
import argparse

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.config as cfg

from src.benchmarks import generate_benchmark
from src.baselines import run_baseline_method
from src.cdp import build_knn_graph, compute_graph_distances
from src.downstream import fixed_eval_pairs, downstream_metrics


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


METRICS = [
    "route_cost_error",
    "reachability_auc",
    "clustering_fidelity",
]


LOWER_IS_BETTER = {
    "route_cost_error": True,
    "reachability_auc": False,
    "clustering_fidelity": False,
}


DISPLAY_METRIC_NAMES = {
    "route_cost_error": "Route-cost error",
    "reachability_auc": "Reachability AUC",
    "clustering_fidelity": "Clustering fidelity",
}


def _path_from_config(name: str, default: Path) -> Path:
    """
    Robust helper so the script works even if config.py has slightly different
    directory variable names.
    """
    if hasattr(cfg, name):
        return Path(getattr(cfg, name))

    return default


RESULTS_TABLES_DIR = _path_from_config(
    "RESULTS_TABLES_DIR",
    _path_from_config("RESULTS_TABLE_DIR", ROOT / "results" / "tables"),
)

PAPER_TABLES_DIR = _path_from_config(
    "PAPER_TABLES_DIR",
    _path_from_config("PAPER_TABLE_DIR", ROOT / "paper_outputs" / "tables"),
)


def _raw_table_name(key: str, fallback: str) -> str:
    if hasattr(cfg, "RAW_TABLE_FILES"):
        return cfg.RAW_TABLE_FILES.get(key, fallback)
    return fallback


def _paper_table_name(key: str, fallback: str) -> str:
    if hasattr(cfg, "TABLE_FILES"):
        return cfg.TABLE_FILES.get(key, fallback)
    return fallback


def mean_ci95(x: np.ndarray) -> tuple[float, float, float]:
    """
    Normal-theory CI, used only as a fallback.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return np.nan, np.nan, np.nan

    mean = float(np.mean(x))

    if len(x) == 1:
        return mean, mean, mean

    se = float(np.std(x, ddof=1) / np.sqrt(len(x)))
    return mean, mean - 1.96 * se, mean + 1.96 * se


def clustered_bootstrap_mean_ci(
    df: pd.DataFrame,
    metric: str,
    n_boot: int = 5000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """
    Clustered bootstrap CI for one method and one metric.

    Resamples benchmarks, then rows/seeds within each selected benchmark.
    """
    clean = df[["benchmark", metric]].copy()
    clean = clean[np.isfinite(clean[metric])]

    if clean.empty:
        return np.nan, np.nan, np.nan

    observed = float(clean[metric].mean())

    benchmarks = clean["benchmark"].unique()
    rng = np.random.default_rng(seed)

    boot_values = []

    for _ in range(n_boot):
        sampled_benchmarks = rng.choice(benchmarks, size=len(benchmarks), replace=True)

        vals = []

        for b in sampled_benchmarks:
            sub = clean[clean["benchmark"] == b][metric].to_numpy(dtype=float)
            if len(sub) == 0:
                continue

            sampled = rng.choice(sub, size=len(sub), replace=True)
            vals.extend(sampled.tolist())

        if len(vals) > 0:
            boot_values.append(float(np.mean(vals)))

    if len(boot_values) == 0:
        return mean_ci95(clean[metric].to_numpy())

    lo, hi = np.percentile(boot_values, [2.5, 97.5])

    return observed, float(lo), float(hi)


def paired_clustered_bootstrap_contrast(
    raw_df: pd.DataFrame,
    metric: str,
    method_a: str,
    method_b: str,
    n_boot: int = 5000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """
    Paired clustered bootstrap contrast: method_a - method_b.

    Pairing is by benchmark and seed.
    """
    sub = raw_df[raw_df["method"].isin([method_a, method_b])].copy()

    pivot = sub.pivot_table(
        index=["benchmark", "seed"],
        columns="method",
        values=metric,
        aggfunc="mean",
    ).dropna()

    if method_a not in pivot.columns or method_b not in pivot.columns:
        return np.nan, np.nan, np.nan

    pivot["diff"] = pivot[method_a] - pivot[method_b]

    observed = float(pivot["diff"].mean())

    rng = np.random.default_rng(seed)
    benchmarks = pivot.index.get_level_values("benchmark").unique().to_numpy()

    boot_values = []

    for _ in range(n_boot):
        sampled_benchmarks = rng.choice(benchmarks, size=len(benchmarks), replace=True)

        diffs = []

        for b in sampled_benchmarks:
            sub_b = pivot.loc[b]["diff"].to_numpy(dtype=float)
            sampled = rng.choice(sub_b, size=len(sub_b), replace=True)
            diffs.extend(sampled.tolist())

        boot_values.append(float(np.mean(diffs)))

    lo, hi = np.percentile(boot_values, [2.5, 97.5])

    return observed, float(lo), float(hi)


def format_cell(mean: float, lo: float, hi: float, digits: int = 4) -> str:
    """
    Format table cell as mean [lo, hi].
    """
    if not np.isfinite(mean):
        return "NA"

    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def run_e5(quick: bool = False, n_boot: int = 5000):
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    benchmarks = list(cfg.BENCHMARKS)
    seeds = list(cfg.SEEDS_10)

    if quick:
        benchmarks = ["annulus", "two_room_layout"]
        seeds = [42, 0]
        n_boot = 500
        print("Running E5 in QUICK mode.")

    n = 1000
    m_pairs = 5000 if quick else 20000

    rows = []

    for benchmark in benchmarks:
        for seed in seeds:
            print(f"[E5] benchmark={benchmark}, seed={seed}", flush=True)

            Xcanon, X = generate_benchmark(
    name=benchmark,
    n=n,
    seed=seed,
    damb=cfg.DAMB_MAIN,
)

            # One reference graph and one pair set per benchmark-seed.
            G = build_knn_graph(X, knn=cfg.KNN_MAIN)
            rho = compute_graph_distances(G)

            pairs = fixed_eval_pairs(
                n=n,
                m_pairs=m_pairs,
                seed=200000 + seed,
            )

            for method in METHODS:
                print(f"    method={method}", flush=True)

                row = {
                    "benchmark": benchmark,
                    "seed": seed,
                    "method": method,
                    "n": n,
                    "m_pairs": m_pairs,
                }

                try:
                    Y = run_baseline_method(
                        method=method,
                        X=X,
                        q=cfg.Q_MAIN,
                        knn=cfg.KNN_MAIN,
                        tau=cfg.TAU_MAIN,
                        seed=seed,
                    )

                    metrics = downstream_metrics(
                        benchmark=benchmark,
                        Y=Y,
                        Xcanon=Xcanon,
                        rho=rho,
                        pairs=pairs,
                        seed=seed,
                    )

                    row.update(metrics)
                    row["status"] = "ok"
                    row["error"] = ""

                except Exception as exc:
                    for metric in METRICS:
                        row[metric] = np.nan

                    row["status"] = "failed"
                    row["error"] = str(exc)

                    print(f"        WARNING: failed: {exc}", flush=True)

                rows.append(row)

    raw_df = pd.DataFrame(rows)

    raw_path = RESULTS_TABLES_DIR / _raw_table_name(
        "e5_raw",
        "E5_downstream_performance_raw.csv",
    )
    raw_df.to_csv(raw_path, index=False)

    # -----------------------------------------------------------------
    # Summary table with clustered bootstrap intervals
    # -----------------------------------------------------------------
    summary_rows = []

    for method in METHODS:
        sub = raw_df[(raw_df["method"] == method) & (raw_df["status"] == "ok")]

        out = {
            "method": method,
            "n_runs": int(len(sub)),
        }

        for metric in METRICS:
            mean, lo, hi = clustered_bootstrap_mean_ci(
                sub,
                metric=metric,
                n_boot=n_boot,
                seed=2026,
            )

            out[f"{metric}_mean"] = mean
            out[f"{metric}_ci_low"] = lo
            out[f"{metric}_ci_high"] = hi
            out[DISPLAY_METRIC_NAMES[metric]] = format_cell(mean, lo, hi)

        summary_rows.append(out)

    summary_df = pd.DataFrame(summary_rows)

    summary_path = RESULTS_TABLES_DIR / _raw_table_name(
        "e5_summary",
        "E5_downstream_performance_summary.csv",
    )
    summary_df.to_csv(summary_path, index=False)

    # Paper table
    paper_cols = [
        "method",
        "n_runs",
        "Route-cost error",
        "Reachability AUC",
        "Clustering fidelity",
    ]

    paper_df = summary_df[paper_cols].copy()

    table_path = PAPER_TABLES_DIR / _paper_table_name(
        "table05",
        "Table07_4_downstream_performance.csv",
    )
    paper_df.to_csv(table_path, index=False)

    # -----------------------------------------------------------------
    # Paired contrasts involving CDP
    # -----------------------------------------------------------------
    contrast_specs = [
        ("route_cost_error", "CDP", "PCA"),
        ("route_cost_error", "CDP", "Isomap"),
        ("reachability_auc", "CDP", "PCA"),
        ("reachability_auc", "CDP", "Isomap"),
        ("clustering_fidelity", "CDP", "PCA"),
        ("clustering_fidelity", "CDP", "Isomap"),
    ]

    contrast_rows = []

    for metric, method_a, method_b in contrast_specs:
        diff, lo, hi = paired_clustered_bootstrap_contrast(
            raw_df,
            metric=metric,
            method_a=method_a,
            method_b=method_b,
            n_boot=n_boot,
            seed=2026,
        )

        contrast_rows.append(
            {
                "metric": metric,
                "contrast": f"{method_a} - {method_b}",
                "difference": diff,
                "ci_low": lo,
                "ci_high": hi,
                "lower_is_better": LOWER_IS_BETTER[metric],
            }
        )

    contrasts_df = pd.DataFrame(contrast_rows)

    contrasts_path = RESULTS_TABLES_DIR / _raw_table_name(
        "e5_contrasts",
        "E5_downstream_performance_contrasts.csv",
    )
    contrasts_df.to_csv(contrasts_path, index=False)

    print("\nSaved:")
    print(f"  {raw_path}")
    print(f"  {summary_path}")
    print(f"  {contrasts_path}")
    print(f"  {table_path}")

    print("\nPaper Table 7.4 preview:")
    print(paper_df.to_string(index=False))

    print("\nContrasts preview:")
    print(contrasts_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small quick test.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=5000,
        help="Number of bootstrap repetitions.",
    )

    args = parser.parse_args()

    run_e5(
        quick=args.quick,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()