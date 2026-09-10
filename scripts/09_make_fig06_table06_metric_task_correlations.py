"""
Create Fig. 7.5 and Table 7.5: metric--task correlations.

This script links baseline/detour-sensitive metrics from E4 with downstream
task metrics from E5 at the method--benchmark--seed level.

Inputs expected:
    results/tables/E4_baseline_comparison_raw.csv
    results/tables/E5_downstream_performance_raw.csv

Outputs:
    paper_outputs/figures/Fig07_5_metric_task_correlations.pdf
    paper_outputs/tables/Table07_5_metric_task_correlations.csv
    results/tables/E6_metric_task_correlations_raw.csv
"""

from __future__ import annotations

from pathlib import Path
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.config as cfg


# ---------------------------------------------------------------------
# Robust path helpers
# ---------------------------------------------------------------------
def get_dir(name, fallback):
    return Path(getattr(cfg, name, fallback))


RESULTS_TABLES_DIR = get_dir(
    "RESULTS_TABLES_DIR",
    getattr(cfg, "RESULTS_TABLE_DIR", ROOT / "results" / "tables"),
)

PAPER_TABLES_DIR = get_dir(
    "PAPER_TABLES_DIR",
    getattr(cfg, "PAPER_TABLE_DIR", ROOT / "paper_outputs" / "tables"),
)

PAPER_FIGURES_DIR = get_dir(
    "PAPER_FIGURES_DIR",
    getattr(cfg, "PAPER_FIG_DIR", ROOT / "paper_outputs" / "figures"),
)


def table_name(dictionary_name, key, fallback):
    d = getattr(cfg, dictionary_name, {})
    return d.get(key, fallback)


# ---------------------------------------------------------------------
# Method order and display names
# ---------------------------------------------------------------------
METHOD_ORDER = [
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


# ---------------------------------------------------------------------
# Column names
# ---------------------------------------------------------------------
PREDICTOR_CANDIDATES = {
    "Shortcut rate": ["shortcut_rate", "Shortcut rate"],
    "Detour error": ["detour_error", "fixed_pair_detour_error", "Detour error"],
    "Graph stress": ["graph_stress", "graph_distance_stress", "Graph stress"],
    "Trustworthiness": ["trustworthiness", "Trustworthiness"],
}

TASK_CANDIDATES = {
    "Route-cost error": ["route_cost_error", "Route-cost error"],
    "Reachability AUC": ["reachability_auc", "Reachability AUC"],
    "Clustering fidelity": ["clustering_fidelity", "Clustering fidelity"],
}


def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def standardize_within_benchmark(df, columns):
    """
    Standardize each metric within benchmark.

    This reduces between-benchmark scale effects and focuses the correlation
    on method-level variation within each benchmark.
    """
    out = df.copy()

    for col in columns:
        zcol = f"z_{col}"

        def zscore(s):
            s = s.astype(float)
            sd = s.std(ddof=0)
            if not np.isfinite(sd) or sd <= 1e-12:
                return s * 0.0
            return (s - s.mean()) / sd

        out[zcol] = out.groupby("benchmark")[col].transform(zscore)

    return out


def corr_pair(df, x, y, method="pearson"):
    sub = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()

    if len(sub) < 3:
        return np.nan

    if sub[x].std(ddof=0) <= 1e-12 or sub[y].std(ddof=0) <= 1e-12:
        return np.nan

    return float(sub[x].corr(sub[y], method=method))


def clustered_bootstrap_corr(
    df,
    x,
    y,
    method="pearson",
    n_boot=5000,
    seed=2026,
):
    """
    Two-stage clustered bootstrap by benchmark and realization.

    Benchmarks are resampled with replacement. Within each selected benchmark,
    realization seeds are resampled with replacement, and all method rows from
    each selected realization are retained together. This preserves the paired
    repeated-measures structure induced by evaluating every method on the same
    benchmark realization and common evaluation pairs.
    """
    keep = ["benchmark", "seed", "method", x, y]
    sub = df[keep].replace([np.inf, -np.inf], np.nan).dropna()

    if len(sub) < 3:
        return np.nan, np.nan, np.nan, len(sub)

    observed = corr_pair(sub, x, y, method=method)

    benchmarks = sub["benchmark"].unique()
    rng = np.random.default_rng(seed)

    boot = []

    for _ in range(n_boot):
        sampled_benchmarks = rng.choice(
            benchmarks,
            size=len(benchmarks),
            replace=True,
        )

        pieces = []

        for bdraw, b in enumerate(sampled_benchmarks):
            sb = sub[sub["benchmark"] == b]
            seeds = sb["seed"].unique()

            if len(seeds) == 0:
                continue

            sampled_seeds = rng.choice(
                seeds,
                size=len(seeds),
                replace=True,
            )

            for sdraw, seed_value in enumerate(sampled_seeds):
                block = sb[sb["seed"] == seed_value].copy()
                if block.empty:
                    continue
                # Give duplicate draws distinct cluster identifiers while leaving
                # the metric values unchanged.
                block["benchmark"] = f"{b}__boot{bdraw}"
                block["seed"] = f"{seed_value}__boot{sdraw}"
                pieces.append(block)

        if not pieces:
            continue

        boot_df = pd.concat(pieces, ignore_index=True)
        val = corr_pair(boot_df, x, y, method=method)

        if np.isfinite(val):
            boot.append(val)

    if len(boot) == 0:
        return observed, np.nan, np.nan, len(sub)

    lo, hi = np.percentile(boot, [2.5, 97.5])

    return observed, float(lo), float(hi), len(sub)


def fmt_corr(r, lo, hi):
    if not np.isfinite(r):
        return "NA"
    return f"{r:.3f} [{lo:.3f}, {hi:.3f}]"


def make_fig06(merged, predictor_cols, task_cols, output_path):
    """
    Create Fig. 7.5 with points coloured by method.

    For readability, the figure plots one point per method--benchmark mean
    over seeds after within-benchmark standardization.

    Table 7.5 remains based on the full method--benchmark--seed records.
    """
    plot_specs = [
        ("Graph stress", "Route-cost error"),
        ("Detour error", "Route-cost error"),
        ("Shortcut rate", "Route-cost error"),
        ("Graph stress", "Reachability AUC"),
        ("Detour error", "Reachability AUC"),
        ("Trustworthiness", "Clustering fidelity"),
    ]

    # Columns needed for the selected panels
    selected_cols = []
    for pred_name, task_name in plot_specs:
        if pred_name in predictor_cols:
            selected_cols.append(f"z_{predictor_cols[pred_name]}")
        if task_name in task_cols:
            selected_cols.append(f"z_{task_cols[task_name]}")

    selected_cols = sorted(set(selected_cols))

    # Average over seeds within each method--benchmark pair.
    # This reduces 480 seed-level points to 48 method--benchmark points.
    mean_df = (
        merged[["benchmark", "method"] + selected_cols]
        .groupby(["benchmark", "method"], as_index=False)
        .mean(numeric_only=True)
    )

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4), squeeze=False)

    available_methods = [
        m for m in METHOD_ORDER
        if m in set(mean_df["method"].unique())
    ]

    # Let matplotlib choose colours automatically.
    method_to_color = {}
    default_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])

    for idx, method in enumerate(available_methods):
        method_to_color[method] = default_cycle[idx % len(default_cycle)]

    for ax, (pred_name, task_name) in zip(axes.ravel(), plot_specs):
        if pred_name not in predictor_cols or task_name not in task_cols:
            ax.text(
                0.5,
                0.5,
                "Not available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(f"{pred_name} vs {task_name}", fontsize=9)
            continue

        x = f"z_{predictor_cols[pred_name]}"
        y = f"z_{task_cols[task_name]}"

        plot_df = mean_df[["method", x, y]].replace([np.inf, -np.inf], np.nan).dropna()

        for method in available_methods:
            sub = plot_df[plot_df["method"] == method]

            if sub.empty:
                continue

            ax.scatter(
                sub[x],
                sub[y],
                s=34,
                alpha=0.85,
                linewidths=0,
                label=METHOD_DISPLAY.get(method, method),
                color=method_to_color[method],
            )

        r = corr_pair(plot_df, x, y, method="pearson")

        ax.set_title(f"{pred_name} vs {task_name}\nr = {r:.3f}", fontsize=9)
        ax.set_xlabel(pred_name, fontsize=8)
        ax.set_ylabel(task_name, fontsize=8)
        ax.tick_params(labelsize=7)

    # One shared legend at the bottom.
    handles, labels = axes[0, 0].get_legend_handles_labels()

    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=4,
            fontsize=8,
            frameon=True,
            bbox_to_anchor=(0.5, -0.02),
        )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

def run_e6(quick=False, n_boot=5000):
    e4_path = RESULTS_TABLES_DIR / table_name(
        "RAW_TABLE_FILES",
        "e4_raw",
        "E4_baseline_comparison_raw.csv",
    )

    e5_path = RESULTS_TABLES_DIR / table_name(
        "RAW_TABLE_FILES",
        "e5_raw",
        "E5_downstream_performance_raw.csv",
    )

    if not e4_path.exists():
        raise FileNotFoundError(
            f"Cannot find E4 raw file: {e4_path}\n"
            "Run scripts/05_run_e4_baseline_comparison.py first."
        )

    if not e5_path.exists():
        raise FileNotFoundError(
            f"Cannot find E5 raw file: {e5_path}\n"
            "Run scripts/08_run_e5_downstream_performance.py first."
        )

    if quick:
        n_boot = 500
        print("Running E6 in QUICK mode.")

    e4 = pd.read_csv(e4_path)
    e5 = pd.read_csv(e5_path)

    # Keep successful E5 rows if status exists.
    if "status" in e5.columns:
        e5 = e5[e5["status"] == "ok"].copy()

    required_keys = ["benchmark", "seed", "method"]

    for k in required_keys:
        if k not in e4.columns:
            raise ValueError(f"E4 raw file missing key column: {k}")
        if k not in e5.columns:
            raise ValueError(f"E5 raw file missing key column: {k}")

    predictor_cols = {
        name: find_col(e4, candidates)
        for name, candidates in PREDICTOR_CANDIDATES.items()
    }
    predictor_cols = {k: v for k, v in predictor_cols.items() if v is not None}

    task_cols = {
        name: find_col(e5, candidates)
        for name, candidates in TASK_CANDIDATES.items()
    }
    task_cols = {k: v for k, v in task_cols.items() if v is not None}

    if len(predictor_cols) == 0:
        raise ValueError("No predictor metric columns found in E4 raw file.")

    if len(task_cols) == 0:
        raise ValueError("No downstream task columns found in E5 raw file.")

    print("Predictors found:")
    for k, v in predictor_cols.items():
        print(f"  {k}: {v}")

    print("Tasks found:")
    for k, v in task_cols.items():
        print(f"  {k}: {v}")

    e4_keep = required_keys + list(predictor_cols.values())
    e5_keep = required_keys + list(task_cols.values())

    merged = pd.merge(
        e4[e4_keep],
        e5[e5_keep],
        on=required_keys,
        how="inner",
    )

    if quick:
        merged = merged.head(min(len(merged), 80)).copy()

    metric_cols = list(predictor_cols.values()) + list(task_cols.values())
    merged = standardize_within_benchmark(merged, metric_cols)

    raw_out = RESULTS_TABLES_DIR / "E6_metric_task_correlations_raw.csv"
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(raw_out, index=False)

    rows = []

    for pred_name, pred_col in predictor_cols.items():
        for task_name, task_col in task_cols.items():
            x = f"z_{pred_col}"
            y = f"z_{task_col}"

            pearson, p_lo, p_hi, n_obs = clustered_bootstrap_corr(
                merged,
                x,
                y,
                method="pearson",
                n_boot=n_boot,
                seed=2026,
            )

            spearman, s_lo, s_hi, _ = clustered_bootstrap_corr(
                merged,
                x,
                y,
                method="spearman",
                n_boot=n_boot,
                seed=2027,
            )

            rows.append(
                {
                    "predictor": pred_name,
                    "task": task_name,
                    "n_obs": n_obs,
                    "n_benchmarks": merged["benchmark"].nunique(),
                    "pearson_r": pearson,
                    "pearson_ci_low": p_lo,
                    "pearson_ci_high": p_hi,
                    "spearman_rho": spearman,
                    "spearman_ci_low": s_lo,
                    "spearman_ci_high": s_hi,
                    "Pearson r [CI]": fmt_corr(pearson, p_lo, p_hi),
                    "Spearman rho [CI]": fmt_corr(spearman, s_lo, s_hi),
                }
            )

    corr_df = pd.DataFrame(rows)

    corr_summary_path = RESULTS_TABLES_DIR / "E6_metric_task_correlations_summary.csv"
    corr_df.to_csv(corr_summary_path, index=False)

    table6 = corr_df[
        [
            "predictor",
            "task",
            "n_benchmarks",
            "n_obs",
            "Pearson r [CI]",
            "Spearman rho [CI]",
        ]
    ].copy()

    table6_path = PAPER_TABLES_DIR / "Table07_5_metric_task_correlations.csv"
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table6.to_csv(table6_path, index=False)

    fig6_path = PAPER_FIGURES_DIR / "Fig07_5_metric_task_correlations.pdf"
    make_fig06(merged, predictor_cols, task_cols, fig6_path)

    print("\nSaved:")
    print(f"  {raw_out}")
    print(f"  {corr_summary_path}")
    print(f"  {table6_path}")
    print(f"  {fig6_path}")

    print("\nTable 7.5 preview:")
    print(table6.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-boot", type=int, default=5000)

    args = parser.parse_args()

    run_e6(
        quick=args.quick,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()