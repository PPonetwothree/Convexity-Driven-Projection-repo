"""
Create Fig. 4: runtime-accuracy tradeoff for exact CDP and computational variants.

This script reads the raw E3 runtime/accuracy output and creates a paper-ready
figure. It does not rerun CDP.

Expected input:
    results/tables/E3_runtime_accuracy_raw.csv

Expected output:
    paper_outputs/figures/Fig07_2_runtime_accuracy_tradeoff.pdf
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Make project imports work when called from command line
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PAPER_FIGURES_DIR, RAW_TABLE_FILES, FIGURE_FILES


DISPLAY_NAMES = {
    "annulus": "Annulus",
    "u_shaped_domain": "U-shaped domain",
    "two_room_layout": "Two-room layout",
    "punctured_swiss_roll": "Punctured Swiss roll",
    "torus": "Torus",
    "warehouse_layout": "Warehouse layout",
}


METHOD_ORDER = [
    "Exact CDP",
    "Sparse-graph CDP (k=9)",
    "Truncated-pair CDP",
    "Landmark CDP",
]


MARKERS = {
    "Exact CDP": "*",
    "Sparse-graph CDP (k=9)": "o",
    "Truncated-pair CDP": "s",
    "Landmark CDP": "^",
}


def _find_column(df, candidates):
    """
    Return the first matching column from a list of candidate names.
    This makes the script robust to small naming differences.
    """
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of these columns were found: {candidates}")


def make_fig04():
    raw_path = ROOT / RAW_TABLE_FILES["e3_raw"]

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Could not find E3 raw results at:\n{raw_path}\n\n"
            "Run this first:\n"
            "python scripts\\04_run_e3_runtime_accuracy.py"
        )

    df = pd.read_csv(raw_path)

    benchmark_col = _find_column(df, ["benchmark", "Benchmark"])
    method_col = _find_column(df, ["method", "Method"])
    runtime_col = _find_column(df, ["runtime_s", "runtime", "Runtime", "Runtime_s"])
    ev_col = _find_column(df, ["E_V", "EV", "subspace_error", "E_V_median"])

    df = df.copy()
    df = df[df[method_col].isin(METHOD_ORDER)]

    # Summary across seeds for each benchmark-method pair
    summary = (
        df.groupby([benchmark_col, method_col], as_index=False)
        .agg(
            runtime_median=(runtime_col, "median"),
            runtime_q25=(runtime_col, lambda x: np.percentile(x, 25)),
            runtime_q75=(runtime_col, lambda x: np.percentile(x, 75)),
            ev_median=(ev_col, "median"),
            ev_q25=(ev_col, lambda x: np.percentile(x, 25)),
            ev_q75=(ev_col, lambda x: np.percentile(x, 75)),
        )
    )

    benchmarks = [b for b in DISPLAY_NAMES if b in summary[benchmark_col].unique()]

    n_bench = len(benchmarks)
    ncols = 3
    nrows = int(np.ceil(n_bench / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.4 * nrows), squeeze=False)
    axes = axes.ravel()

    for ax, bench in zip(axes, benchmarks):
        sub = summary[summary[benchmark_col] == bench]

        for method in METHOD_ORDER:
            row = sub[sub[method_col] == method]
            if row.empty:
                continue

            row = row.iloc[0]

            x = row["runtime_median"]
            y = row["ev_median"]

            xerr = np.array(
                [
                    [max(x - row["runtime_q25"], 0.0)],
                    [max(row["runtime_q75"] - x, 0.0)],
                ]
            )
            yerr = np.array(
                [
                    [max(y - row["ev_q25"], 0.0)],
                    [max(row["ev_q75"] - y, 0.0)],
                ]
            )

            ax.errorbar(
                x,
                y,
                xerr=xerr,
                yerr=yerr,
                marker=MARKERS[method],
                linestyle="none",
                capsize=3,
                markersize=6 if method != "Exact CDP" else 9,
                label=method,
            )

        ax.set_title(DISPLAY_NAMES.get(bench, bench))
        ax.set_xlabel("Runtime, seconds")
        ax.set_ylabel(r"Subspace error $E_V$")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    # Hide unused panels if any
    for ax in axes[len(benchmarks):]:
        ax.axis("off")

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, -0.01),
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    out_path = PAPER_FIGURES_DIR / FIGURE_FILES["fig03"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print("Saved Fig. 7.2 to:", out_path)


if __name__ == "__main__":
    make_fig04()