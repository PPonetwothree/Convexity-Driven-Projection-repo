from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from src.config import (
    BENCHMARKS,
    BENCHMARK_DISPLAY_NAMES,
    DAMB_MAIN,
    theory_kn,
)
from src.benchmarks import generate_benchmark
from src.cdp import build_knn_graph


RESULTS_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
PAPER_TABLES_DIR = PROJECT_ROOT / "paper_outputs" / "tables"


def fmt_float(x, digits=4):
    if pd.isna(x):
        return "--"
    return f"{float(x):.{digits}f}"


def find_stability_file():
    """
    Prefer the final Table 2 file if present.
    Otherwise use the E1 summary file and filter to n=5000.
    """

    candidates = [
        PAPER_TABLES_DIR / "Table07_1_subspace_stability.csv",
        PAPER_TABLES_DIR / "Table07_1_stability_results.csv",
        RESULTS_TABLES_DIR / "Table07_1_subspace_stability.csv",
        RESULTS_TABLES_DIR / "Table07_1_stability_results.csv",
        RESULTS_TABLES_DIR / "E1_subspace_stability_summary.csv",
        RESULTS_TABLES_DIR / "E1_stability_table.csv",
    ]

    for path in candidates:
        if path.exists():
            return path

    print("Could not find E1/Table 2 stability file.")
    print("\nChecked these paths:")
    for path in candidates:
        print(f"  - {path}")

    print("\nAvailable CSV files in results/tables:")
    if RESULTS_TABLES_DIR.exists():
        for path in sorted(RESULTS_TABLES_DIR.glob("*.csv")):
            print(f"  - {path.name}")

    print("\nAvailable CSV files in paper_outputs/tables:")
    if PAPER_TABLES_DIR.exists():
        for path in sorted(PAPER_TABLES_DIR.glob("*.csv")):
            print(f"  - {path.name}")

    raise FileNotFoundError("Could not locate stability/Table 2 CSV file.")


def get_value(row, possible_columns, default=np.nan):
    for col in possible_columns:
        if col in row.index:
            return row[col]
    return default


def select_stability_row(stability, benchmark, n, knn):
    """
    Select the correct benchmark row.

    If the file is the final Table 2 file, it may not contain n/knn columns.
    In that case, one benchmark row is expected and is used directly.

    If the file is the full E1 summary file, it contains multiple sample sizes.
    Then we filter to n=5000, and if available also damb and knn.
    """

    srow = stability[stability["benchmark"] == benchmark].copy()

    if "n" in srow.columns:
        srow = srow[srow["n"] == n]

    if "damb" in srow.columns:
        srow = srow[srow["damb"] == DAMB_MAIN]

    if "knn" in srow.columns:
        srow = srow[srow["knn"] == knn]

    if len(srow) == 0:
        return None

    return srow.iloc[0]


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

    # Fallback
    return A


def main():
    n = 5000
    seed = 42
    knn = theory_kn(n)

    stability_path = find_stability_file()
    output_path = PAPER_TABLES_DIR / "Appendix_TableA02_graph_diagnostics.csv"

    print(f"Using stability file: {stability_path}")
    print(f"n = {n}, seed = {seed}, knn = {knn}")
    print()

    stability = pd.read_csv(stability_path)

    if "benchmark" not in stability.columns:
        raise ValueError(
            "The stability file must contain a column named 'benchmark'.\n"
            f"Available columns are:\n{list(stability.columns)}"
        )

    rows = []

    for benchmark in BENCHMARKS:
        print(f"Processing {benchmark}...")

        X = choose_lifted_data(
            generate_benchmark(
                benchmark,
                n=n,
                seed=seed,
                damb=DAMB_MAIN,
            )
        )

        G = build_knn_graph(X, knn=knn)

        n_components, labels = connected_components(
            G,
            directed=False,
            return_labels=True,
        )

        component_sizes = np.bincount(labels)
        largest_component_fraction = component_sizes.max() / len(labels)

        srow = select_stability_row(stability, benchmark, n, knn)

        if srow is None:
            p_hat = np.nan
            trace = np.nan
            eigengap = np.nan
            relative_gap = np.nan
            dsub = np.nan
        else:
            p_hat = get_value(
                srow,
                [
                    "p_admissible_mean",
                    "p_hat_tau",
                    "p_admissible",
                    "p_tau",
                ],
            )

            trace = get_value(
                srow,
                [
                    "trace_mean",
                    "trace",
                    "trace_S",
                    "operator_trace",
                ],
            )

            eigengap = get_value(
                srow,
                [
                    "eigengap_mean",
                    "eigengap_q2_mean",
                    "eigengap_q2",
                    "eigengap",
                    "delta_q",
                ],
            )

            relative_gap = get_value(
                srow,
                [
                    "relative_eigengap_mean",
                    "relative_eigengap_q2_mean",
                    "relative_eigengap_q2",
                    "relative_gap",
                    "relative_eigengap",
                ],
            )

            dsub = get_value(
                srow,
                [
                    "Dsub_mean",
                    "subspace_distance_mean",
                    "D_sub",
                    "d_sub",
                    "mean_pairwise_subspace_distance",
                ],
            )

        rows.append(
            {
                "Benchmark": BENCHMARK_DISPLAY_NAMES.get(benchmark, benchmark),
                "n": n,
                "knn": knn,
                "Components": int(n_components),
                "Largest-component fraction": f"{largest_component_fraction:.3f}",
                "p_hat_tau": fmt_float(p_hat, 4),
                "trace_S": fmt_float(trace, 4),
                "eigengap_q2": fmt_float(eigengap, 5),
                "relative_gap": fmt_float(relative_gap, 3),
                "D_sub": fmt_float(dsub, 4),
            }
        )

    out = pd.DataFrame(rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    print()
    print(f"Saved: {output_path}")
    print()
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()