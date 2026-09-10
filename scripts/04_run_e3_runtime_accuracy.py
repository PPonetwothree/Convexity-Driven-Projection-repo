import sys
from pathlib import Path
import argparse
import time
import tracemalloc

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
from src.cdp import exact_cdp
from src.metrics import subspace_distance
from src.variants import (
    sparse_graph_cdp,
    truncated_pair_cdp,
    landmark_cdp,
)


def operator_error(S_variant, S_exact):
    """
    Relative operator-norm error between a computational variant and exact CDP.
    """
    denom = np.linalg.norm(S_exact, ord=2)

    if denom <= 1e-12:
        return np.nan

    return float(np.linalg.norm(S_variant - S_exact, ord=2) / denom)


def timed_run(func, *args, **kwargs):
    """
    Measure runtime and Python-level peak memory for one function call.
    """
    tracemalloc.start()

    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mib = peak / (1024 ** 2)

    return result, elapsed, peak_mib


def run_one(benchmark, seed, quick=False):
    """
    Run exact CDP and three computational variants for one benchmark-seed pair.
    """
    _, X = generate_benchmark(
        benchmark,
        n=1000,
        seed=seed,
        damb=DAMB_MAIN,
    )

    rows = []

    exact, runtime, peak_mib = timed_run(
        exact_cdp,
        X,
        q=Q_MAIN,
        knn=KNN_MAIN,
        tau=TAU_MAIN,
        return_details=True,
    )

    rows.append({
        "benchmark": benchmark,
        "seed": seed,
        "method": "Exact CDP",
        "runtime_s": runtime,
        "peak_memory_mib": peak_mib,
        "E_S": 0.0,
        "E_V": 0.0,
        "n_admissible": exact["n_admissible"],
        "p_admissible": exact["p_admissible"],
        "trace": exact["trace"],
    })

    variant_specs = [
        (
    "Sparse-graph CDP (k=9)",
    sparse_graph_cdp,
    {
        "q": Q_MAIN,
        "knn": KNN_MAIN,
        "tau": TAU_MAIN,
        "knn_sparse": 9 if not quick else 7,
    },
),
        (
    "Truncated-pair CDP",
    truncated_pair_cdp,
    {
        "q": Q_MAIN,
        "knn": KNN_MAIN,
        "tau": TAU_MAIN,
        "rho_quantile": 0.50,
    },
),
        (
            "Landmark CDP",
            landmark_cdp,
            {
                "q": Q_MAIN,
                "knn": KNN_MAIN,
                "tau": TAU_MAIN,
                "n_landmarks": 100 if not quick else 30,
                "seed": seed,
            },
        ),
    ]

    for method_name, func, kwargs in variant_specs:
        approx, runtime, peak_mib = timed_run(
            func,
            X,
            **kwargs,
        )

        E_S = operator_error(approx["S"], exact["S"])
        E_V = subspace_distance(approx["Vq"], exact["Vq"])

        rows.append({
            "benchmark": benchmark,
            "seed": seed,
            "method": method_name,
            "runtime_s": runtime,
            "peak_memory_mib": peak_mib,
            "E_S": E_S,
            "E_V": E_V,
            "n_admissible": approx["n_admissible"],
            "p_admissible": approx["p_admissible"],
            "trace": approx["trace"],
        })

    return rows


def median_iqr(values):
    """
    Median and interquartile range.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan, np.nan

    med = float(np.median(values))
    q1 = float(np.quantile(values, 0.25))
    q3 = float(np.quantile(values, 0.75))

    return med, q1, q3


def run_e3(quick=False):
    if quick:
        benchmarks = ["annulus", "two_room_layout"]
        seeds = [42, 0]
        print("Running QUICK E3 runtime/accuracy test...")
    else:
        benchmarks = BENCHMARKS
        seeds = SEEDS_10
        print("Running FULL E3 runtime/accuracy experiment...")

    all_rows = []

    for benchmark in benchmarks:
        for seed in seeds:
            print(f"Benchmark={benchmark}, seed={seed}")
            rows = run_one(benchmark, seed, quick=quick)
            all_rows.extend(rows)

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(RAW_TABLE_FILES["e3_raw"], index=False)

    method_order = [
        "Exact CDP",
        "Sparse-graph CDP (k=9)",
        "Truncated-pair CDP",
        "Landmark CDP",
    ]

    summary_rows = []

    for method in method_order:
        dfm = raw_df[raw_df["method"] == method]

        runtime_med, runtime_q1, runtime_q3 = median_iqr(dfm["runtime_s"].values)
        memory_med, memory_q1, memory_q3 = median_iqr(dfm["peak_memory_mib"].values)
        ES_med, ES_q1, ES_q3 = median_iqr(dfm["E_S"].values)
        EV_med, EV_q1, EV_q3 = median_iqr(dfm["E_V"].values)

        summary_rows.append({
            "method": method,
            "runtime_median_s": runtime_med,
            "runtime_iqr_low_s": runtime_q1,
            "runtime_iqr_high_s": runtime_q3,
            "peak_memory_median_mib": memory_med,
            "peak_memory_iqr_low_mib": memory_q1,
            "peak_memory_iqr_high_mib": memory_q3,
            "E_S_median": ES_med,
            "E_S_iqr_low": ES_q1,
            "E_S_iqr_high": ES_q3,
            "E_V_median": EV_med,
            "E_V_iqr_low": EV_q1,
            "E_V_iqr_high": EV_q3,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RAW_TABLE_FILES["e3_summary"], index=False)

    table3 = summary_df.copy()

    table3["Runtime, s [IQR]"] = table3.apply(
        lambda r: (
            f"{r['runtime_median_s']:.3f} "
            f"[{r['runtime_iqr_low_s']:.3f}, {r['runtime_iqr_high_s']:.3f}]"
        ),
        axis=1,
    )

    table3["Peak memory, MiB [IQR]"] = table3.apply(
        lambda r: (
            f"{r['peak_memory_median_mib']:.1f} "
            f"[{r['peak_memory_iqr_low_mib']:.1f}, {r['peak_memory_iqr_high_mib']:.1f}]"
        ),
        axis=1,
    )

    table3["E_S"] = table3["E_S_median"].map(lambda x: f"{x:.4g}")
    table3["E_V"] = table3["E_V_median"].map(lambda x: f"{x:.4g}")

    table3 = table3[[
        "method",
        "Runtime, s [IQR]",
        "E_S",
        "E_V",
    ]]

    table3.to_csv(TABLE_FILES["table03"], index=False)

    print("\nSaved raw E3:", RAW_TABLE_FILES["e3_raw"])
    print("Saved summary E3:", RAW_TABLE_FILES["e3_summary"])
    print("Saved paper Table 7.2:", TABLE_FILES["table03"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small quick test instead of full E3.",
    )
    args = parser.parse_args()

    run_e3(quick=args.quick)


if __name__ == "__main__":
    main()