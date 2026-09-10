import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd

from src.config import BENCHMARK_DISPLAY_NAMES, RAW_TABLE_FILES, TABLE_FILES, FIGURE_FILES
from src.metrics import pairwise_u_jackknife_ci
from src.plotting import save_fig02_subspace_stability


def main():
    raw_path = RAW_TABLE_FILES["e1_raw"]
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw E1 file not found: {raw_path}")

    raw_df = pd.read_csv(raw_path)
    summary_rows = []

    for benchmark in raw_df["benchmark"].dropna().unique():
        for n in sorted(raw_df.loc[raw_df["benchmark"] == benchmark, "n"].dropna().unique()):
            df_bn = raw_df[(raw_df["benchmark"] == benchmark) & (raw_df["n"] == n)]
            fit_rows = df_bn[df_bn["Dsub"].isna()]
            dist_rows = df_bn[df_bn["Dsub"].notna()]

            pair_records = []
            for _, row in dist_rows.iterrows():
                seed_a, seed_b = str(row["seed"]).split("-", 1)
                pair_records.append((seed_a, seed_b, row["Dsub"]))

            mean, low, high, se = pairwise_u_jackknife_ci(pair_records, confidence=0.95)

            summary_rows.append({
                "benchmark": benchmark,
                "n": int(n),
                "q": int(fit_rows["q"].iloc[0]),
                "damb": int(fit_rows["damb"].iloc[0]),
                "knn": int(fit_rows["knn"].iloc[0]),
                "tau": float(fit_rows["tau"].iloc[0]),
                "p_admissible_mean": fit_rows["p_admissible"].mean(),
                "trace_mean": fit_rows["trace"].mean(),
                "eigengap_mean": fit_rows["eigengap"].mean(),
                "relative_eigengap_mean": fit_rows["relative_eigengap"].mean(),
                "Dsub_mean": mean,
                "Dsub_ci_low": low,
                "Dsub_ci_high": high,
                "Dsub_jackknife_se": se,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RAW_TABLE_FILES["e1_summary"], index=False)

    n_table = int(summary_df["n"].max())
    table2 = summary_df[summary_df["n"] == n_table][[
        "benchmark",
        "p_admissible_mean",
        "trace_mean",
        "eigengap_mean",
        "relative_eigengap_mean",
        "Dsub_mean",
        "Dsub_ci_low",
        "Dsub_ci_high",
    ]].copy()
    table2.to_csv(TABLE_FILES["table02"], index=False)

    fig02_pdf = ROOT / "paper_outputs" / "figures" / FIGURE_FILES["fig02"]
    fig02_png = fig02_pdf.with_suffix(".png")
    save_fig02_subspace_stability(summary_df, BENCHMARK_DISPLAY_NAMES, fig02_pdf)
    save_fig02_subspace_stability(summary_df, BENCHMARK_DISPLAY_NAMES, fig02_png)

    print(f"Updated E1 summary: {RAW_TABLE_FILES['e1_summary']}")
    print(f"Updated Table 2: {TABLE_FILES['table02']}")
    print(f"Updated Fig. 7.1 PDF: {fig02_pdf}")
    print(f"Updated Fig. 7.1 PNG: {fig02_png}")


if __name__ == "__main__":
    main()
