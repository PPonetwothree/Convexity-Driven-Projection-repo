import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd

from src.config import FIGURE_FILES, BENCHMARK_DISPLAY_NAMES, RAW_TABLE_FILES
from src.plotting import save_fig02_subspace_stability


def main():
    summary_path = RAW_TABLE_FILES["e1_summary"]

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Summary file not found: {summary_path}. "
            "Run scripts/02_run_e1_stability.py first."
        )

    df = pd.read_csv(summary_path)

    pdf_path = ROOT / "paper_outputs" / "figures" / FIGURE_FILES["fig02"]
    png_path = pdf_path.with_suffix(".png")

    save_fig02_subspace_stability(df, BENCHMARK_DISPLAY_NAMES, pdf_path)
    save_fig02_subspace_stability(df, BENCHMARK_DISPLAY_NAMES, png_path)

    print(f"Saved Fig. 2 PDF: {pdf_path}")
    print(f"Saved Fig. 2 PNG: {png_path}")


if __name__ == "__main__":
    main()