from pathlib import Path
import numpy as np

# -------------------------
# Project paths
# -------------------------
ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"

PAPER_OUTPUTS_DIR = ROOT / "paper_outputs"
PAPER_FIGURES_DIR = PAPER_OUTPUTS_DIR / "figures"
PAPER_TABLES_DIR = PAPER_OUTPUTS_DIR / "tables"

for path in [TABLES_DIR, PAPER_FIGURES_DIR, PAPER_TABLES_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# -------------------------
# Paper-controlled benchmarks
# -------------------------
BENCHMARKS = [
    "annulus",
    "u_shaped_domain",
    "two_room_layout",
    "punctured_swiss_roll",
    "torus",
    "warehouse_layout",
]

BENCHMARK_DISPLAY_NAMES = {
    "annulus": "Annulus",
    "u_shaped_domain": "U-shaped domain",
    "two_room_layout": "Two-room layout",
    "punctured_swiss_roll": "Punctured Swiss roll",
    "torus": "Torus",
    "warehouse_layout": "Warehouse layout",
}

# -------------------------
# Main paper settings
# -------------------------
SEEDS_10 = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]
SAMPLE_SIZES_E1 = [500, 1000, 2000, 5000]

DAMB_MAIN = 10
Q_MAIN = 2
TAU_MAIN = 0.10

# For main controlled comparisons other than theory-aligned E1
KNN_MAIN = 15


def theory_kn(n: int) -> int:
    """
    Theory-aligned schedule used for the E1 sample-size stability experiment:
        k_n = ceil(log(n) log log(n)).
    """
    return int(np.ceil(np.log(n) * np.log(np.log(n))))


# -------------------------
# Numbered paper outputs
# -------------------------
FIGURE_FILES = {
    "fig01": "Fig06_1_controlled_benchmark_geometries.pdf",
    "fig02": "Fig07_1_subspace_stability.pdf",
    "fig03": "Fig07_2_runtime_accuracy_tradeoff.pdf",
    "fig04": "Fig07_3_heldout_retention_calibration.pdf",
    "fig05": "Fig07_4_representative_projections.pdf",
    "fig06": "Fig07_5_metric_task_correlations.pdf",
}

TABLE_FILES = {
    "table02": PAPER_TABLES_DIR / "Table07_1_subspace_stability.csv",
    "appendix_table_a01": PAPER_TABLES_DIR / "Appendix_TableA04_heldout_retention_calibration.csv",
    "table03": PAPER_TABLES_DIR / "Table07_2_runtime_accuracy.csv",
    "table04": PAPER_TABLES_DIR / "Table07_3_baseline_comparison.csv",
    "table04_contrasts": PAPER_TABLES_DIR / "Table07_3_baseline_contrasts.csv",
    "table05": "Table07_4_downstream_performance.csv",
    "table06": "Table07_5_metric_task_correlations.csv",
}
RAW_TABLE_FILES = {
    "e1_raw": TABLES_DIR / "E1_subspace_stability_raw.csv",
    "e1_summary": TABLES_DIR / "E1_subspace_stability_summary.csv",
    "e2_raw": TABLES_DIR / "E2_heldout_retention_raw.csv",
    "e2_summary": TABLES_DIR / "E2_heldout_retention_summary.csv",
    "e3_raw": TABLES_DIR / "E3_runtime_accuracy_raw.csv",
    "e3_summary": TABLES_DIR / "E3_runtime_accuracy_summary.csv",
    "e4_raw": TABLES_DIR / "E4_baseline_comparison_raw.csv",
    "e4_summary": TABLES_DIR / "E4_baseline_comparison_summary.csv",
    "e4_contrasts": TABLES_DIR / "E4_baseline_contrasts.csv",
    "e5_raw": "E5_downstream_performance_raw.csv",
    "e5_summary": "E5_downstream_performance_summary.csv",
    "e5_contrasts": "E5_downstream_performance_contrasts.csv",
    "e6_raw": "E6_metric_task_correlations_raw.csv",
}
# Sampled-pair fidelity outputs
RAW_TABLE_FILES.update({
    "e3b_raw": TABLES_DIR / "E3b_sampled_pair_fidelity_raw.csv",
    "e3b_summary": TABLES_DIR / "E3b_sampled_pair_fidelity_summary.csv",
    "e3b_mean_check": TABLES_DIR / "E3b_sampled_pair_mean_operator_check.csv",
    "e3b_rate": TABLES_DIR / "E3b_sampled_pair_rate_diagnostic.csv",
})
