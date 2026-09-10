# Statistical Recovery and Scalable Approximation for Convexity-Driven Projection

This release contains the code, raw results, summarized tables, and paper-ready figures used for the manuscript **Statistical Recovery and Scalable Approximation for Convexity-Driven Projection**.

The release is synchronized with the manuscript terminology. **Sparse-graph CDP (k=9)** constructs a symmetrized 9-nearest-neighbor graph and computes **exact weighted shortest paths on that graph**. No separate approximate-shortest-path algorithm or tolerance is used.

## Directory structure

- `src/` — benchmark generation, exact CDP, computational variants, baselines, metrics, downstream evaluation, and plotting utilities.
- `scripts/` — experiment and figure/table generation scripts.
- `results/tables/` — raw and summarized numerical experiment outputs.
- `paper_outputs/figures/` — paper-ready PDF figures and selected PNG companions.
- `paper_outputs/tables/` — paper-ready CSV/LaTeX tables.
- `REPRODUCIBILITY.md` — recorded execution environment, deterministic seeds, and runtime interpretation.
- `RELEASE_NOTES.md` — synchronization changes made for this release.
- `VALIDATION_REPORT.txt` — release-integrity checks performed before packaging.
- `requirements.txt` — Python dependencies.

## Setup

The recorded full-run environment used Python 3.12.4 and NumPy 2.2.6. Create a fresh environment and install the dependencies.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

See `REPRODUCIBILITY.md` for the environment information preserved with the release.

## First check

Run the smoke test before launching experiments.

```bash
python scripts/00_smoke_test.py
```

The smoke test checks benchmark generation, graph construction, CDP matrix symmetry/positive semidefiniteness, and basic output dimensions.

## Paper experiment map

| Paper component | Main script | Principal stored outputs |
|---|---|---|
| Controlled benchmark geometries, Fig. 6.1 | `01_make_fig01_benchmarks.py` | `paper_outputs/figures/Fig06_1_controlled_benchmark_geometries.pdf` |
| E1 subspace stability/eigengap, Fig. 7.1 and Table 7.1 | `02_run_e1_stability.py` | `E1_subspace_stability_raw.csv`, `E1_subspace_stability_summary.csv`, `Table07_1_subspace_stability.csv` |
| Fig. 7.1 from stored summary | `02b_make_fig02_from_summary.py` | `Fig07_1_subspace_stability.pdf`, `Fig07_1_subspace_stability.png` |
| Correct E1 uncertainty from stored raw pairs | `02c_recompute_e1_jackknife.py` | refreshed E1 summary, Table 7.1, and Fig. 7.1 |
| E2 held-out retention, Fig. 7.3 and Appendix Table A.4 | `03_run_e2_heldout_retention.py` | `E2_heldout_retention_raw.csv`, `E2_heldout_retention_summary.csv`, `Appendix_TableA04_heldout_retention_calibration.csv` |
| E3 computational variants, Table 7.2 | `04_run_e3_runtime_accuracy.py` | `E3_runtime_accuracy_raw.csv`, `E3_runtime_accuracy_summary.csv`, `Table07_2_runtime_accuracy.csv` |
| E4 baseline comparison, Table 7.3 | `05_run_e4_baseline_comparison.py` | `E4_baseline_comparison_raw.csv`, `E4_baseline_comparison_summary.csv`, `Table07_3_baseline_comparison.csv`, contrasts |
| Runtime-accuracy tradeoff, Fig. 7.2 | `06_make_fig03_runtime_tradeoff.py` | `Fig07_2_runtime_accuracy_tradeoff.pdf` |
| Representative projections, Fig. 7.4 | `07_make_fig05_representative_projections.py` | `Fig07_4_representative_projections.pdf` |
| E5 downstream performance, Table 7.4 | `08_run_e5_downstream_performance.py` | `E5_downstream_performance_raw.csv`, `E5_downstream_performance_summary.csv`, `Table07_4_downstream_performance.csv` |
| Metric-task correlations, Fig. 7.5 and Table 7.5 | `09_make_fig06_table06_metric_task_correlations.py` | `E6_metric_task_correlations_raw.csv`, `E6_metric_task_correlations_summary.csv`, `Table07_5_metric_task_correlations.csv`, `Fig07_5_metric_task_correlations.pdf` |
| Appendix graph-connectivity diagnostics, Table A.2 | `10_make_appendix_graph_diagnostics.py` | `Appendix_TableA02_graph_diagnostics.csv` |
| Robustness diagnostic, Appendix Table A.6 | `12_run_appendix_robustness_diagnostic.py` | `E7_robustness_diagnostic_raw.csv`, `Appendix_TableA06_robustness_diagnostic.csv` |
| Sampled-pair fidelity, Appendix Fig. A.1 and Table A.3 | `13_run_sampled_pair_fidelity.py` | all `E3b_sampled_pair_*` files, `Appendix_TableA03_sampled_pair_fidelity.csv`, `Appendix_TableA03_sampled_pair_fidelity.tex`, `Appendix_FigA01_sampled_pair_fidelity.pdf`, `Appendix_FigA01_sampled_pair_fidelity.png` |

## Quick checks

The principal stochastic experiment scripts support a reduced `--quick` mode.

```bash
python scripts/02_run_e1_stability.py --quick
python scripts/03_run_e2_heldout_retention.py --quick
python scripts/04_run_e3_runtime_accuracy.py --quick
python scripts/05_run_e4_baseline_comparison.py --quick --n-boot 200
python scripts/08_run_e5_downstream_performance.py --quick --n-boot 200
python scripts/09_make_fig06_table06_metric_task_correlations.py --quick --n-boot 200
python scripts/13_run_sampled_pair_fidelity.py --quick
```

Quick mode is for code-path validation only and does not reproduce the paper tables.

## Full reproduction

From the repository root, run the following commands in order.

```bash
python scripts/00_smoke_test.py
python scripts/01_make_fig01_benchmarks.py
python scripts/02_run_e1_stability.py
python scripts/02b_make_fig02_from_summary.py
python scripts/03_run_e2_heldout_retention.py
python scripts/04_run_e3_runtime_accuracy.py
python scripts/06_make_fig03_runtime_tradeoff.py
python scripts/05_run_e4_baseline_comparison.py --n-boot 5000
python scripts/07_make_fig05_representative_projections.py
python scripts/08_run_e5_downstream_performance.py --n-boot 5000
python scripts/09_make_fig06_table06_metric_task_correlations.py --n-boot 5000
python scripts/10_make_appendix_graph_diagnostics.py
python scripts/12_run_appendix_robustness_diagnostic.py
python scripts/13_run_sampled_pair_fidelity.py
```

The full scripts can be computationally expensive. The release already includes the raw and summarized outputs used by the paper, so figure/table-only scripts can be rerun from stored results where provided.

## Computational variants

The E3 comparison uses four methods.

- **Exact CDP** — symmetrized `k=15` graph with exact weighted shortest paths.
- **Sparse-graph CDP (k=9)** — symmetrized `k=9` graph with exact weighted shortest paths; this isolates graph sparsification.
- **Truncated-pair CDP** — uses the exact `k=15` graph, forms the usual admissible set, and retains admissible pairs at or below the median admissible graph distance.
- **Landmark CDP** — uses 100 uniformly sampled landmark nodes and landmark-mediated distances.

All three graph/pair-set variants use full candidate-pair normalization, as in the manuscript.

## Sampled-pair CDP

`13_run_sampled_pair_fidelity.py` implements the sampled-pair estimator aligned with the conditional concentration proposition. Candidate pairs are drawn independently and uniformly **with replacement** from all `n(n-1)/2` unordered pairs; inadmissible draws contribute zero; the operator is divided by `M`.

The full design uses

- six benchmarks;
- ten benchmark seeds;
- `M = 1000, 2500, 5000, 10000, 25000, 50000, 100000`;
- 20 pair-sampling replicates for each benchmark-seed-`M` combination.

The stored raw file contains 8,400 sampled operators. The stored rate diagnostic reports an overall log-log slope of `-0.508687` for median absolute operator error versus `M`. Among 5,322 sampled operators satisfying the empirical Davis-Kahan separation condition, the stored run records zero numerical violations of the corresponding envelope.

## Realization-level uncertainty for subspace stability

The E1 point estimate is the mean of all pairwise subspace distances among the ten independently fitted subspaces. The 45 pairwise distances are dependent because pairs share realizations. The paper therefore treats the mean pairwise distance as an order-two U-statistic and uses a **delete-one realization jackknife** for its 95% interval. The independent resampling units are the ten fitted realizations, not the 45 pairwise distances.

`02_run_e1_stability.py` computes this interval directly during a full E1 run. When the stored raw E1 output is already available, `02c_recompute_e1_jackknife.py` refreshes the E1 summary, Table 7.1, and Fig. 7.1 without rerunning graph construction or CDP fitting.

## Corrected clustered bootstrap for Table 7.5

The metric-task correlation script uses the manuscript-aligned repeated-measures bootstrap. It resamples

1. benchmark clusters, then
2. realization seeds within each selected benchmark, while
3. carrying all method rows from a selected realization together.

This preserves the dependence induced by evaluating all methods on the same benchmark realization. The included `Table07_5_metric_task_correlations.csv` contains the refreshed 5,000-repetition confidence intervals.

## Stored outputs and timing

Raw numerical results used to make the paper tables are retained under `results/tables/`. Paper-ready artifacts are retained under `paper_outputs/`. Timing values can vary across machines; use the included timing outputs for the manuscript values and rerun timing experiments only when a new hardware/software environment is intentionally being evaluated.
