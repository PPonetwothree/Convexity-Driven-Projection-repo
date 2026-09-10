# Release notes

## 2026-08-23 stability-uncertainty correction

- Replaced the normal interval that treated 45 pairwise subspace distances as independent with a delete-one realization jackknife over the ten independently fitted subspaces.
- Preserved every E1 point estimate and recomputed only uncertainty limits from the stored raw pairwise distances.
- Regenerated Table 7.1 and Figure 7.1 from the corrected realization-level uncertainty calculation.
- Added `02c_recompute_e1_jackknife.py` so the corrected E1 summary and figure can be reproduced from stored raw output without rerunning CDP fits.
- Added a PNG companion for the corrected Figure 7.1.

This release is synchronized with the final manuscript and consolidates the complete experimental record.

- Merged the full sampled-pair fidelity experiment into the main package, including the generating script, 8,400-record raw output, summaries, rate diagnostic, mean-operator check, appendix table, figure, and run summary.
- Standardized the computational-variant name to **Sparse-graph CDP (k=9)** in source code, stored results, Table 7.2, and Figure 7.2. The numerical E3 outputs were not recomputed because the stored method already used exact weighted shortest paths on the `k=9` graph.
- Regenerated Figure 7.2 from the stored E3 raw data after the terminology synchronization.
- Synchronized paper-ready Table 7.2 with the manuscript columns. Python-level peak-memory diagnostics remain available in the E3 raw/summary files.
- Included the corrected metric-task correlation bootstrap that resamples benchmarks and then realization blocks while carrying all methods within a realization together.
- Added the full 5,000-bootstrap correlation summary as `results/tables/E6_metric_task_correlations_summary.csv`.
- Replaced the incomplete README with a complete experiment-to-paper map, quick/full commands, sampled-pair protocol, and output descriptions.
- Added an explicit reproducibility record and removed temporary text files and Python bytecode caches.
