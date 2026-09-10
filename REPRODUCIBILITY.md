# Reproducibility record

## Recorded full-run environment

The author-supplied experiment record preserves the following execution details for the full paper runs.

- Python 3.12.4
- NumPy 2.2.6
- Windows 11
- 12 logical CPUs

The exact historical versions of SciPy, pandas, scikit-learn, Matplotlib, joblib, and umap-learn were not retained in the supplied source artifacts. They are therefore intentionally not assigned invented version pins. `requirements.txt` records the required packages and pins the recorded NumPy version.

## Deterministic experimental settings

The main controlled experiments use benchmark seeds

`42, 0, 1, 2, 3, 4, 5, 6, 7, 8`.

The sampled-pair experiment uses a deterministic NumPy `SeedSequence` rooted at `20260823`, together with benchmark index, benchmark seed, candidate-pair sample size, and replicate index.

## Timing procedure in the release code

The E3 runtime script uses `time.perf_counter()` around one method call for each benchmark-realization record. Python-level peak memory is recorded with `tracemalloc`. The paper-ready runtime summary reports the median and interquartile range across the six benchmarks and ten realizations. Peak-memory values remain in the raw and summary output files but are not part of the manuscript table.

The sampled-pair runtime has a different interpretation by design. It is conditional on a fixed observed point cloud and fitted graph and includes candidate-pair sampling, sampled-operator construction, and eigendecomposition. Graph construction and exact shortest-path computation are excluded from that sampled-pair timing.

## Stored outputs versus reruns

The `results/` and `paper_outputs/` directories contain the numerical outputs used by the manuscript. Timing experiments can change across machines. Stochastic embeddings can also show small environment-dependent numerical differences. Use the included outputs for the reported manuscript values and rerun experiments when independently reproducing or extending the study.

## Subspace-stability uncertainty

The ten fitted subspaces within each benchmark and sample size are the independent realization-level units. Their 45 pairwise distances are dependent. The reported mean pairwise subspace distance is therefore treated as an order-two U-statistic, and its 95% interval uses a delete-one realization jackknife with a Student-t critical value on 9 degrees of freedom. The stored raw E1 pairwise distances are sufficient to recompute these intervals; the expensive E1 fits do not need to be rerun.
