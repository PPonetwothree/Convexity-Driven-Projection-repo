# Convexity-Driven Projection (CDP)

**A detour-aware approach to linear dimensionality reduction.**

Two locations may be close in straight-line distance yet require a long journey around a wall, hole or obstacle. CDP looks for these misleadingly close pairs in a point cloud using graph shortest paths. It learns linear projection directions that retain their geometric signal, rather than directions chosen solely to maximize variance.

![Constructed elliptical cylinder: original geometry, PCA and CDP projections](docs/assets/cylinder_cdp_pca.png)

*Illustration from the deliberately constructed elliptical-cylinder comparison (fixed realization 200). PCA and CDP optimize different objectives. This is not evidence of universal CDP superiority.*

The research studies population subspace recovery, finite-sample stability, computational approximations and held-out direction retention, together with comparisons on six controlled geometries and four separate constructed CDP–PCA examples. The graph is an estimate of geometry: shortcuts, poor connectivity or a weak eigengap can make CDP unreliable or unidentified.

## Use CDP as a Python library

The `convexdp` package in `lib/convexdp/` is a general-purpose, pip-installable implementation with a scikit-learn API. It is independent of the frozen study code below.

```bash
pip install convexdp
```

```python
from convexdp import CDP
Y = CDP(n_components=2).fit_transform(X)
```

It adds exact and landmark geodesics, truncated-pair and robust reweighting variants, clear errors when the projection is not identified, synthetic datasets, diagnostics and a `convexdp` command-line tool. Start with the [usage manual](docs/usage.md); [docs/library.md](docs/library.md) has the full reference.

## Installation (Windows CMD)

Use Python 3.12 (the reference run used Python 3.12.10). From the repository root:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python --version
python -E -s -m pip install -r requirements.txt
python -E -s -m pip check
python -E -s -m pytest -q tests
```

## Reproduce the study

Run the commands in order from the repository root. No generated dataset or result is needed to start.

```cmd
python -E -s experiments\run_study.py --mode quick --stage e1
python -E -s experiments\pilot.py
python -E -s experiments\run_study.py --mode full --stage e1 --resume
python -E -s experiments\run_study.py --mode full --stage main --resume
python -E -s experiments\cdp_pca_mechanisms\run_demonstrations.py --resume
python -E -s experiments\generate_paper_outputs.py
```

The quick run is isolated and does not produce manuscript results. The full run uses the frozen seeds, candidate-pair normalization, calibration design and uncertainty procedures of the 2026-11-09 release. The availability-only pilot must reproduce the frozen calibration size of 1,000; it is not used to tune retention outcomes. The `--resume` option is for interrupted runs with unchanged code and settings. For a completely fresh reproduction, preserve or move any existing `outputs/`, `results/` and `plots/` directories before starting. Do not reuse checkpoints from a different protocol or changed scientific code. Full runs can be computationally expensive. Execution times are machine dependent.

An optional full quick diagnostic (`python -E -s experiments/run_study.py --mode quick`) exercises exceptional cases, including unidentified operators. A quick CDP operator need not be identified. Check method failure statuses before treating outputs as valid. Full reporting checks record counts and method statuses.

## Repository structure

- `lib/convexdp/`: the installable `convexdp` library (see `docs/library.md`); packaged by `pyproject.toml`.
- `src/cdp/`: shared CDP algorithms, benchmarks, variants, metrics, baselines and statistical routines.
- `config/`: frozen main-study protocol and constructed-study reporting configuration.
- `experiments/`: executable pilot, full studies and reporting.
- `tests/`: numerical and protocol checks.
- `docs/assets/`: selected README illustration only.
- `outputs/`: generated raw records, arrays, checkpoints and statistical summaries (ignored by Git).
- `results/paper/`, `results/appendix/`: numbered manuscript tables, generated locally (ignored).
- `plots/paper/`, `plots/appendix/`: numbered manuscript PDF figures, generated locally (ignored).

## Manuscript output mapping

The numbering follows the manuscript; the experimental protocol remains that of the 9 November 2026 archival release. Supplementary figures and tables continue the main sequence. Empirical tables are generated as LaTeX tabular fragments and CSVs of the displayed cells; the raw numeric summaries remain in `outputs/full/summary/` and `outputs/mechanisms/`. The three static tables (1: dimension protocol, 8: notation, 13: baseline settings) are not numerical experiments. Their settings are documented in the protocol and manuscript.

| Item | Content |
|---|---|
| Fig01 | Controlled benchmark geometries |
| Fig02 / Table02 | Subspace stability |
| Fig03 / Table03 | Runtime and approximation fidelity |
| Fig04 / Table11 | Independent held-out retention |
| Fig05 / Table04 | Representative projections and embedding metrics |
| Fig06 / Table05 | Constructed cylinder comparison |
| Table06 | Downstream performance |
| Fig07 / Table07 | Metric–task correlations |
| Table09 | Stability endpoint diagnostics |
| Fig08 / Table10 | Sampled-pair fidelity |
| Table12 | Prespecified paired method contrasts |
| Table14 | Gaussian coordinate perturbation robustness |
| Fig09 / Fig10 / Table15 / Table16 | Constructed comparisons, common loop probes and intrinsic-metric diagnostics |

The reporting step generates 10 numbered PDF figures and 13 empirical tables (CSV and LaTeX) from the full runs, not from bundled snapshots. The historical exploration and manuscript compilation tools belong to the original archival release, which is not included here. This repository reproduces the frozen final experimental designs, not their exploratory selection history.

## Reference computing environment

| Component | Reference configuration |
|---|---|
| Operating system | Windows 11, build 26200, 64-bit |
| Processor | 12th Gen Intel Core i7-1255U |
| CPU cores / logical processors | 10 / 12 |
| Physical memory reported by Windows | 15.69 GiB |
| Python | 3.12.10, 64-bit (MSC v.1943) |
| Main-study computational threads | 1 |
| OpenBLAS | 0.3.30 |
| NumPy / SciPy | 2.3.5 / 1.17.0 |
| scikit-learn / UMAP-learn | 1.8.0 / 0.5.12 |
| Numba / llvmlite / PyNNDescent | 0.67.0 / 0.49.0 / 0.6.0 |
| pandas / Matplotlib | 2.2.3 / 3.10.8 |

The complete pinned dependency list is in `requirements.txt`. Experimental parameters are in the configuration files. The main study records its execution environment and protocol information alongside its outputs.

## Notes on reproducibility

- All experiments use fixed random seeds, benchmark definitions, sample sizes, hyperparameters and statistical procedures specified in the supplied configuration files. Retain these settings when reproducing the manuscript.
- Numerical results may vary across hardware platforms, operating systems and numerical-library implementations, even with fixed random seeds and pinned dependency versions. Assess agreement using appropriate numerical tolerances and the reported precision.
- Computational runtimes depend on hardware, software configuration and execution conditions. Identical execution times or relative runtime rankings are not guaranteed.
- Nonlinear embedding methods may exhibit cross-environment variability despite fixed random seeds.
- For a fresh reproduction, use a clean Python environment with the specified dependencies and do not reuse previously generated outputs or checkpoints.
- All empirical tables and manuscript figures are generated locally from the supplied source code. Precomputed experimental outputs are not included, apart from the explanatory illustration in `docs/assets/`.

## Citation and rights

Suman Sanyal, Adlino Vital Afonso, Soumya Chanda, and Yash Gautam, *Population Subspace Recovery and Controlled Approximation for Convexity-Driven Projection* (manuscript under review, 2026). See `CITATION.cff`.

## Credits and licence

- CDP method and study code: Suman Sanyal, Adlino Vital Afonso, Soumya Chanda and Yash Gautam.
- `convexdp` library maintainer: Aadi Singh (aadisingh263702@gmail.com).

The `convexdp` library (`lib/convexdp/`) is BSD 3-Clause licensed; the rest of this repository is licensed under the Apache License 2.0. See `LICENSE`, `NOTICE` and `LICENSE_STATUS.md`.
