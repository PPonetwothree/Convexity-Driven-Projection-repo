import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import numpy as np

from src.benchmarks import generate_benchmark
from src.cdp import exact_cdp, eigengap, relative_eigengap


def main():
    print("Running CDP smoke test...")

    X_can, X = generate_benchmark(
        "annulus",
        n=300,
        seed=42,
        damb=10,
    )

    result = exact_cdp(
        X,
        q=2,
        knn=10,
        tau=0.10,
        return_details=True,
    )

    S = result["S"]
    eigvals = result["eigvals"]

    print("n =", X.shape[0])
    print("damb =", X.shape[1])
    print("N_pairs =", result["N_pairs"])
    print("n_admissible =", result["n_admissible"])
    print("p_admissible =", result["p_admissible"])
    print("trace =", result["trace"])
    print("eigengap q=2 =", eigengap(eigvals, q=2))
    print("relative eigengap q=2 =", relative_eigengap(eigvals, q=2))

    symmetry_error = np.linalg.norm(S - S.T)
    min_eig = np.min(eigvals)

    print("symmetry_error =", symmetry_error)
    print("min_eigenvalue =", min_eig)

    assert symmetry_error < 1e-8, "CDP matrix is not symmetric"
    assert min_eig > -1e-8, "CDP matrix is not PSD up to tolerance"
    assert 0 <= result["trace"] <= 1.0 + 1e-8, "Trace outside expected range"

    print("Smoke test passed.")


if __name__ == "__main__":
    main()