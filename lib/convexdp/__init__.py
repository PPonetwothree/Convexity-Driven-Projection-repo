"""convexdp: Convexity-Driven Projection (CDP) for Python.

CDP is a linear dimensionality-reduction method that keeps the directions in
which pairs of nearby points are separated by obstacles, holes or walls, i.e.
pairs whose straight-line distance is much shorter than the walking distance
through the data.

Quick start::

    from convexdp import CDP
    Y = CDP(n_components=2).fit_transform(X)

Plots live in :mod:`convexdp.plotting` (needs matplotlib).
"""

from ._core import DetourPairs
from .estimator import CDP, cdp_project
from .exceptions import (
    CDPWarning,
    DisconnectedGraphWarning,
    UnidentifiedProjectionError,
    UnidentifiedProjectionWarning,
)
from .metrics import evaluate_projection, subspace_distance
from .analysis import (
    bootstrap_stability,
    compare_methods,
    detour_scorer,
    neighbors_sweep,
    parameter_sweep,
    tau_sweep,
)
from .minibatch import MiniBatchCDP
from .outliers import DetourOutlierDetector
from .persistence import load, save
from .variants import KernelCDP, SparseCDP, SupervisedCDP

__version__ = "0.2.0"

__all__ = [
    "CDP",
    "CDPWarning",
    "DetourOutlierDetector",
    "DetourPairs",
    "DisconnectedGraphWarning",
    "KernelCDP",
    "MiniBatchCDP",
    "SparseCDP",
    "SupervisedCDP",
    "UnidentifiedProjectionError",
    "UnidentifiedProjectionWarning",
    "bootstrap_stability",
    "cdp_project",
    "compare_methods",
    "detour_scorer",
    "evaluate_projection",
    "load",
    "neighbors_sweep",
    "parameter_sweep",
    "save",
    "subspace_distance",
    "tau_sweep",
    "__version__",
]
