"""convexdp: Convexity-Driven Projection (CDP) for Python.

CDP is a linear dimensionality-reduction method that keeps the directions in
which pairs of nearby points are separated by obstacles, holes or walls, i.e.
pairs whose straight-line distance is much shorter than the walking distance
through the data.

Quick start::

    from convexdp import CDP
    Y = CDP(n_components=2).fit_transform(X)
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

__version__ = "0.1.1"

__all__ = [
    "CDP",
    "CDPWarning",
    "DetourPairs",
    "DisconnectedGraphWarning",
    "UnidentifiedProjectionError",
    "UnidentifiedProjectionWarning",
    "cdp_project",
    "evaluate_projection",
    "subspace_distance",
    "__version__",
]
