"""Saving and loading fitted models.

Models are stored with :mod:`joblib` (installed with scikit-learn) together
with the versions that wrote them, so a mismatch can be reported on loading.

.. warning::
   Loading runs Python's ``pickle``: only load files you trust.
"""

from __future__ import annotations

import copy
import os
import warnings
from typing import Any, Union

__all__ = ["load", "save"]

_FORMAT = "convexdp-model/1"

PathLike = Union[str, "os.PathLike[str]"]


def _versions() -> dict:
    import numpy
    import scipy
    import sklearn

    from . import __version__

    return {"convexdp": __version__, "scikit-learn": sklearn.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__}


def save(model: Any, path: Any, *, compact: bool = False, compress: int = 3) -> None:
    """Save a fitted convexdp model (any estimator, really) to ``path``.

    ``compact=True`` drops the training graph (``graph_``) and the stored
    pairs (``pairs_``), which are not needed to ``transform`` new data and
    dominate the file size on large data. Models that need the graph to
    score new points (:class:`~convexdp.DetourOutlierDetector`) keep it.
    """
    import joblib

    obj = model
    if compact and not getattr(model, "_needs_graph", False):
        obj = copy.copy(model)
        for attr in ("graph_", "pairs_"):
            if hasattr(obj, attr):
                setattr(obj, attr, None)
    joblib.dump({"format": _FORMAT, "versions": _versions(), "model": obj}, path, compress=compress)


def load(path: Any, *, check_versions: bool = True) -> Any:
    """Load a model written by :func:`save` (or a plain ``joblib.dump``).

    Warns when the file was written by a different convexdp or scikit-learn
    version. Only load files you trust: this runs ``pickle``.
    """
    import joblib

    payload = joblib.load(path)
    if not (isinstance(payload, dict) and payload.get("format") == _FORMAT):
        return payload  # an estimator saved with joblib.dump directly
    if check_versions:
        saved, now = payload.get("versions", {}), _versions()
        diff = [f"{k} {saved[k]} (now {now[k]})" for k in ("convexdp", "scikit-learn")
                if k in saved and saved[k] != now[k]]
        if diff:
            from .exceptions import CDPWarning

            warnings.warn("Model was saved with " + ", ".join(diff) + "; results may differ.",
                          CDPWarning, stacklevel=2)
    return payload["model"]
