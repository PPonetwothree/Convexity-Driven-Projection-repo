"""Exceptions and warnings raised by :mod:`convexdp`."""

from __future__ import annotations

__all__ = [
    "CDPWarning",
    "DisconnectedGraphWarning",
    "UnidentifiedProjectionError",
    "UnidentifiedProjectionWarning",
]


class CDPWarning(UserWarning):
    """Base class for every warning emitted by :mod:`convexdp`."""


class DisconnectedGraphWarning(CDPWarning):
    """The k-nearest-neighbour graph has more than one connected component.

    Pairs whose endpoints lie in different components have no finite graph
    distance and therefore contribute nothing to the detour operator. Increase
    ``n_neighbors`` if the data are supposed to form one connected domain.
    """


class UnidentifiedProjectionWarning(CDPWarning):
    """The leading CDP subspace is not uniquely determined by the data."""


class UnidentifiedProjectionError(RuntimeError):
    """The leading CDP subspace is not uniquely determined by the data.

    Attributes
    ----------
    status : str
        One of ``"zero_operator"`` (no detour pairs were found),
        ``"rank_below_q"`` (fewer than ``n_components`` non-zero eigenvalues)
        or ``"unseparated"`` (the eigengap after the last requested component
        is numerically zero, so the subspace is arbitrary).
    eigenvalues : numpy.ndarray
        All eigenvalues of the detour operator, in decreasing order.
    """

    def __init__(self, message: str, status: str, eigenvalues: object = None) -> None:
        super().__init__(message)
        self.status = status
        self.eigenvalues = eigenvalues
