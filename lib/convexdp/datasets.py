"""Synthetic point clouds with holes, walls and obstacles.

These are the six controlled geometries from the CDP study. Each generator
samples the 2-D or 3-D shape uniformly, rescales it to unit diameter and
centres it, then appends ``n_features - intrinsic_dim`` columns of small
Gaussian noise. They are drawn with an ordinary ``random_state`` and do not
reproduce the paper's frozen seed streams (use ``src/cdp`` for that).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import pdist
from sklearn.utils import check_random_state

__all__ = [
    "BENCHMARKS",
    "make_annulus",
    "make_benchmark",
    "make_punctured_swiss_roll",
    "make_torus",
    "make_two_rooms",
    "make_u_shape",
    "make_warehouse",
]

Array = NDArray[np.float64]


def _rejection(
    n: int, rs: np.random.RandomState, draw: Callable[[int], Array], keep: Callable[[Array], NDArray[np.bool_]]
) -> Array:
    out: list = []
    total = 0
    while total < n:
        P = draw(max(2 * (n - total), 64))
        P = P[keep(P)]
        out.append(P)
        total += len(P)
    return np.concatenate(out)[:n]


def _annulus(n: int, rs: np.random.RandomState) -> Array:
    a = rs.uniform(0, 2 * np.pi, n)
    lo, hi = 0.35, 1.0
    r = np.sqrt(rs.uniform(lo * lo, hi * hi, n))
    return np.column_stack((r * np.cos(a), r * np.sin(a)))


def _torus(n: int, rs: np.random.RandomState) -> Array:
    u, v = rs.uniform(0, 2 * np.pi, (2, n))
    R, r = 1.0, 0.35
    return np.column_stack(((R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)))


def _square(side: float, rs: np.random.RandomState) -> Callable[[int], Array]:
    return lambda m: rs.uniform(0, side, (m, 2))


def _u_shape(n: int, rs: np.random.RandomState) -> Array:
    side, w = 2.0, 0.45
    return _rejection(n, rs, _square(side, rs), lambda P: (P[:, 0] <= w) | (P[:, 0] >= side - w) | (P[:, 1] <= w))


def _two_rooms(n: int, rs: np.random.RandomState) -> Array:
    def keep(P: Array) -> NDArray[np.bool_]:
        in_wall = (P[:, 0] >= 0.95) & (P[:, 0] <= 1.05)
        in_door = (P[:, 1] >= 0.85) & (P[:, 1] <= 1.15)
        return ~in_wall | in_door

    return _rejection(n, rs, _square(2.0, rs), keep)


def _warehouse(n: int, rs: np.random.RandomState) -> Array:
    centers, h = (0.8, 2.0, 3.2), 0.25

    def keep(P: Array) -> NDArray[np.bool_]:
        blocked = np.zeros(len(P), bool)
        for cx in centers:
            for cy in centers:
                blocked |= (np.abs(P[:, 0] - cx) <= h) & (np.abs(P[:, 1] - cy) <= h)
        return ~blocked

    return _rejection(n, rs, _square(4.0, rs), keep)


def _swiss(n: int, rs: np.random.RandomState) -> Array:
    def draw(m: int) -> Array:
        return np.column_stack((rs.uniform(1.5 * np.pi, 4.5 * np.pi, m), rs.uniform(0.0, 2.0, m)))

    def keep(P: Array) -> NDArray[np.bool_]:
        t, h = P[:, 0], P[:, 1]
        return ~((t >= 7.0) & (t <= 9.0) & (h >= 0.7) & (h <= 1.3))

    th = _rejection(n, rs, draw, keep)
    t, h = th[:, 0], th[:, 1]
    return np.column_stack((t * np.cos(t), h, t * np.sin(t)))


_GENERATORS: Dict[str, Callable[[int, np.random.RandomState], Array]] = {
    "annulus": _annulus,
    "u_shape": _u_shape,
    "two_rooms": _two_rooms,
    "punctured_swiss_roll": _swiss,
    "torus": _torus,
    "warehouse": _warehouse,
}

#: Names accepted by :func:`make_benchmark`.
BENCHMARKS: Tuple[str, ...] = tuple(_GENERATORS)


def make_benchmark(
    name: str,
    n_samples: int = 1000,
    *,
    n_features: int = 10,
    noise: float = 0.01,
    random_state: Any = None,
    return_shape: bool = False,
) -> Union[Array, Tuple[Array, Array]]:
    """Sample one of the controlled geometries listed in :data:`BENCHMARKS`.

    Parameters
    ----------
    name : str
        One of ``"annulus"``, ``"u_shape"``, ``"two_rooms"``,
        ``"punctured_swiss_roll"``, ``"torus"``, ``"warehouse"``.
    n_samples : int
        Number of points.
    n_features : int
        Ambient dimension (at least the shape's own dimension, 2 or 3).
    noise : float
        Standard deviation of the extra nuisance coordinates.
    random_state : int, RandomState instance or None
    return_shape : bool
        Also return the noise-free shape coordinates (unit diameter).

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    shape : ndarray of shape (n_samples, 2 or 3), only if ``return_shape``.
    """
    if name not in _GENERATORS:
        raise ValueError(f"Unknown benchmark {name!r}; choose from {BENCHMARKS}.")
    if n_samples < 1:
        raise ValueError("n_samples must be positive.")
    rs = check_random_state(random_state)
    raw = _GENERATORS[name](n_samples, rs)
    if n_features < raw.shape[1]:
        raise ValueError(f"{name} needs n_features >= {raw.shape[1]}.")
    raw = raw - raw.mean(axis=0)
    scale = float(pdist(raw).max()) if n_samples > 1 else 1.0
    shape = raw / (scale or 1.0)
    X = np.column_stack((shape, rs.normal(0.0, noise, (n_samples, n_features - shape.shape[1]))))
    return (X, shape) if return_shape else X


def _factory(name: str, doc: str) -> Callable[..., Any]:
    def make(n_samples: int = 1000, **kwargs: Any) -> Union[Array, Tuple[Array, Array]]:
        return make_benchmark(name, n_samples, **kwargs)

    make.__name__ = f"make_{name}"
    make.__doc__ = f"{doc}\n\nSee :func:`make_benchmark` for the keyword arguments."
    return make


make_annulus = _factory("annulus", "Planar ring with inner radius 0.35 and outer radius 1.")
make_u_shape = _factory("u_shape", "U-shaped planar domain; the two arms are close but not connected at the top.")
make_two_rooms = _factory("two_rooms", "Two square rooms separated by a wall with a single door.")
make_punctured_swiss_roll = _factory("punctured_swiss_roll", "3-D Swiss roll with a rectangular hole.")
make_torus = _factory("torus", "3-D torus surface with radii 1 and 0.35.")
make_warehouse = _factory("warehouse", "Square floor with a 3x3 grid of square obstacles.")
