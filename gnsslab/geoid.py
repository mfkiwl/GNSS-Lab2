"""Height above sea level ↔ height above the ellipsoid, anywhere on Earth.

GNSS gives heights above the WGS 84 ellipsoid, maps and phones above mean sea
level. The difference is the geoid height N (−107 … +85 m): h = H + N. It comes
from the worldwide model EGM96 (data/geoid), interpolated bilinearly between grid
points 0.25° apart. National height systems differ from EGM96 by up to a metre or
so, more in a few places.
"""

from __future__ import annotations

import functools
import math
import os

import numpy as np

STEP = 0.25                     # grid spacing [°]


@functools.lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    """N [cm], rows from 90° N to 90° S, columns from 180° W eastwards."""
    path = os.path.join(os.path.dirname(__file__), "data", "geoid", "egm96_15.npz")
    with np.load(path) as f:
        d = f["delta_cm"].astype(np.int32)
    return np.cumsum(np.cumsum(d, axis=0), axis=1)


def geoid_height(lat: float, lon: float) -> float:
    """Height of the geoid above the ellipsoid [m] at lat, lon [°]."""
    g = _grid()
    y = (90.0 - min(max(lat, -90.0), 90.0)) / STEP
    x = ((lon + 180.0) % 360.0) / STEP
    i = min(int(y), g.shape[0] - 2)
    j = math.floor(x)
    v, u = y - i, x - j
    a, b = j % g.shape[1], (j + 1) % g.shape[1]            # goes on across 180°
    return float((1 - v) * ((1 - u) * g[i, a] + u * g[i, b])
                 + v * ((1 - u) * g[i + 1, a] + u * g[i + 1, b])) / 100.0


def above_sea_level(lat: float, lon: float, h: float) -> float:
    """Height above the ellipsoid [m] → height above sea level [m]."""
    return h - geoid_height(lat, lon)


def above_ellipsoid(lat: float, lon: float, level: float) -> float:
    """Height above sea level [m] → height above the ellipsoid [m]."""
    return level + geoid_height(lat, lon)
