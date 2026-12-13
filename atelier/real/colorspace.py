"""Uniform, interpolated camera color response.

The three axes are incoming red, green and blue. No masks or physical
coordinates are available at render time. The response applies to every
ray, including background, wheels, and glass. No color replacement.
"""

import numpy as np
from functools import lru_cache
from pathlib import Path
from numba import njit


@njit(fastmath=True, cache=True)
def transform(buf, lut):
    out = np.empty_like(buf)
    s = len(lut) - 1
    for j in range(len(buf)):
        r = min(1.0, max(0.0, buf[j, 0])) * s
        b = min(1.0, max(0.0, buf[j, 1])) * s
        c = min(1.0, max(0.0, buf[j, 2])) * s
        x = min(int(r), s - 1)
        y = min(int(b), s - 1)
        z = min(int(c), s - 1)
        u = r - x
        v = b - y
        w = c - z
        for i in range(3):
            lo = (1 - v) * ((1 - w) * lut[x, y, z, i] + w * lut[x, y, z + 1, i]) + v * (
                (1 - w) * lut[x, y + 1, z, i] + w * lut[x, y + 1, z + 1, i]
            )
            hi = (1 - v) * ((1 - w) * lut[x + 1, y, z, i] + w * lut[x + 1, y, z + 1, i]) + v * (
                (1 - w) * lut[x + 1, y + 1, z, i] + w * lut[x + 1, y + 1, z + 1, i]
            )
            out[j, i] = buf[j, i] + (1 - u) * lo + u * hi
    return out


@lru_cache(maxsize=4)
def table(key):
    p = Path(__file__).parent / (key + ".npy")
    return np.load(p if p.exists() else p.parent / "work" / p.name)


def calibrate(p, key):
    return transform(np.ascontiguousarray(p.reshape(-1, 3), "f"), table(key)).reshape(p.shape)
