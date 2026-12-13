"""Regularized variation of half-breadth over the door pressings.
Coordinates are in physical millimetres, measured above the sloping door bottom.
"""

import numpy as np
from scipy.interpolate import BSpline
from forge import step, smoother, A
from functools import lru_cache

Xk = np.array([1310.0, 1530.0, 1850.0, 2240.0, 2680.0, 3060.0, 3345.0, 3490.0, 3640.0])
Zk = np.array([-62.0, -4.0, 34.0, 84.0, 148.0, 242.0, 327.0, 410.0, 494.0, 571.0, 646.0, 725.0])


def knots(v):
    return np.r_[np.tile(v[0], 3), v, np.tile(v[-1], 3)]


W, H = len(Xk) + 2, len(Zk) + 2
bx = BSpline(knots(Xk), np.eye(W), 3)
bz = BSpline(knots(Zk), np.eye(H), 3)


def local(x, z):
    from sides import crown, sillZ, top

    h = z - sillZ(x)
    r = smoother(Xk[0], 1510.0, x) * smoother(Xk[-1], 3330.0, x)
    g = crown(x)[..., 2]
    t = top(x)[..., 2]
    r *= smoother(t - 3.0, g - 12.0, z)
    return x, h, r


def design(x, z):
    x, h, r = local(x, z)
    q = (bx(x)[..., None] * bz(h)[..., None, :]) * r[..., None, None]
    return q.reshape(x.shape + (W * H,))


def derivatives(x, z, d=0.06):
    b = design(x, z)
    f = (design(x + d, z) - design(x - d, z)) / (2 * d)
    g = (design(x, z + d) - design(x, z - d)) / (2 * d)
    return b, f, g


@lru_cache(None)
def read(src):
    return np.load(A / (src + ".npy"))


def delta(x, z, src="door-offset"):
    v = np.zeros_like(x, dtype=float)
    sel = (x > Xk[0]) & (x < Xk[-1]) & (z > 180.0) & (z < 1050.0)
    if np.any(sel):
        w, h, r = local(x[sel], z[sel])
        v[sel] = np.einsum("ij,jk,ik->i", bx(w), read(src), bz(h), optimize=True) * r
    return v


def line_height(x):
    # From the transition observed above the rocker on the driver's side.
    return 39.2 + (x - 1430.0) * 0.003725


def roll(x, z):
    from sides import sillZ

    h = z - sillZ(x)
    k = step(1380.0, 1450.0, x) * step(3430.0, 3355.0, x)
    a = step(1680.0, 2540.0, x)
    v = step(2760.0, 3360.0, x)
    g = 1.95 + 1.25 * a - 1.23 * v
    foot = -2.47 - 0.89 * (1.0 - a) + 0.61 * v
    r = line_height(x)
    # Three millimetre radius where the lower band begins to roll under the door.
    d = h - r
    s = np.sqrt(d * d + 2.37**2)
    above = 0.5 * (s + d)
    below = 0.5 * (s - d)
    u = (1.0 - above / 84.0).clip(0.0, 1.0)
    f = g * u * u * (0.62 + 0.38 * u)
    f += (foot - g) * below / r
    # A short, hemmed paint return on the bottom of each pressing.
    return k * (f - 2.01 * step(6.0, -0.7, h)) * step(168.0, 132.0, h)
