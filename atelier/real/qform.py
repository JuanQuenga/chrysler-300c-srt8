"""Lateral adjustment to the upper rear shoulder.
All basis functions vanish at the common cuts with the door waist,
deck, blacklight return and the lens. Coordinates are millimetres.
"""

from forge import *
from scipy.interpolate import BSpline
from functools import lru_cache
from pathlib import Path
import os

Xk = np.array(
    [
        3350.0,
        3520.0,
        3675.0,
        3770.0,
        3870.0,
        3960.0,
        4060.0,
        4170.0,
        4260.0,
        4375.0,
        4470.0,
        4520.0,
        4586.0,
    ]
)
Uk = np.array([0.0, 0.163, 0.322, 0.512, 0.697, 0.831, 1.0])


def knots(v):
    return np.r_[np.repeat(v[0], 3), v, np.repeat(v[-1], 3)]


bx = BSpline(knots(Xk), np.eye(len(Xk) + 2), 3)
bu = BSpline(knots(Uk), np.eye(len(Uk) + 2), 3)
size = (len(Xk) + 2, len(Uk) + 2)


def upos(x, z):
    from sides import crown, top

    lo = crown(x)[..., 2]
    hi = top(x)[..., 2]
    return (z - lo) / np.maximum(hi - lo, 1.0)


def influence(x, u):
    return (
        step(3350.0, 3643.0, x)
        * step(4586.0, 4561.0, x)
        * step(0.0, 0.066, u)
        * step(1.0, 0.981, u)
    )


def basis(x, u):
    return (bx(x)[..., None] * bu(u)[..., None, :] * influence(x, u)[..., None, None]).reshape(
        x.shape + (-1,)
    )


def design(p):
    x, z = split(p)
    u = upos(x, z)
    return basis(x, u)


def apply(p, c):
    x, z = split(p)
    u = upos(x, z)
    return np.sum((bx(x) @ c.reshape(size)) * bu(u), axis=-1) * influence(x, u)


@lru_cache(maxsize=1)
def params():
    src = A / "reflection-die.npy"
    if os.getenv("NO_GLINTS") or not src.is_file():
        return None
    return np.load(src)


def roll(x, z):
    c = params()
    y = np.zeros_like(z, dtype=float)
    if c is None:
        return y
    k = (x >= 3350.0) & (x < 4586.0) & (z >= 915.0) & (z < 1093.0)
    if k.any():
        y[k] = apply(uv(x[k], z[k]), c)
    return y
