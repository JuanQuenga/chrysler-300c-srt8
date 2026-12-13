"""Physical rear shoulder sections. First slope, crown and tight upper return.
Each section is convex and honors both transverse cut edges by construction.
"""

from forge import *
from scipy.interpolate import BSpline
from functools import lru_cache
import os

K = np.array([3420.0, 3650.0, 3790.0, 3930.0, 4070.0, 4230.0, 4380.0, 4460.0, 4520.0, 4586.0])
knots = np.r_[np.repeat(K[0], 3), K, np.repeat(K[-1], 3)]
nx = len(K) + 2
bx = BSpline(knots, np.eye(nx), 3)
W = np.array([1.0, 2.0, 4.0, 8.0, 3.0, 6.0, 11.0])
npowers = len(W)


def values(x):
    a = np.interp(
        x,
        [3420.0, 3740.0, 3920.0, 4160.0, 4430.0, 4586.0],
        [0.393, 0.409, 0.454, 0.517, 0.557, 0.635],
    )
    b = np.interp(
        x,
        [3420.0, 3720.0, 3950.0, 4190.0, 4410.0, 4586.0],
        [0.136, 0.19, 0.224, 0.211, 0.143, 0.082],
    )
    c = np.interp(
        x,
        [3420.0, 3700.0, 3940.0, 4170.0, 4420.0, 4586.0],
        [0.035, 0.018, 0.043, 0.071, 0.037, 0.008],
    )
    d = np.interp(
        x,
        [3420.0, 3700.0, 3940.0, 4170.0, 4420.0, 4586.0],
        [0.039, 0.075, 0.081, 0.114, 0.112, 0.025],
    )
    return np.stack([a, b, c, d, 0.0 * a, 0.0 * a, 0.0 * a], -1)


kn = np.array([knots[j + 1 : j + 4].mean() for j in range(nx)])
prior = values(kn)


def ease(x, t):
    # At the lamp, the position is measured and the upstream tangent is free.
    g = 1.0 - clip((x - 4354.0) / 232.0) ** 3
    return step(3420.0, 3760.0, x) * g * step(0.0, 0.121, t)


def shape(x, t, lo, hi, nom, c, exponent=13.0):
    gain = ease(x, t)
    dy = hi[..., 1] - lo[..., 1]
    h = hi[..., 2] - lo[..., 2]
    u = clip(t)
    basis = u[..., None] ** W[: c.shape[1]]
    coeff = bx(x) @ c
    end = u**exponent
    f = lo[..., 1] + end * dy - h * np.sum((basis - end[..., None]) * coeff, -1)
    return gain * (f - nom)


def shift(x, z, nom, c):
    from sides import top, crown

    lo = crown(x)
    hi = top(x)
    t = (z - lo[..., 2]) / (hi[..., 2] - lo[..., 2]).clip(1.0)
    return shape(x, t, lo, hi, nom, c)


@lru_cache(None)
def coefficients():
    path = A / "shoulder-section.npy"
    if os.getenv("SIDE_PROFILE"):
        path = WORK / (os.environ["SIDE_PROFILE"] + ".npy")
    return np.load(path) if path.exists() and not os.getenv("BASE_SHOULDER") else None


def correction(x, z, y):
    c = coefficients()
    result = np.zeros_like(y, dtype=float)
    if c is None:
        return result
    from sides import crown, top

    k = (x > 3420.0) & (x < 4586.0) & (z >= 932.0) & (z < 1100.0)
    if k.any():
        h = z[k]
        s = x[k]
        q = shift(s, h, y[k], c)
        result[k] = q * step(top(s)[:, 2] + 1.0, top(s)[:, 2], h)
    return result


# The waist is a small tangent roll, distinct from the large radius of the
# shoulder. A height interpolation of two intersecting sheets can introduce
# a false second highlight on either side of a long crease.
@lru_cache(None)
def arris():
    from sides import side, crown

    x = ls(451, 3408.0, 4586.0)
    z = crown(x)[:, 2] + np.array([-12.08, -11.92, 13.92, 14.08])[:, None]
    y = side(x, z, False, soften=False)[:, :, 1]
    left = (y[1] - y[0]) / 0.16
    right = (y[3] - y[2]) / 0.16
    return CubicSpline(
        x, np.array([y[0] + 12.08 * left, left, y[2] - 13.92 * right, right]), axis=1
    )


def round_waist(x, z, y):
    from sides import crown

    j = (x > 3455.0) & (x < 4586.0) & (z >= 920.0) & (z < 968.0)
    if not j.any():
        return
    w = x[j]
    h = z[j] - crown(w)[:, 2]
    t0, m0, t1, m1 = arris()(w)
    a = t0 + h * m0
    b = t1 + h * m1
    k = (m0 - m1).clip(0.16, 0.5) * 3.22
    v = clip(0.5 + 0.5 * (a - b) / k)
    fn = a - k * v * v - np.maximum(0.0, a - b - k)
    k = (
        step(3455.0, 3702.0, w)
        * step(4586.0, 4550.0, w)
        * step(-12.0, -8.1, h)
        * step(14.0, 10.3, h)
    )
    y[j] += k * (fn - y[j])
