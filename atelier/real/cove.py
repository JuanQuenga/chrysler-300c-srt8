"""Longitudinal fade-out of the pressed arch across the rear door."""

from forge import *
from functools import lru_cache
from scipy.interpolate import BSpline


def knots(s):
    return BSpline(np.r_[np.repeat(s[0], 3), s, np.repeat(s[-1], 3)], np.eye(len(s) + 2), 3)


xx = np.array(
    [
        3080.0,
        3195.0,
        3285.0,
        3351.0,
        3401.0,
        3437.0,
        3474.0,
        3507.0,
        3541.0,
        3576.0,
        3609.0,
        3644.0,
        3674.0,
        3706.0,
        3739.0,
        3771.0,
        3805.0,
        3842.0,
        3904.0,
    ]
)
dd = np.array(
    [
        0.0,
        19.0,
        29.0,
        37.0,
        46.0,
        54.0,
        67.0,
        81.0,
        98.0,
        110.0,
        123.0,
        134.0,
        147.0,
        163.0,
        184.0,
        210.0,
        248.0,
        331.0,
        428.0,
    ]
)
bx = knots(xx)
bd = knots(dd)
dims = (len(xx) + 2, len(dd) + 2)


def terms(p):
    x, z = split(p)
    a = 3911.0 - x
    d = (a * a + (z - 360.0) ** 2) ** 0.5 - 412.0
    k = (
        step(3080.0, 3302.0, x)
        * step(3884.0, 3762.0, x)
        * step(948.0, 864.0, z)
        * step(427.0, 664.0, z)
    )
    k *= step(7.0, 25.0, d) * step(424.0, 302.0, d)
    k *= 1.0 - step(3660.0, 3792.0, x) * step(812.0, 891.0, z)
    return bx(x), bd(d.clip(0.0, 428.0)), k


def design(p):
    a, b, k = terms(p)
    return (a[:, :, None] * b[:, None, :] * k[:, None, None]).reshape(len(p), -1)


def delta(p, c):
    a, b, k = terms(p)
    return k * np.sum((a @ c) * b, axis=1)


@lru_cache(None)
def weights():
    if "RETURN_PROFILE" in os.environ:
        if not os.getenv("RETURN_PROFILE"):
            return
        return np.load(WORK / (os.environ["RETURN_PROFILE"] + ".npy"))
    f = A / "door-return.npy"
    if f.is_file():
        return np.load(f)


def apply(x, z, y):
    c = weights()
    if c is None:
        return
    keep = (x >= 3080.0) & (x < 3884.0) & (z >= 427.0) & (z <= 948.0)
    if keep.any():
        y[keep] += delta(uv(x[keep], z[keep]), c)
