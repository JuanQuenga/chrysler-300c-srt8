"""A local fairing layer shared by the quarter panel and the door edge.
Distance is measured from the crown of the wheel opening. The field is
identically zero at the wheel opening, door shoulder and bumper boundary.
"""

from forge import *
from functools import lru_cache
import os
from scipy.interpolate import BSpline

SX = np.arange(3425.0, 4401.0, 51.0)
SD = np.array(
    [
        0.0,
        17.0,
        27.0,
        34.0,
        41.0,
        48.0,
        56.0,
        68.0,
        83.0,
        97.0,
        109.0,
        117.0,
        125.0,
        134.0,
        146.0,
        162.0,
        184.0,
        208.0,
    ]
)
if os.getenv("FINE_ROLL", "1"):
    SX = np.array(
        [
            3435.0,
            3540.0,
            3620.0,
            3675.0,
            3721.0,
            3758.0,
            3794.0,
            3827.0,
            3855.0,
            3884.0,
            3912.0,
            3938.0,
            3966.0,
            3995.0,
            4024.0,
            4058.0,
            4095.0,
            4143.0,
            4207.0,
            4295.0,
            4400.0,
        ]
    )
    SD = np.array(
        [
            0.0,
            17.0,
            27.0,
            34.0,
            41.0,
            48.0,
            55.0,
            62.0,
            69.0,
            76.0,
            83.0,
            90.0,
            98.0,
            106.0,
            113.0,
            119.0,
            125.0,
            134.0,
            146.0,
            162.0,
            184.0,
            208.0,
        ]
    )


def knots(s):
    return BSpline(
        np.r_[np.repeat(s[0], 3), s, np.repeat(s[-1], 3)], np.eye(len(s) + 2), 3, extrapolate=True
    )


bx, bd = knots(SX), knots(SD)
dims = (len(SX) + 2, len(SD) + 2)


def distance(x, z):
    return np.hypot((x - 3911.0) * 0.995, (z - 356.0)) - 421.0


def terms(x, z):
    d = distance(x, z)
    k = (
        step(SX[0], 3551.0, x)
        * step(SX[-1], 4257.0, x)
        * step(6.0, 28.0, d)
        * step(184.0, 151.0, d)
        * step(919.0, 896.0, z)
        * step(564.0, 708.0, z)
    )
    return bx(x), bd(np.clip(d, 0.0, 208.0)), k


def design(p):
    a, b, w = terms(*split(p))
    return (a[:, :, None] * b[:, None, :] * w[:, None, None]).reshape((len(p), -1))


def delta(p, coeff):
    a, b, w = terms(*split(p))
    return w * np.sum((a @ coeff) * b, axis=-1)


@lru_cache(None)
def coefficients():
    if "ARCH_PROOF" in os.environ:
        if not os.environ["ARCH_PROOF"]:
            return None
        return np.load(WORK / (os.environ["ARCH_PROOF"] + ".npy"))
    path = A / "quarter-cam.npy"
    if path.is_file():
        return np.load(path)


def apply(x, z, y):
    c = coefficients()
    if c is None:
        return
    mask = (x > SX[0]) & (x < SX[-1]) & (z > 564.0) & (z < 919.0)
    if mask.any():
        y[mask] += delta(uv(x[mask], z[mask]), c)
