"""Measurements of the yard around the parked car, in metres.
The plane views are diagnostic images. They are never used as textures.
"""

from optics import *
from board import shot
from scipy.ndimage import gaussian_filter
from scipy.interpolate import PchipInterpolator
from functools import lru_cache
from threadpoolctl import threadpool_limits
import sys, os

C = load_cameras("fit-cameras")
south = PchipInterpolator(
    [-0.5, 1.0, 1.85, 3.0, 4.2, 5.5, 6.8, 8.2, 11.0, 14.0, 26.0],
    [-0.001, -0.001, 0.013, 0.037, 0.06, 0.082, 0.111, 0.138, 0.164, 0.17, 0.08],
)
north = PchipInterpolator(
    [-0.5, 1.0, 1.85, 3.4, 7.0, 8.8, 10.1, 11.6, 13.3, 14.6, 15.2, 18, 30.0],
    [-0.001, -0.001, 0.012, 0.026, 0.055, 0.107, 0.171, 0.29, 0.471, 0.604, 0.632, 0.66, 0.67],
)


def clamp(x):
    return x.clip(0.0, 1.0)


def step(a, b, t):
    u = clamp((t - a) / (b - a))
    return u * u * (3.0 - 2.0 * u)


def height(x, y):
    # Crown falls to a shallow gutter at the car and rises to the service doors.
    # Keep all four loaded contact patches on the datum.
    x, y = np.broadcast_arrays(x, y)
    gx = (x - 2.6).clip(-8.0, 9.0)
    dy = -y + 0.1815 * (x - 1.3)
    side = (
        south(y.clip(0.0, 25.0))
        + gx * 0.00715 * step(2.2, 4.0, y)
        + step(4.6, 2.0, y) * (0.013 - 0.0016 * gx) * step(0.9, 1.12, y)
    )
    back = north((-y).clip(0.0, 29.0)) - (gx + 0.9) * 0.00327 * step(-1.0, -2.0, y)
    raised = step(7.0, 11.0, -y)
    back += raised * 0.056 * gx * 0.221
    if os.getenv("PARKED"):
        back += (
            0.124
            * step(-1.3, -5.4, x)
            * step(-7.1, -10.3, y)
            * step(-16.0, -12.0, y)
            * step(-17.0, -12.0, x)
        )
    shoulder = np.where(y >= 0, side, back)
    flat = step(0.966, 1.175, abs(y))
    shoulder = shoulder * flat - 0.00072 * (1.0 - flat)
    fall = (
        step(4.3, 5.7, x) * step(1.6, 0.0, abs(y)) * 0.018
        + step(0.5, -0.4, x) * step(1.8, 0.0, abs(y)) * 0.016
    )
    return shoulder + fall


def plane_uv(x, y, offset=0.0):
    return np.stack([*np.broadcast_arrays(x, y), height(x, y) + offset], -1)


def road(i, uv):
    a = plane(C[i], uv) * 0.001
    for _ in range(6):
        a = plane(C[i], uv, value=height(*a[..., :2].T) * 1000) * 0.001
    return a


@lru_cache(None)
def source(i):
    return np.array(shot(i))


@lru_cache(None)
def outside(i):
    mask = cv2.imread(str(WORK / "silhouettes" / f"{i:02}.png"), 0)
    return cv2.erode(np.where(mask > 127, 0.0, 1.0).astype("f"), np.ones((13, 13), "uint8"))


def plan(name, bounds, ids, px=135, mark=False):
    x0, y0, x1, y1 = bounds
    y, x = np.mgrid[y0 : y1 : 1.0 / px, x0 : x1 : 1.0 / px]
    q = plane_uv(x, y) * 1e3
    out = np.zeros((*x.shape, 3), "f")
    pick = x * 0.0
    for i in ids:
        c = C[i]
        uv = project(c, q).clip(-1.0e5, 1.0e5).astype("f")
        u, v = np.moveaxis(uv, -1, 0)
        sel = (u > 5) & (u < 1435) & (v > 5) & (v < 1075) & (depth(c, q) > 2200)
        sel &= np.max(abs(project(c, q, True) - c[9:11]), axis=2) < 809.0
        ok = cv2.remap(outside(i), uv, None, cv2.INTER_LINEAR)
        d = np.sqrt(np.sum((q - position(c)) ** 2, 2))
        score = (
            (c[6] / np.maximum(200.0, d)) ** 1.4
            * ok
            * sel
            * (0.7 + 0.3 * step(0, 110, np.minimum(u, 1440 - u)))
        )
        replace = pick < score
        if not np.any(replace):
            continue
        pick[replace] = score[replace]
        a = cv2.remap(source(i), uv, None, cv2.INTER_LINEAR)
        out[replace] = a[replace]
    if mark:
        for u in np.arange(np.ceil(x0), x1):
            k = round((u - x0) * px)
            out[:, k] *= 0.5
            for p in range(0, len(out), 4 * px):
                cv2.putText(
                    out,
                    f"{u:.0f}",
                    (k + 2, p + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.51,
                    (0.0, 18.0, 50.0),
                    2,
                )
        for v in np.arange(np.ceil(y0), y1):
            k = round((v - y0) * px)
            out[k] *= 0.5
            for p in range(0, len(out[0]), 6 * px):
                cv2.putText(
                    out,
                    f"{v:.0f}",
                    (p + 3, k - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.51,
                    (0.0, 18.0, 50.0),
                    2,
                )
    cv2.imwrite(
        str(WORK / (name + ".jpg")), out[:, :, ::-1].astype("uint8"), [cv2.IMWRITE_JPEG_QUALITY, 95]
    )


def xy(i):
    rows, cols = np.nonzero(np.ones((1080, 1440), "u1"))
    sel = (rows > 640) & (outside(i)[rows, cols] > 0.5)
    rows = rows[sel][::3]
    cols = cols[sel][::3]
    uv = np.stack([cols, rows], 1)
    p = road(i, uv)
    m = (abs(p[:, 0] - 2.5) < 8.0) & (p[:, 1] > -0.9) & (p[:, 1] < 7.5) & (p[:, 2] > 0.0)
    return p[m], source(i)[rows[m], cols[m]]


def lines():
    q = []
    for i in [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
    ]:
        p, r = xy(i)
        v = r.astype("f")
        w = 0.46 * v[:, 0] + 0.54 * v[:, 1] - v[:, 2]
        likely = (w > 17.0) & (abs(v[:, 0] - v[:, 1]) < 38.0) & (v[:, 0] > v[:, 1] - 6.0)
        q.append(np.c_[p[likely], w[likely], v[likely], np.full(likely.sum(), i)])
    d = np.vstack(q)
    np.save(WORK / "line-sample.npy", d)
    return d


if __name__ == "__main__":
    with threadpool_limits(1):
        if sys.argv[1] == "map":
            plan("roadplan", (-4.0, -5.0, 10.0, 6.0), range(25), 108, True)
        if sys.argv[1] == "lines":
            lines()
