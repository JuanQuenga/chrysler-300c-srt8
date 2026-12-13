"""Stamp tool for the door recess. Four instances share a pressing.
Radius from direct close-ups 84–86. Door surface coordinates are millimetres.
The inner ellipse is blended into the long, shallow mounting land.
"""

from forge import *
from sheet import splitline
from scipy.interpolate import PchipInterpolator

seats = [(2516.0, 908.5, 0.036), (3531.0, 939.8, 0.022)]
# Height rises to the lip at station zero. The two extensions receive
# the gaskets. Form the lip independently of the moving cast handle.
profile = PchipInterpolator(
    [0, 0.13, 0.26, 0.43, 0.61, 0.76, 0.862, 0.921, 0.963, 0.993, 1.022, 1.046, 1.075, 1.12, 1.18],
    [23.8, 23.51, 22.64, 20.24, 16.51, 12.36, 8.78, 6.09, 3.5, 1.36, 0.333, 0.106, 0.035, 0.006, 0],
)
land = PchipInterpolator(
    [-20.0, -7.0, -4.1, -2.61, -1.5, -0.6, 0.0, 1.18, 2.05, 3.44, 5.54, 10.28],
    [3.92, 3.92, 3.87, 3.75, 3.37, 2.57, 1.772, 0.672, 0.256, 0.082, 0.035, 0.0],
)
R, H = 63.77, 37.91


def center(x):
    return 3.69 + 0.447 * (x / 124.0) - 0.468 * (x / 125.0) ** 2


def capsule(u, v):
    # Filleted seats are a little taller over the lock.
    k = np.clip((u + 124.0) / 246.0, 0.0, 1.0)
    a = abs(u + 1.0) - 114.05
    b = abs(v - center(u)) - (7.07 + 2.46 * k)
    return np.hypot(a.clip(0), b.clip(0)) + np.minimum(np.maximum(a, b), 0.0) - 8.95


def local(u, v):
    x = (u + 16.61) / R
    z = (v - 3.71) / H
    k = np.hypot(x, z)
    # A slightly looser turn on the underside where it meets the pedestal.
    a = profile(np.clip(k, 0, 1.18))
    b = land(np.clip(capsule(u, v), -20, 10.28))
    h = clip(1.0 - np.abs(a - b) / 4.82)
    return np.maximum(a, b) + 1.205 * h * h * step(0.0, 2.0, a + b)


def press(x, z, y):
    select = (x > 2377) & (x < 3669) & (z > 845) & (z < 998)
    if not np.any(select):
        return
    xx = x[select]
    zz = z[select]
    for p, h, s in seats:
        y[select] -= local(xx - p, zz - h - s * (xx - p))


def guides():
    edges = []
    for p, h, s in seats:

        def track(x, z):
            edges.append(uv(p + x, h + z + x * s))

        for d in (
            0.13,
            0.26,
            0.43,
            0.61,
            0.76,
            0.862,
            0.921,
            0.947,
            0.963,
            0.984,
            0.993,
            1.009,
            1.022,
            1.046,
            1.075,
            1.12,
            1.18,
            1.24,
        ):
            q = oval(R * d, H * d, int(181 * max(0.33, d)))
            track(q[:, 0] - 16.61, q[:, 1] + 3.71)
        for o in [-4.1, -2.61, -1.5, -0.6, 0.0, 1.18, 2.05, 3.44, 5.54, 10.28]:
            pnt = splitline(rounds(246.0 + 2 * o, 32.04 + 2 * o, 8.95 + o, 10), 2.62, True)
            x, b = pnt.T
            x -= 1.0
            b += np.sign(b) * 2.46 * clip((x + 124.0) / 246.0)
            track(x, center(x) + b)
    return edges
