"""Recover the broad quarter-panel shape independently of the flare.
Fit a low-order crown and transverse draw to specular rays at the wall and
the physical cut along the side of the rear lamp. X and Z are world coordinates.
"""

from forge import *
from functools import lru_cache
from sides import crown, aft


def form(p):
    x, z = split(p)
    _, b, t = split(crown(x))
    h = t - z
    base = b + h * (0.159 - 0.000295 * h)
    # Longitudinal drift at the crease, turn under, and very mild draw.
    u = (x - 4310.0) / 340.0
    v = h / 215.0
    cols = np.stack([u**j * v**k for j, k in indices], -1)
    return np.concatenate([cols, base[..., None]], -1)


indices = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (0, 1),
    (1, 1),
    (2, 1),
    (3, 1),
    (0, 2),
    (1, 2),
    (2, 2),
    (0, 3),
    (1, 3),
]


def section(p, c):
    return xyz(p[..., 0], form(p) @ c, p[..., 1])


def deriv(p):
    return [(form(p + 0.111 * d) - form(p - 0.111 * d)) / 0.222 for d in np.eye(2)]


def sample(c, log=False):
    from windowfit import wall_lines
    from diecut import condition, dense, intersection, features, projected, reflections

    eqs = []

    def surface(p):
        return section(p, c)

    for i, k, g in wall_lines():
        pix = dense(i, k, 34)
        p, q, n, l, d = reflections(i, pix, surface)
        x, z = split(p)
        dx, dz = deriv(p)
        a, b, r, w = condition(i, k, p, q, xyz(1.0, dx @ c, 0.0), xyz(0.0, dz @ c, 1.0))
        L = dx * col(a) + dz * col(b)
        L[:, -1] -= r + L @ c
        f = w * g * step(952.0, 941.0, z) / (0.00513 + np.minimum(0.023, abs(r)) * 0.18)
        if k == "chair":
            f *= 0.35
        eqs.append(L * col(f / np.sqrt(len(L))))
        if log:
            axis, value, y, weight = features[k]
            p = projected(l, d, 1, y)
            print(
                k,
                "range of wall error",
                np.percentile(p[:, axis] - value, [10, 50, 90]).round(3),
                "slope RMS",
                np.sqrt(np.mean(r**2)).round(4),
            )
    # The lamp contour is shared. Keep the same points on both parts,
    # including a weak derivative constraint along the vertical edge.
    z = ls(39, 733.0, 950.0)
    p = aft(z)
    D = form(p[:, [0, 2]])
    D[:, -1] -= p[:, 1]
    eqs.append(D / (0.185 * np.sqrt(len(D))))
    # Reference surface through the original measured beltline.
    x, z = np.meshgrid(ls(28, 3960.0, 4660.0), ls(13, 725.0, 951.0))
    u = uv(x, z)
    D = form(u)
    D[..., -1] = 0.0
    eqs.append((D / np.sqrt(x.size) / 1.22).reshape(-1, len(c)))
    # Limit departures from the observed normal field and its curvature.
    dx, dh = deriv(u)
    xx = dx.copy()
    zz = dh.copy()
    xx[..., -1] = 0.0
    zz[..., -1] = 0.0
    eqs.append((xx.reshape(-1, len(c)) / 0.009) / np.sqrt(x.size))
    eqs.append((zz.reshape(-1, len(c)) / 0.0135) / np.sqrt(x.size))
    for f, j, amt in ((dx, 1, 0.00115), (dx, 0, 0.00116), (dh, 1, 0.00137), (dh, 0, 0.0033)):
        a = np.diff(f, axis=j)
        a[..., -1] = 0.0
        eqs.append(a.reshape(-1, len(c)) / (np.sqrt(x.size) * amt))
    scale = np.array([1.82, 3.11, 1.55, 1.04, 2.05, 2.42, 1.95, 1.06, 2.24, 1.32, 1.42, 1.23, 1.45])
    eqs.append(np.c_[np.diag(1.0 / scale), scale * 0.0])
    T = np.vstack(eqs)
    return np.r_[np.linalg.lstsq(T[:, :-1], -T[:, -1], rcond=None)[0], 1.0]


def fit():
    c = np.r_[np.zeros(len(indices)), 1.0]
    for j in range(8):
        c = sample(c, j in [0, 7])
    print("fit", c.round(5))
    return c


@lru_cache(None)
def read():
    return np.load(A / "pressing.npy")


def flank(x, z):
    # Outside the observed points, keep the broad surface of the same
    # section but fade the small drift in the fitted longitudinal crown.
    p = uv(x, z)
    c = read()
    a = form(p)
    safe = form(uv(np.maximum(x, 3940.0), z))
    safe[..., -1] = 0.0
    return a[..., -1] + step(3800.0, 3962.0, x) * (safe @ c)


if __name__ == "__main__":
    np.save(A / "pressing.npy", fit())
