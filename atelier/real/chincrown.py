"""Second return beside the fog lamp. The three roll radii merge into
a single seam ahead of the wheel. Direction is along the bumper in plan.
"""

from forge import *


def scalar(k, x):
    return float(os.getenv(k, str(x)))


def direction(w):
    # direction is perpendicular to the long sweep of the ledges
    angle = (
        0.354 * step(0.0, 528.0, w) + 0.061 * step(362.0, 637.0, w) + 0.773 * step(661.0, 898.0, w)
    )
    return xyz(-cos(angle), sin(angle), 0.0)


def roll(base, u):
    sg = np.sign(u)
    w = abs(u)
    q = base.copy()
    n = direction(w) * xyz(1.0, sg, 1.0)
    # The upper crease runs through the fog light, rising out of the return
    # and blending into the parting line by the front tire.
    p = q[..., 0, :]
    tip = step(878.0, 821.0, w)
    tang = unit(cross(n, Z))
    for j, (r, h) in enumerate([(1.23, 1.32), (1.93, 2.73), (1.47, 3.97), (0.69, 4.94)], 1):
        q1 = p + r * n - h * Z
        q1 += col(dot(q[..., j, :] - q1, tang) * 0.28) * tang
        q[..., j, :] = mix(q[..., j, :], q1, tip)
    # Continue the outer edge underneath the outboard cheek of the lamp.
    # Face curvature diminishes toward the outermost 80 mm of the side.
    shoulder = step(551.0, 753.0, w) * step(861.0, 768.0, w)
    hold = step(561.0, 662.0, w) * step(846.0, 765.0, w)
    for j, k in [
        (12, 0.3),
        (13, 0.49),
        (14, 0.83),
        (15, 0.99),
        (16, 1.0),
        (17, 0.94),
        (18, 0.86),
        (19, 0.56),
        (20, 0.24),
    ]:
        q[..., j, :] += col(k * shoulder * scalar("WING_RETURN", 3.81)) * n
    tip = q[..., 16, :].copy()
    h = np.minimum(1.0, (q[..., 9, 2] - tip[..., 2]) / 19.3)
    for j, r, k in [
        (12, -7.83, 10.6),
        (13, -7.36, 8.74),
        (14, -3.62, 7.42),
        (15, -0.89, 4.92),
        (16, 0.0, 0.0),
        (17, -0.583, -4.7),
    ]:
        p = tip + col(h * (0.61 + 0.39 * step(825.0, 749.0, w))) * r * n + col(h) * k * Z
        p += col(dot(q[..., j, :] - p, tang)) * tang
        q[..., j, :] = mix(q[..., j, :], p, hold)
    for j, k in [(10, 0.24), (11, 0.581)]:
        a = mix(q[..., 9, :], q[..., 12, :], k)
        q[..., j, :] = mix(q[..., j, :], a, hold)
    return q


def axis(u):
    return direction(abs(u)) * xyz(1.0, np.sign(u), 1.0)


def calm(fn):
    """Keep the broad trend of a fitted correction outboard of the slots. The
    short waves came from single glints and read as ripples in the lip."""
    from scipy.ndimage import gaussian_filter1d

    w = ls(1761, 0.0, 880.0)
    a = fn(w)
    b = gaussian_filter1d(a, 80.0, axis=0, mode="nearest")
    k = step(440.0, 560.0, w) * step(879.0, 820.0, w)
    return CubicSpline(w, mix(a, b, k) if a.ndim == 2 else linear(a, b, k))


@lru_cache(2)
def die(label=None):
    if label == "":
        return
    path = A / "front-chin.npz" if not label else WORK / (label + ".npz")
    if path.exists():
        d = np.load(path)
        return calm(CubicSpline(d["w"], d["m"], bc_type="clamped"))


def cover(q, u):
    fn = die(os.environ.get("CHIN_DIE"))
    if fn is None:
        return q
    a = fn(abs(u).clip(0.0, 880.0))
    z = q[..., 2]
    roll = axis(u) * col(a[..., 0]) + col(a[..., 1]) * Z
    # The aperture and visible surface share this same field.
    return q + col(smoother(370.0, 265.0, z)) * roll


def finish(sect, u):
    q = roll(sect, u)
    fn = die(os.environ.get("CHIN_DIE"))
    if fn is None:
        return q
    b = fn(abs(u).clip(0.0, 880.0))
    k = axis(u)
    top = col(b[..., 0]) * k + col(b[..., 1]) * Z
    base = col(b[..., 2]) * k + col(b[..., 3]) * Z
    for j, t in enumerate(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.032,
            0.066,
            0.092,
            0.119,
            0.16,
            0.246,
            0.388,
            0.713,
            0.853,
            0.957,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ]
    ):
        q[..., j, :] += mix(top, base, t)
    return q
