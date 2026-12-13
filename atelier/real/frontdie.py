"""Localized transverse coordinates for the pressed front wings in millimetres."""

from forge import *
from scipy.interpolate import NdBSpline


def envelope(x, z, d=None, edge=None, upper=None):
    from sides import top, arches

    if d is None:
        d = arches[0].nearest(uv(x, z))[-1]
    r = 4.0
    a = np.where(
        d < r,
        (np.maximum(d, 0.0) ** 2) / (r * 2.0 * 29.0),
        np.where(d > 27.0, 1.0 - np.maximum(0.0, 35.0 - d) ** 2 / (16.0 * 29.0), (d - 2.0) / 29.0),
    )
    edge = float(os.environ.get("LENS_BLEND", "0.")) if edge is None else edge
    f = smoother(269.0, 321.0, x)
    if edge != 0.0:
        u = clip((x - 269.0) / 61.0)
        w = step(642.0, 687.0, z) * edge
        f = linear(f, u * (2.0 - u), w)
    upper = float(os.environ.get("TOP_BLEND", "0.")) if upper is None else upper
    dz = top(x)[..., 2] - z
    u = clip(dz / 47.0)
    return (
        f
        * smoother(1549.0, 1409.0, x)
        * smoother(405.0, 544.0, z)
        * a
        * linear(smoother(0.0, 39.0, dz), u * (2.0 - u), upper * step(269.0, 318.0, x))
    )


@lru_cache
def die():
    f = os.environ.get("DIE")
    p = WORK / (f + ".npz") if f else A / "front-die.npz"
    if f == "" or not p.exists():
        return
    with np.load(p) as w:
        return (
            NdBSpline((w["a"], w["b"]), w["c"], 3),
            float(w.get("edge", 0.0)),
            float(w.get("upper", 0.0)),
        )


def apply(x, z, y):
    mask = (x > 269.0) & (x < 1549.0) & (z > 405.0)
    if not np.any(mask):
        return
    f = die()
    if f is not None:
        x, z = x[mask], z[mask]
        net, edge, upper = f
        y[mask] += net(uv(x, z)) * envelope(x, z, edge=edge, upper=upper)
