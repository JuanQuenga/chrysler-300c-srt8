"""Swept bonnet stamping. Cross sections share the rolled edge round the lamp,
the longitudinal center rib, the narrow shoulder bevel, and the fender creases.
The axes of the part are in millimetres. u runs from the spine to the wing seam.
"""

from forge import *
from nose import seam, hi
from sides import top

front = np.vstack([seam(ls(203)), hi(ls(117)[1:])])
lead = CubicSpline(front[:, 1] / 706.0, front, bc_type="natural")
rise = fn(
    [
        [147.5, 857.45],
        [181, 870.1],
        [237, 883.4],
        [335, 902.92],
        [488, 924.9],
        [672, 946.32],
        [848, 965.3],
        [985, 980.13],
        [1102, 993.48],
        [1208, 1005.85],
    ]
)


# Rolling a sharp section over a press radius. Slope and curvature agree at both ends.
def blend(d, width, left, right, tangent_delta):
    s = clip(d / width + 0.5)
    return linear(left, right, wave(s)) + 1.5 * tangent_delta * width * s * s * (1.0 - s) ** 2


def cowl(u):
    q = u * u
    return xyz(1208.0 + 220.0 * q * (0.52 + 0.48 * q), u * 748.0, 1005.85 - 15.85 * q)


def section(t):
    xc = linear(147.5, 1208.0, t)
    xw = linear(269.0, 1428.0, t)
    w = top(xw)
    relax = step(1270.0, 1445.0, xw) ** 2
    delta = 30.5 * relax
    delta *= 1.0 / (step(1270.0, 1445.0, 1428.0) ** 2)
    return xc, xw, w[..., 1] - delta, rise(xc), w[..., 2] + 0.28852459 * delta


# The fitted shoulder and its correction patch belong to the same die.
# A blank override disables both for repeats of the initial optical survey.
installed = (
    (A / "bonnet-press.npz").is_file() and "HSTAMP" not in os.environ and "HCACHE" not in os.environ
)
waist = float(os.environ.get("HWAIST", 0.147 if installed else 0.0))
cut = float(os.environ.get("HCUT", 0.117 if installed else 0.18))
tip = float(os.environ.get("HTIP", 0.65 if installed else 0.0))


def valley(t):
    # mean y coordinate of the bevel, and its apparent width in plan
    b = 410.6 + 198.8 * t + 1.0 * sin(2 * pi * t) + -1.43 * np.exp(-t / 0.0635)
    w = 26.5 + 20.9 * np.exp(-t / 0.091) - 17.1 * step(0.13, 1.0, t) - 7.82 * np.exp(-t / 0.0788)
    if waist:
        a = smoother(0.039, 0.209, t) * smoother(0.96, 0.72, t)
        b -= waist * a * w * (1.0 + tip * gauss((t - 0.247) / 0.119))
        w *= 1.0 - a * cut
    return b, w


def fillets(t, w):
    # Solve on the observed front cut, then ease into the narrow stamped rib.
    # Width here is the span over which the tangent changes, not a radius.
    def softmin(a, b):
        return 0.5 * (a + b - np.sqrt((a - b) ** 2 + 1.0))

    return softmin(w * 0.855, 19.35) + 39.74 * np.exp(-t / 0.0584), softmin(
        0.91 * w, 19.7
    ) + 10.65 * np.exp(-t / 0.0614)


def character(t):
    b, w = valley(t)
    return b / section(t)[2]


def rib(y, t):
    # A narrow folded centerline continues onto the painted molding above the grille.
    w = 18.9 - 7.6 * step(0.0, 0.89, t)
    d = sqrt(y * y + 2.4**2)
    crown = blend(d - w, 0.721 * w, 1.0 - d / w, 0.0, 1.0 / w)
    return 5.59 * step(0.895, 0.383, t) * crown


d1 = fn(
    [
        [0.0, 24.53],
        [0.043, 16.75],
        [0.092, 10.6],
        [0.157, 6.13],
        [0.313, 3.19],
        [0.48, 3.04],
        [0.76, 4.2],
        [1.0, 8.25],
    ]
)
d2 = fn(
    [
        [0.0, 1.89],
        [0.044, 4.4],
        [0.096, 5.6],
        [0.175, 6.83],
        [0.35, 6.2],
        [0.59, 5.52],
        [0.8, 5.37],
        [1.0, 4.96],
    ]
)


def stamp(u, t, as_parts=False):
    xc, xw, ys, zc, zk = section(t)
    y = u * ys
    b, w = valley(t)
    a = b - 0.5 * w
    c = b + 0.5 * w
    zc = zc + -0.73 * np.exp(-t / 0.0419)
    za = zc - d1(t)
    zb = zk + d2(t)
    # transverse arched face, bevel tangent and outer crown
    r = y / a
    s = (y - c) / (ys - c)
    ha = zc - d1(t) * (0.712 * r * r + 0.288 * r**4)
    m = (zb - za) / w
    hb = za + (y - a) * m
    crown = 3.15 + 1.15 * sin(pi * t) + 11.29 * np.exp(-t / 0.047)
    hc = linear(zb, zk, s) + crown * s * (1.0 - s)
    plate = blend(y - a, fillets(t, w)[0], ha, hb, m + 2.576 * d1(t) / a)
    z = blend(y - c, fillets(t, w)[1], plate, hc, (zk - zb + crown) / (ys - c) - m)
    if as_parts:
        return (xc, xw, ys, zc, za, zb, zk, m)
    z += rib(y, t)
    return z


# Outer rail and center are fixed throughout. The 1-2 mm residual of
# the actual hood edge spreads out as a die fillet, rather than carrying
# tiny changes of curvature from the hem onto the Class A face.
@lru_cache(maxsize=1)
def end_blend():
    from scipy.ndimage import gaussian_filter1d

    y = ls(2825)
    e = lead(y)
    xx = e[:, 0] - linear(147.5, 269.0, y * y * (0.76 + 0.24 * y * y))
    q = np.stack([xx, e[:, 2] - stamp(y, 0.0)], 0)
    widths = np.array(
        [0.0, 0.5, 1.13, 2.0, 3.5, 5.0, 7.0, 9.0, 12.0, 16.0, 21.0, 27.0, 35.0, 44.0, 57.0, 77.0]
    )
    smooth = []
    for s in widths:
        a = gaussian_filter1d(q, s * 4, axis=1, mode="reflect") if s else q
        # Keep the exact outboard rail and the slender pressed center rib.
        keep = step(0.027, 0.164, y) * step(1.0, 0.883, y)
        smooth.append(q + keep * (a - q))
    return [RectBivariateSpline(widths, y, m) for m in np.stack(smooth, 1)]


def leading(u, t):
    a, b = end_blend()
    width = 51.0 * (1.0 - np.exp(-t / 0.135))
    return a.ev(width, u), b.ev(width * 1.25, u)


def basic(u, t):
    u, t = np.broadcast_arrays(abs(np.asarray(u)), t)
    xc, xw, ys, zc, zk = section(t)
    q = u * u
    f0 = q * (0.76 + 0.24 * q)
    f1 = q * (0.52 + 0.48 * q)
    dx, shift = leading(u, t)
    # Smooth redistribution of the swept leading and trailing contours
    fraction = linear(f0, f1, wave(t))
    x = linear(xc, xw, fraction) + dx * smoother(0.42, 0.0, t)
    z = stamp(u, t)
    z += shift * np.exp(-((t / 0.055) ** 2)) * smoother(0.182, 0.067, t)
    z += step(0.763, 1.0, t) * (cowl(u)[..., 2] - stamp(u, 1.0))
    # The pressed rib dies before the rear lip.
    z = linear(z, cowl(u)[..., 2] + (t - 1.0) * 96.0, step(0.875, 0.999, t) * 0.51)
    return xyz(x, u * ys, z)


stations = np.array([0.0, 0.067, 0.143, 0.265, 0.399, 0.523, 0.637, 0.753, 0.895, 1.0])
weights = CubicSpline(stations, np.eye(len(stations))[:, 1:-1], bc_type="natural")


def die_influence(u, t):
    # Four degrees of freedom per station. Crown, upper and lower shoulders
    # and a low-order change to the shape of the middle.
    u, t = np.broadcast_arrays(np.abs(u), t)
    _, _, ys, _, _ = section(t)
    y = u * ys
    b, w = valley(t)
    a = b - 0.5 * w
    c = b + 0.5 * w
    r = y / a
    s = (y - c) / (ys - c)
    f = 0.712 * r * r + 0.288 * r**4
    C, A, B, M = np.eye(4)
    ha = C + col(f) * (A - C) + col(4 * r * r * (1.0 - r * r)) * M
    hb = A + col((y - a) / w) * (B - A)
    hc = B * col(1.0 - s)
    m = (B - A) / col(w)
    plate = blend(
        col(y - a), col(fillets(t, w)[0]), ha, hb, m - ((A - C) * 2.576 - 8.0 * M) / col(a)
    )
    z = blend(col(y - c), col(fillets(t, w)[1]), plate, hc, -B / col(ys - c) - m)
    return (z[..., None] * weights(t)[..., None, :]).reshape(u.shape + (-1,))


def placing():
    return (
        np.load(A / "hood-die.npz")["controls"]
        if (A / "hood-die.npz").is_file()
        else np.zeros(4 * (len(stations) - 2))
    )


press = placing()
if np.any(press) and (installed or os.getenv("HREDUCTION")):
    # Change the flank angle without moving the spine or the wing seam.
    move = float(os.getenv("HREDUCTION", "-.246")) * np.array(
        [1.37, 5.41, 6.19, 4.64, 3.82, 2.49, 1.96, 1.05]
    )
    lo = float(os.getenv("HLOWER", ".35" if installed else ".44"))
    press[8:16] -= move * lo
    press[16:24] += move * (1.0 - lo)


def factory(u, t):
    p = basic(u, t)
    if np.any(press):
        p[..., 2] += (die_influence(u, t) @ press) * (1.0 - 0.51 * step(0.875, 0.999, t))
    return p


def hood(u, t):
    from hoodforming import height

    p = factory(u, t)
    height(p, t)
    return p


def jet():
    from scipy.optimize import root

    return root(lambda v: hood(*v)[:2] - [994.0, 279.32], [0.36, 0.777]).x


def audit():
    t = ls(17)
    q = stamp(0.67, t, True)
    print("Xc Xw Ys Zc Za Zb Zk ramp")
    print(np.column_stack(q).round(2))
    print("jets", jet(), hood(*jet()))
    t = ls(421)
    u = ls(176)
    p = hood(u[:, None], t)
    norms = unit(cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
    print("minimum vertical normal", norms[:, :, 2].min())
    print("sewn edges", norm(hood(u, 0) - lead(u)).max(), norm(hood(u, 1) - cowl(u)).max())


if __name__ == "__main__":
    audit()
