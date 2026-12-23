"""The ledge under each headlamp, laid out on the finished car.

One bumper face rises from the guard strip. A single crest is cut across it,
level under the turn signal, then stepping down to follow the round lens. An
even chamfer runs from the crest back to the lamp. Because the crest lies on
the face, the paint below it cannot buckle. Millimetres, after foreform.corr.
"""

from forge import *
from scipy.interpolate import make_smoothing_spline

BASE = 573.4
T0, T1 = 0.262, 0.617
JOIN = 708.0

# Foot of the face against the guard strip, read in five cameras. y, x.
FOOT = np.array(
    [
        [394.5, 107.0],
        [434.0, 116.4],
        [475.8, 126.8],
        [542.4, 144.7],
        [580.8, 156.8],
        [612.7, 167.4],
        [657.7, 184.2],
        [697.0, 201.8],
        [728.0, 217.6],
        [750.0, 229.8],
    ]
)
# Crest as seen from the front. Fraction along the shelf, y, z.
CREST = np.array(
    [
        [0.000, 402.2, 609.8],
        [0.189, 478.3, 610.0],
        [0.345, 541.5, 610.2],
        [0.436, 577.0, 610.3],
        [0.456, 584.6, 609.9],
        [0.475, 592.6, 606.2],
        [0.523, 612.6, 595.4],
        [0.560, 628.0, 589.6],
        [0.602, 645.2, 586.5],
        [0.662, 669.0, 586.3],
        [0.717, 691.0, 590.6],
        [0.782, 715.0, 600.6],
        [0.851, 739.0, 619.6],
        [0.932, 757.0, 644.0],
    ]
)
STEP = np.array(
    [
        [0.0, 394.5],
        [0.191, 474.0],
        [0.355, 541.0],
        [0.451, 580.0],
        [0.537, 612.0],
        [0.644, 655.0],
        [0.745, 694.0],
        [0.873, 742.0],
        [0.951, 772.0],
    ]
)


@lru_cache(maxsize=1)
def rails():
    from foreform import corr
    from sides import corner

    # Slope and curvature of the fender side where the two panels touch.
    from sides import side as skin

    zs = ls(80, 548.0, 698.0)
    step_ = 4.0
    p = [corr(skin(np.full(80, 269.0 + k * step_), zs)) for k in range(4)]
    x, y = np.stack([q[:, 0] for q in p]), np.stack([q[:, 1] for q in p])
    fits = np.array([np.polyfit(y[:, i] - y[0, i], x[:, i] - x[0, i], 2) for i in range(80)])
    order = np.argsort(p[0][:, 2])
    height = p[0][order, 2]
    rate = make_smoothing_spline(height, fits[order, 1].clip(0.6, 3.2), lam=2e3)
    bend = make_smoothing_spline(height, (2.0 * fits[order, 0]).clip(-0.02, 0.06), lam=2e4)
    foot = make_smoothing_spline(FOOT[:, 0], FOOT[:, 1], lam=60.0)
    z = ls(120, 540.0, 700.0)
    edge = corr(corner(z))
    o = np.argsort(edge[:, 2])
    side = CubicSpline(edge[o, 2], edge[o, :2])
    end = corr(corner(np.array([576.9, 679.2])))
    base = PchipInterpolator(np.r_[STEP[:, 0], 1.0], np.r_[STEP[:, 1], end[0, 1]])
    crest = PchipInterpolator(np.r_[CREST[:, 0], 1.0], np.vstack([CREST[:, 1:], end[1, 1:]]))
    return foot, side, base, crest, end, rate, bend


def face(y, z):
    """Bumper face under the lamp. Joins the fender side tangentially."""
    foot, side, *_, rate, bend = rails()
    xc, yc = split(side(z.clip(545.0, 698.0)))
    lean = 0.27 * (z - BASE)
    inner = foot(np.minimum(y, JOIN)) + lean
    slope = foot(JOIN, nu=1)
    span = np.maximum(yc - JOIN, 1.0)
    t = clip((y - JOIN) / span)
    a = foot(JOIN) + lean
    # Quintic from the flat of the face to the fender side. Position, slope and
    # curvature all match, so no line shows where the panels meet.
    h = z.clip(548.0, 698.0)
    d0, d1 = span * slope, span * rate(h)
    c1 = span * span * bend(h)
    rise = xc - a
    k3 = 10.0 * rise - 6.0 * d0 - 4.0 * d1 + 0.5 * c1
    k4 = -15.0 * rise + 8.0 * d0 + 7.0 * d1 - c1
    k5 = 6.0 * rise - 3.0 * d0 - 3.0 * d1 + 0.5 * c1
    outer = a + t * (d0 + t * t * (k3 + t * (k4 + t * k5)))
    return np.where(y < JOIN, inner, outer)


@lru_cache(maxsize=1)
def foot_curve():
    """Plan of the body at the top of the guard strip, around to its outer end."""
    from foreform import corr
    from sides import side

    y = ls(500, 396.0, float(rails()[1](BASE)[1]))
    a = xyz(face(y, np.full(500, BASE)), y, BASE)
    x = ls(120, 270.0, 352.0)
    b = corr(side(x, np.full(120, 570.0)))
    return np.vstack([a, b])


def seat(q):
    """Where the top of the strip lands on the body, for points on its edge."""
    c = foot_curve()
    front = np.interp(q[:, 1], [390.0, 660.0, 700.0], [399.0, 664.0, 700.0])
    p = np.stack([np.interp(front, c[:500, 1], c[:500, k]) for k in range(3)], 1)
    near = c[cKDTree(c[:, :2]).query(q[:, :2])[1]]
    # Square to the body around the corner, straight back along the face.
    p = mix(p, near, step(664.0, 742.0, q[:, 1]))
    s = arc(c) * norm(np.diff(c, axis=0)).sum()
    t = np.interp(p[:, 1], c[:, 1], s)
    p = np.stack([np.interp(t, s, k) for k in c.T], 1)
    p[:, 2] = BASE + 0.35 - 9.0 * smoother(250.0, 330.0, q[:, 0])
    return p


def undo(P):
    from foreform import corr

    q = P.copy()
    for _ in range(12):
        q += P - corr(q)
    return q


def hinge(a, s):
    return np.where(a > s, a, np.maximum(0.0, a + s) ** 2 / (4.0 * s))


def shelf(u, v):
    """Panel over the unit square. Past either end it continues in a straight
    line, so that normals taken by central differences are exact at the edge."""
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    p = _shelf(u.clip(0.0, 1.0), v)
    for end, past in [(0.0, u < 0.0), (1.0, u > 1.0)]:
        if np.any(past):
            w = v[past]
            p[past] = 2.0 * _shelf(np.full(w.shape, end), w) - _shelf(2.0 * end - u[past], w)
    return p


def _shelf(u, v):
    from foreform import corr
    from nose import bumper, B_WIDTH, FZ, lo
    from sides import corner

    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    shape = u.shape
    u, v = u.ravel(), v.ravel()
    _, _, base, crest, end, *_ = rails()

    def ruled(u):
        k = linear(404.0, B_WIDTH, 0.85 * u + 0.15 * u**4)
        a = corr(bumper(k, FZ))
        d = corr(lo(u))
        yb = base(u)
        zb = BASE + (end[0, 2] - BASE) * smoother(0.93, 1.0, u)
        b = xyz(face(yb, zb), yb, zb)
        yc, zc = split(crest(u))
        c = xyz(face(yc, zc), yc, zc)
        v0, v1, v2 = (b - a) / T0, (c - b) / (T1 - T0), (d - c) / (1.0 - T1)
        p = a + v0 * col(v) + (v1 - v0) * col(hinge(v - T0, 0.022))
        return p + (v2 - v1) * col(hinge(v - T1, 0.019))

    p = ruled(u)
    s = clip((v - T1) / (1.0 - T1))
    p -= Z * col(0.9 * sin(s * pi) * step(0.89, 0.731, u))
    # The outboard end is the shared edge with the fender side.
    last = u > 0.9
    if last.any():
        q = ruled(np.ones_like(u))
        z = np.interp(q[:, 2], *_edge())
        p += col(smoother(0.9, 1.0, u)) * (corr(corner(z)) - q)
    return undo(p).reshape(*shape, 3)


@lru_cache(maxsize=1)
def _edge():
    from foreform import corr
    from sides import corner

    z = ls(400, 540.0, 700.0)
    q = corr(corner(z))[:, 2]
    o = np.argsort(q)
    return q[o], z[o]
