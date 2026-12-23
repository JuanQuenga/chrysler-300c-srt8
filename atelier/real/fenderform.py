"""Front fender built from plain surfaces that meet along two body lines.

The lower line is the shoulder on the doors. It runs forward behind the wheel
flare, comes out ahead of the arch and turns down into the bumper corner. The
upper line starts at the mirror, follows the hood gap over the arch and turns
down just behind the headlamp.

    plane   the body side, door to bumper corner, below the lower line
    face    the panel between the two lines
    strip   a narrow continuation of the hood, inboard of the upper line
    flare   a convex band around the wheel opening

The strip and face share a tight radius. The face meets the plane in a convex
fillet. The flare meets both in a concave one, which leaves the wedge-shaped
facet ahead of the wheel.
All coordinates are millimetres on the finished car, after foreform.corr.
"""

from forge import *
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import LinearNDInterpolator, RectBivariateSpline, make_smoothing_spline

FILE = A / "fender-form.npz"
# The side blends into the earlier skin ahead of the door. The upper panels run on
# to the foot of the windshield pillar.
REAR = (1452.0, 1322.0)
PILLAR = (1612.0, 1490.0)
LAND = 32.0
HEM = 262.0

# Door shoulder carried forward. Traced ahead of the wheel in views 17, 74, 98,
# 131 and 132. Station, height.
LINE = np.array(
    [
        [1612, 870.2],
        [1520, 865.8],
        [1452, 862.4],
        [1250, 851.0],
        [1000, 836.8],
        [785, 821.5],
        [640, 806.5],
        [530, 791.0],
        [440, 764.0],
        [380, 736.0],
        [338, 702.0],
        [310, 662.0],
        [292, 624.0],
        [278, 586.0],
    ],
    float,
)
# Upper line. Triangulated from views 74, 98, 131 and 132 between stations 310 and
# 430, where it lies 54 to 72 mm outboard of the hood gap and 13 to 18 mm below.
# Behind that it keeps to the hood plane, at the offset seen in 98, 131 and 132.
RIDGE = np.array(
    [
        [1612, 823.0, 975.9],
        [1560, 818.6, 977.3],
        [1520, 817.6, 976.8],
        [1452, 817.0, 973.4],
        [1200, 811.7, 953.4],
        [900, 800.9, 925.6],
        [700, 793.5, 901.5],
        [560, 786.6, 877.9],
        [505, 784.3, 867.2],
        [465, 783.6, 858.6],
        [431, 784.6, 850.0],
        [404, 787.4, 841.6],
        [379, 790.0, 832.0],
        [356, 791.6, 821.6],
        [336, 792.6, 809.0],
        [319, 793.4, 793.0],
        [308, 794.2, 774.0],
        [303, 795.2, 752.0],
        [300.5, 796.2, 724.0],
        [296, 796.0, 694.0],
        [288, 795.0, 660.0],
        [281, 793.8, 628.0],
        [274, 792.4, 596.0],
    ],
    float,
)
# Plan of the body side at a height of 600. The slope is steep at the bumper
# corner, nearly constant through the facet, then flattens into the doors.
PLAN = np.array(
    [
        [255, 783.9],
        [269, 790.4],
        [285, 797.9],
        [300, 803.5],
        [320, 810.8],
        [340, 817.6],
        [360, 824.1],
        [380, 830.4],
        [400, 836.4],
        [430, 844.8],
        [460, 852.2],
        [500, 860.4],
        [550, 868.6],
        [650, 880.6],
        [800, 893.0],
        [1000, 903.8],
        [1200, 910.8],
        [1400, 914.7],
        [1470, 916.2],
        [1540, 918.4],
        [1620, 920.5],
    ],
    float,
)
SECTION = np.array(
    [
        #  z    corner  door
        [180, -55.5, -67.0],
        [200, -47.0, -58.5],
        [240, -33.0, -43.5],
        [280, -21.0, -31.2],
        [320, -11.0, -22.6],
        [360, -3.4, -16.4],
        [400, 1.2, -11.6],
        [440, 3.4, -7.4],
        [480, 4.4, -4.1],
        [520, 3.6, -1.9],
        [560, 3.2, -0.6],
        [600, 0.0, 0.0],
        [640, -1.2, 0.4],
        [680, -2.2, 0.5],
        [720, -3.6, -0.3],
        [760, -6.2, -2.4],
        [800, -10.2, -5.8],
        [840, -15.4, -10.8],
        [880, -22.6, -17.0],
        [940, -31.6, -28.0],
    ],
    float,
)
# Along the wheel opening: t, distance of the valley from the lip, fillet size,
# first and last slope of the band relative to its mean fall.
BAND = np.array(
    [
        [0.00, 98, 8, 0.72, 1.20],
        [0.10, 98, 8, 0.72, 1.20],
        [0.16, 101, 8, 0.72, 1.20],
        [0.22, 105, 8, 0.70, 1.22],
        [0.28, 109, 8, 0.66, 1.27],
        [0.34, 114, 10, 0.58, 1.40],
        [0.40, 118, 16, 0.50, 1.60],
        [0.46, 119, 21, 0.46, 1.70],
        [0.52, 119, 21, 0.46, 1.68],
        [0.58, 119, 16, 0.52, 1.52],
        [0.64, 116, 11, 0.62, 1.35],
        [0.70, 110, 9, 0.70, 1.22],
        [0.78, 100, 9, 0.75, 1.15],
        [0.88, 90, 9, 0.80, 1.10],
        [1.00, 88, 9, 0.80, 1.10],
    ],
    float,
)
# Outward normals of the hood skin 10 to 30 mm inboard of the shut line.
HOOD = np.array(
    [
        [274, -0.70, 0.330, 0.640],
        [289, -0.670, 0.293, 0.674],
        [304, -0.575, 0.231, 0.782],
        [332, -0.469, 0.160, 0.870],
        [367, -0.363, 0.130, 0.923],
        [451, -0.225, 0.118, 0.968],
        [560, -0.179, 0.123, 0.976],
        [683, -0.149, 0.134, 0.980],
        [841, -0.117, 0.148, 0.981],
        [949, -0.105, 0.150, 0.982],
        [1125, -0.085, 0.130, 0.988],
        [1452, -0.080, 0.112, 0.990],
        [1612, -0.050, 0.200, 0.980],
    ],
    float,
)


def pchip(P, k=1):
    return PchipInterpolator(P[:, 0], P[:, k:] if k else P[:, 1])


def fillet(a, b, k):
    """Smooth minimum with compact support, second-order continuous."""
    h = np.maximum(k - abs(a - b), 0.0) / k
    return np.minimum(a, b) - k * h**3 / 6.0


def plane(x, z):
    x, z = np.broadcast_arrays(x, z)
    f, r = split(_section(z))
    # Above the guard strip the corner keeps turning a little past the edge.
    turn = 2.2 * (np.maximum(300.0 - x, 0.0) / 31.0) ** 2.2 * step(492.0, 556.0, z)
    return _plan(x) - turn + linear(f, r, step(300.0, 1050.0, x))


_plan = CubicSpline(PLAN[:, 0], PLAN[:, 1])
_section = CubicSpline(SECTION[:, 0], SECTION[:, 1:])
_band = pchip(BAND)
_hood = pchip(HOOD)
_line = CubicSpline(arc(LINE), LINE)


def raw(x, z):
    """The earlier skin, finished position."""
    from foreform import corr
    from sides import side

    return corr(side(np.asarray(x, float), np.asarray(z, float), form=False))


def border():
    """Existing seam against the hood and lamp, rear to front."""
    from sides import top

    x = np.r_[ls(170, 1612.0, 340.0), ls(40, 338.0, 269.0)]
    hood = raw(x, top(x)[:, 2])
    z = ls(60, 776.0, 584.0)
    lamp = raw(np.full(len(z), 269.0), z)
    return hood, lamp


def ribs(n=440):
    """Sections from the hood gap or lamp cut, over the upper line to the lower."""
    hood, lamp = border()
    q = np.vstack([hood, lamp])
    kind = np.r_[np.zeros(len(hood)), np.ones(len(lamp))]
    s = arc(q) * norm(np.diff(q, axis=0)).sum()
    corner = s[len(hood) - 1]
    # Seam station (x on the hood, z on the lamp), ridge and lower line fractions.
    ridge, line = arc(RIDGE), arc(LINE)
    mark = lambda table, t, k, v: np.interp(v, *_ordered(table[:, k], t))
    pairs = [
        # seam, kind, ridge x or z, lower-line x
        (1611, 0, 1611, 1611),
        (1520, 0, 1520, 1520),
        (1452, 0, 1452, 1452),
        (1200, 0, 1200, 1200),
        (900, 0, 900, 903),
        (700, 0, 701, 712),
        (560, 0, 564, 588),
        (451, 0, 460, 500),
        (380, 0, 396, 446),
        (330, 0, 354, 408),
        (300, 0, 331, 386),
        (278, 0, 316, 368),
        (752, 1, -757, 346),
        (715, 1, -719, 326),
        (670, 1, -675, 309),
        (630, 1, -634, 294),
        (590, 1, -600, 279.5),
    ]
    sq, sr, sl = [], [], []
    for v, k, r, l in pairs:
        sel = kind == k
        c = q[sel, 0] if k == 0 else q[sel, 2]
        o = np.argsort(c)
        sq.append(np.interp(v, c[o], s[sel][o]))
        sr.append(mark(RIDGE, ridge, 0, r) if r > 0 else mark(RIDGE, ridge, 2, -r))
        sl.append(mark(LINE, line, 0, l))
    u = ls(760, sq[0], sq[-1])
    Q = np.stack([np.interp(u, s, c) for c in q.T], 1)
    R = CubicSpline(ridge, RIDGE)(PchipInterpolator(sq, sr)(u))
    xl, zl = split(_line(PchipInterpolator(sq, sl)(u)))
    L = xyz(xl, plane(xl, zl), zl)
    # The strip leaves the hood in the hood's own tangent plane.
    D = R - Q
    size = norm(D)
    nh = unit(_hood(Q[:, 0].clip(274, 1612)))
    th = unit(D - col(dot(D, nh)) * nh)
    w = smoother(corner - 70.0, corner - 6.0, u)
    start = unit(mix(th, unit(D), w * 0.85))
    F = L - R
    reach = norm(F)
    # Slight crown on the face, square to it and pointing out.
    out = unit(cross(F, np.gradient(R, axis=0)))
    out *= col(np.sign(out[:, 1]))
    crown = 0.030 * reach * step(560.0, 640.0, zl)
    radius = np.interp(R[:, 0], [280, 300, 330, 700, 1612], [6.0, 3.4, 2.6, 2.8, 3.4])
    radius = np.maximum(radius, np.interp(R[:, 2], [620, 700, 765], [15.0, 9.0, 2.6]))
    lead, run = 34.0, 52.0
    cloud = np.empty((len(u), n, 3))
    for i in range(len(u)):
        total = lead + size[i] + reach[i] + run
        d = ls(n, -lead, size[i] + reach[i] + run)
        a = (d / size[i])[:, None]
        k = a.clip(0.0, 1.0)
        end = 2.0 * D[i] - start[i] * size[i]
        strip = Q[i] + start[i] * size[i] * (k - 0.5 * k * k) + end * 0.5 * k * k
        strip += np.minimum(a, 0.0) * start[i] * size[i]
        a = ((d - size[i]) / reach[i])[:, None]
        k = a.clip(0.0, 1.0)
        side = R[i] + F[i] * k + out[i] * crown[i] * 4.0 * k * (1.0 - k)
        past = np.maximum(a - 1.0, 0.0)
        side += past * (F[i] - 4.0 * crown[i] * out[i])
        # Lift the run-out clear of the plane so the fillet alone decides the join.
        side += Y * 0.011 * (past * reach[i]) ** 2
        p = np.where(d[:, None] < size[i], strip, side)
        cloud[i] = gaussian_filter1d(p, radius[i] * n / total, axis=0, mode="nearest")
        # Keep the seam itself exact.
        hold = (np.exp(-np.maximum(d, 0.0) / 9.0) * (d < size[i]))[:, None]
        cloud[i] += hold * (Q[i] - [np.interp(0.0, d, c) for c in cloud[i].T])
    return cloud, L, size, lead / 1.0, (lead + size + reach + run)


def _ordered(v, t):
    o = np.argsort(v)
    return v[o], t[o]


def depth(h):
    """The skin is almost level at the hood seam, so sample by root depth."""
    return np.sqrt(np.maximum(h, 0.0) + 0.6)


class Form:
    def __init__(self, data):
        self.body = RectBivariateSpline(data["x"], data["w"], data["y"], s=0)
        self.seam = CubicSpline(data["sx"], data["sz"])
        self.t = data["t"]
        self.edge = CubicSpline(self.t, data["edge"], bc_type="natural")
        self.top = PchipInterpolator(data["tx"], data["ty"])
        self.front = PchipInterpolator(data["fz"], data["fy"])

    def __call__(self, x, z, t, d):
        base = self.body.ev(x, depth(self.seam(x) - z))
        y0, slope, foot = split(self.edge(t))
        reach, size, m0, m1 = split(_band(t))
        span = reach - LAND
        u = (d - LAND) / span
        fall = y0 - foot
        a, b = m0 * fall, m1 * fall
        k = u.clip(0.0, 1.0)
        # Cubic from the narrow land to the valley, straight on beyond it.
        drop = k * a + k * k * (3 * fall - 2 * a - b) + k**3 * (a + b - 2 * fall)
        drop += np.minimum(u, 0.0) * a + np.maximum(u - 1.0, 0.0) * b
        # Past the valley it only has to stay clear below the upper panel.
        drop += 0.0012 * np.maximum(d - reach, 0.0) ** 3
        flare = y0 - drop
        flare = fillet(flare, y0 + slope * (d - LAND), 1.3)
        return -fillet(-base, -flare, size)


def build():
    from sides import arches

    cloud, L, strip, lead, total = ribs()
    hood, lamp = border()
    x = np.r_[np.arange(259.0, 420.0, 1.5), np.arange(420.0, 1615.0, 3.0)]
    sx, i = np.unique(hood[::-1, 0], return_index=True)
    sz = hood[::-1, 2][i]
    keep = np.r_[True, np.diff(sx) > 0.5]
    sx, sz = sx[keep], sz[keep]
    # Carry the seam a little ahead of the lamp's upper corner.
    sx = np.r_[sx[0] - 14.0, sx]
    sz = np.r_[sz[0] - 14.0 * (sz[3] - sz[0]) / (sx[4] - sx[1]), sz]
    seam = CubicSpline(sx, sz)
    w = np.r_[ls(90, sqrt(0.6), 7.0)[:-1], ls(150, 7.0, 27.6)]
    gx, gw = np.meshgrid(x, w, indexing="ij")
    gz = seam(gx) - gw**2 + 0.6
    # Invert the loft for its lateral position at each (x, z).
    iu, iv = (np.arange(k, dtype=float) for k in cloud.shape[:2])
    skin = [RectBivariateSpline(iu, iv, cloud[..., k]) for k in range(3)]
    P = cloud.reshape(-1, 3)
    pu, pv = np.meshgrid(iu, iv, indexing="ij")
    guess = LinearNDInterpolator(P[:, [0, 2]], uv(pu.ravel(), pv.ravel()))(uv(gx, gz))
    ok = np.isfinite(guess[..., 0])
    p = guess[ok]
    goal = uv(gx[ok], gz[ok])
    for _ in range(12):
        r = uv(skin[0].ev(*p.T), skin[2].ev(*p.T)) - goal
        a, b = skin[0].ev(*p.T, dx=1), skin[0].ev(*p.T, dy=1)
        c, d = skin[2].ev(*p.T, dx=1), skin[2].ev(*p.T, dy=1)
        det = a * d - b * c
        det = np.where(abs(det) < 1e-9, 1e-9, det)
        p[:, 0] -= ((d * r[:, 0] - b * r[:, 1]) / det).clip(-3, 3)
        p[:, 1] -= ((a * r[:, 1] - c * r[:, 0]) / det).clip(-3, 3)
        p = p.clip(0, [iu[-1], iv[-1]])
    r = norm(uv(skin[0].ev(*p.T), skin[2].ev(*p.T)) - goal)
    good = r < 0.01
    loft = np.full(gx.shape, np.nan)
    loft[ok] = np.where(good, skin[1].ev(*p.T), np.nan)
    low = plane(gx, gz)
    size = np.interp(gx, [270, 300, 340, 400, 530, 800, 1300], [8, 14, 15, 13, 9, 8, 6])
    # Inside the turn of the line the ribs cross. Only the plane exists there.
    from matplotlib.path import Path as Outline

    outline = Outline(np.vstack([cloud[:, 0][:, [0, 2]], cloud[::-1, -1][:, [0, 2]]]))
    inside = outline.contains_points(uv(gx, gz).reshape(-1, 2)).reshape(low.shape)
    above = gz > np.interp(gx, L[::-1, 0], L[::-1, 2])
    valid = inside & np.isfinite(loft)
    y = np.where(valid, fillet(np.nan_to_num(loft, nan=1e4), low, size), low)
    # Ahead of the lamp cut the value only has to stay smooth.
    from scipy.ndimage import distance_transform_edt

    void = above & ~valid
    print("panel cells without a section", int((void & (gx > 283.0)).sum()))
    near = distance_transform_edt(void, return_distances=False, return_indices=True)
    y = y[tuple(near)]
    # Under the lamp both lines have run out and the plane carries on alone.
    y = linear(low, y, 1.0 - smoother(652.0, 604.0, gz) * step(380.0, 330.0, gx))
    a = arches[0]
    t = ls(161)
    lip = a.at(t, 27.0)
    deep = a.at(t, 20.0)
    near, far = raw(lip[:, 0].clip(269.0), lip[:, 1]), raw(deep[:, 0].clip(269.0), deep[:, 1])
    slope = (near[:, 1] - far[:, 1]) / 7.0
    y0 = near[:, 1] + slope * (LAND - 27.0)
    foot = a.at(t, _band(t)[:, 0])
    surface = RectBivariateSpline(x, w, y)
    f = surface.ev(foot[:, 0], depth(seam(foot[:, 0]) - foot[:, 1]))
    # Fair along the arch. The lip already varies slowly.
    fair = [make_smoothing_spline(t, q, lam=3e-7)(t) for q in (y0, slope, f)]
    data = dict(x=x, w=w, y=y, sx=sx, sz=sz, t=t, edge=np.stack(fair, 1))
    data.update(tx=np.r_[269.0, 1612.0], ty=np.zeros(2), fz=np.r_[180.0, 790.0], fy=np.zeros(2))
    form = Form(data)
    front = raw(np.full(80, 269.0), ls(80, 184.0, 777.0))
    for key, pts, axis in [("t", hood[::-1], 0), ("f", front, 2)]:
        _, tt, _, d = a.nearest(pts[:, [0, 2]])
        err = pts[:, 1] - form(pts[:, 0], pts[:, 2], tt, d)
        o = np.argsort(pts[:, axis], kind="stable")
        k, i = np.unique(np.round(pts[o, axis], 3), return_index=True)
        data[key + ("x" if axis == 0 else "z")] = k
        data[key + "y"] = err[o][i]
        print("seam error", key, np.round([err.min(), np.median(err), err.max()], 2))
    data["rows"] = rows(cloud, strip, lead, total)
    np.savez(FILE, **data)
    load.cache_clear()


@lru_cache(maxsize=1)
def load():
    with np.load(FILE) as data:
        return Form(dict(data))


def rows(cloud, strip, lead, total):
    """Mesh rows that follow the upper line, in the coordinates of sides.side."""
    from lampshelf import undo

    n = cloud.shape[1]
    out = []
    for i in range(0, len(cloud), 3):
        near = np.array([-9.0, -6.5, -4.6, -3.2, -2.0, -1.0, 0.0, 1.0, 2.0, 3.2, 4.6, 6.5, 9.0])
        near = near[near > -0.45 * strip[i]]
        d = np.r_[
            strip[i] * np.array([0.03, 0.08, 0.15, 0.24, 0.33, 0.42, 0.5]),
            strip[i] + near,
            strip[i] + np.array([12.5, 17.0, 23.0, 31.0]),
        ]
        j = (d + lead) / total[i] * (n - 1)
        out.append(np.stack([np.interp(j, np.arange(n), c) for c in cloud[i].T], 1))
    p = undo(np.concatenate(out))
    return p[(p[:, 0] > 270.5) & (p[:, 0] < 1600.0) & (p[:, 2] > 600.0)][:, [0, 2]]


def guides():
    with np.load(FILE) as data:
        return data["rows"]


def target(q, h):
    """Finished lateral position at finished (x, z). h is the depth below the hood seam."""
    from sides import arches

    x, _, z = split(q)
    f = load()
    _, t, _, d = arches[0].nearest(uv(x, z))
    y = f(x, z, t, d)
    y += f.top(x.clip(*f.top.x[[0, -1]])) * smoother(26.0, 0.0, h)
    return y, d


def apply(x, z, y, station):
    from sides import arches, side

    d = arches[0].nearest(uv(x, z))[-1]
    pick = (x >= 269.0) & (d > 24.0)
    pick &= x < np.where(z > 846.0, PILLAR[0], REAR[0])
    # The lower lip carries whatever offset the flare has at its shut line.
    lip = pick & (z < HEM) & (x < 700.0)
    if lip.any():
        u = x[lip]
        v = np.full(len(u), HEM)
        at, old, _ = split(side(u, v, form=False))
        dist = arches[0].nearest(uv(u, v))[-1]
        y[lip] += solve(u, v, old, dist, at) - old
    pick &= z >= HEM
    if pick.any():
        y[pick] = solve(x[pick], z[pick], y[pick], d[pick], station[pick])


def solve(u, v, old, d, at):
    """Undo foreform.corr so that the finished skin lands on the target.

    The base skin bends its stations slightly beside the lamp, so the lateral
    position is solved at the actual station and not at the nominal one."""
    from foreform import corr
    from sides import top

    f = load()
    h = top(u)[:, 2] - v
    base = corr(xyz(at, old, v))[:, 1]
    weight = linear(smoother(*REAR, u), smoother(*PILLAR, u), step(846.0, 884.0, v))
    weight *= smoother(24.0, 29.0, d)
    weight *= linear(1.0, smoother(268.0, 345.0, v), step(700.0, 1000.0, u))

    def goal(q):
        full, _ = target(q, h)
        full += f.front(q[:, 2].clip(*f.front.x[[0, -1]])) * smoother(26.0, 0.0, u - 269.0)
        return linear(base, full, weight)

    s = old.copy()
    for _ in range(40):
        q = corr(xyz(at, s, v))
        r = q[:, 1] - goal(q)
        if abs(r).max() < 1e-7:
            break
        q1 = corr(xyz(at, s + 0.01, v))
        slope = (q1[:, 1] - goal(q1) - r) * 100.0
        s -= (r / slope.clip(0.35, 9.0)).clip(-25.0, 25.0)
    if abs(r).max() > 1e-3:
        i = abs(r).argmax()
        print("fender form left", abs(r[i]), "mm at", u[i], v[i])
    return s


if __name__ == "__main__":
    build()
