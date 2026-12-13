"""Glass, perimeter frit, painted roof rails and side daylight opening."""

from forge import *
from sheet import sheet, splitline, tri, polyline, surface_normal, grooved, Crease
from sides import WG, BG, top, side
from windscreens import glass
from strakes import upper, lower, aperture
from scipy.ndimage import gaussian_filter1d


def wind(u, t):
    return glass(WG, u, t)


def back(u, t):
    return glass(BG, u, t)


def sill(x):
    return side(x, top(x)[..., 2])


def outer(x):
    return aperture(x, upper(x))


def base(x):
    return aperture(x, lower(x))


def weatherstrip(m, mat, path, r=1.75, k=8, closed=False):
    m.tube(mat, path, r, k, closed)


def screen(m, Q, rear=False, details=1):
    field = back if rear else wind
    w, h = (1300, 600) if rear else (1420, 707)
    stereo = Z + (0.5 if rear else -0.5) * X
    mat = "rglass" if rear else "glass"

    def glass_at(p):
        return field(p[:, 0] / (0.5 * w), p[:, 1] / h)

    def support(p):
        u, v = split(p)
        return glass_at(p) - 1.25 * unit(stereo)

    m.panel(mat, field, ls(113, -1, 1), 43, stereo, True)
    # Inboard ceramic mask follows the windshield, leaving a physically open viewing area.
    outside = splitline(
        np.array([[-w * 0.5, 0], [w * 0.5, 0], [w * 0.5, h], [-w * 0.5, h]], float), 13, True
    )
    lower, upper = (34, 47) if rear else (43, 49)
    ww = w - (120 if rear else 71)
    inside = splitline(rounds(ww, h - lower - upper, 36 if rear else 41, 12), 10, True) + [
        0,
        (h + lower - upper) / 2,
    ]
    q = inside[:, 0] / (w * 0.5)
    if not rear:
        inside[:, 1] += 9 * q**2 * step(h - 100, h - 50, inside[:, 1])
        inside[:, 1] -= 50 * step(0.126, 0.034, abs(q)) * step(h - 184, h - 65, inside[:, 1])
    else:
        inside[:, 1] -= 35 * step(0.20, 0.123, abs(q)) * step(h - 160, h - 61, inside[:, 1])
        inside[:, 0] *= 1.0 - 0.029 * step(216, 0, inside[:, 1])
    sheet(m, "frit", support, outside, [inside], density=16, hint=stereo)
    border = glass_at(outside)
    weatherstrip(m, "seal", border, 3.8 if not rear else 3.2, k=9, closed=True)
    m.band("black", border, -16 * unit(stereo), closed=True)
    if details and rear:
        # Heated backlight traces
        for k in ls(15, 0.132, 0.828):
            u = ls(44, -0.88, 0.88)
            m.tube("darksteel", field(u, k) - unit(stereo) * 0.93, 0.32, 4)


# longitudinal center and outer roof sections
centerZ = fn(
    [
        [WG[5], WG[6]],
        [1973, 1403.85],
        [2092, 1436.20],
        [2280, 1455.95],
        [2520, 1471.0],
        [2725, 1480.36],
        [2880, 1483.25],
        [3040, 1481.70],
        [3260, 1470.00],
        [3435, 1454.85],
        [3590, 1435.1],
        [3707, 1411.05],
        [BG[5], BG[6]],
    ]
)
edgeRoof = CubicSpline(
    [2088, 2130, 2210, 2330, 2530, 2800, 3030, 3240, 3410, 3520, 3617, 3685],
    [
        [WG[8], WG[9]],
        [625.38, 1371.12],
        [625.09, 1391.54],
        [625, 1405.0],
        [625.9, 1412.0],
        [626.3, 1415.37],
        [625.0, 1415.90],
        [621.0, 1413.73],
        [615.81, 1406.84],
        [610.47, 1391.11],
        [603.27, 1366.64],
        [BG[8], BG[9]],
    ],
    bc_type="natural",
)


def roof(u, t):
    u, t = np.broadcast_arrays(u, t)
    w = u * u
    q = 0.8 * w + 0.2 * w * w
    xc = linear(WG[5], BG[5], t)
    xe = linear(WG[7], BG[7], t)
    y, z = split(edgeRoof(xe))
    p = linear(xc, xe, q)
    r = centerZ(xc)
    frac = linear(w, 0.68 * w + 0.138 * w**2 + 0.182 * w**5, step(0, 0.15, t) * step(1.0, 0.80, t))
    return xyz(p, u * y, linear(r, z, frac))


def roofX(x, y):
    t = (x - WG[5]) / (BG[5] - WG[5])
    for _ in range(5):
        u = y / edgeRoof(linear(WG[7], BG[7], t))[..., 0]
        w = u * u
        v = 0.8 * w + 0.2 * w * w
        l = linear(WG[5], WG[7], v)
        r = linear(BG[5], BG[7], v)
        t = (x - l) / (r - l)
    return roof(u, t)


def build_roof(m, details=1):
    f = lambda p: roofX(*split(p))
    u = ls(111, -1, 1)
    t = ls(125)
    v = polyline(
        roof(u, 0)[:, :2], roof(1, t)[:, :2], roof(u[::-1], 1)[:, :2], roof(-1, t[::-1])[:, :2]
    )
    # inset smoked glass, rubber lip and stamped drainage trough
    panel = rounds(740, 960, 63, 17) + [2554, 0]
    panel = splitline(panel, 11, True)
    ring = rounds(724, 944, 56, 17) + [2554, 0]
    ring = splitline(ring, 11, True)
    sheet(m, "red", f, v, [panel], density=16, hint=Z)
    m.band("return", f(panel), -12 * Z, closed=True)
    sheet(m, "seal", lambda p: f(p) - 3.25 * Z, panel, [ring], density=9, hint=Z)
    sheet(m, "sun", lambda p: f(p) - 3.7 * Z, ring, density=17, hint=Z)
    m.tube("seal", f(ring) - 2.7 * Z, 1.95, 7, True)
    for a in (-1, 1):
        q = roof(a, t)
        m.tube("seal", q, 3.15, 8)
        m.tube("trim", q - 8 * a * Y + 1.1 * Z, 3.1, 8)
    # Satellite antenna with a tapered overmould
    s = ls(51, 0, pi * 2, True)
    loops = []
    for z, w, h, k in [
        (0, 45, 33, 0),
        (1.2, 45.5, 33.4, 0),
        (3.5, 45.5, 33, 0),
        (5, 44.8, 32.6, 0),
        (7.0, 44.5, 32, 0),
        (11.0, 43.5, 31, 0),
        (15.0, 42, 30, 1),
        (18.3, 39.0, 28.6, 2),
        (20.5, 35.9, 25.6, 2),
        (22.0, 31.5, 20.4, 2),
        (23.5, 22, 13, 2),
        (24.0, 1.5, 1, 3),
    ]:
        x = 3624 + k + w * power(cos(s), 0.59)
        y = h * power(sin(s), 0.59) * (1.0 + 0.028 * cos(s))
        p = roofX(x, y) + Z * (z - 0.7)
        loops.append(p)
    m.grid("seal", np.stack(loops[:4], 1), loop=(True, False))
    m.grid("trim", np.stack(loops[3:], 1), loop=(True, False))
    m.disk("trim", loops[-1], Z)


def rail_data():
    # The continuous arch wraps from the base of the windscreen through the roof to the base of the backlight.
    a = ls(52)
    b = ls(118)
    c = ls(53)
    xf = linear(1680.0, 2180.0, a) - 12 * sin(a * pi)
    rmap = fn(
        [
            [0, 2180],
            [0.07, 2255],
            [0.19, 2454],
            [0.38, 2735],
            [0.58, 3005],
            [0.79, 3260],
            [0.9, 3365],
            [1, 3431],
        ]
    )
    xm = rmap(b)
    xr = linear(3431.0, 3675.0, c) + 12 * sin(pi * c)
    x = np.r_[xf[:-1], xm[:-1], xr]
    p0 = np.vstack([wind(1, a[:-1]), roof(1, b[:-1]), back(1, 1 - c)])
    p1 = outer(x)
    return x, p0, p1


def archway():
    """Take the span across the pillar in the plane normal to the window rim.
    This keeps the upper door cut parallel through the corners."""
    x, h, g = rail_data()
    v = ls(93)
    t = v[None, :, None]
    cent = step(1860.0, 2225.0, x) * step(3620.0, 3240.0, x)
    last = step(3250.0, 3600.0, x)
    bulge = xyz(1.5 * cent, 6.0 + 4.0 * cent + 17 * last, 2.0 + 5.0 * cent + 5 * last)
    fore = xyz(0.0, 32.0, 30.0)
    aft = xyz(0.0, 9.0, 11.0)
    a = mix(4 * bulge, fore, cent)
    b = mix(4 * bulge, aft, cent)
    p = mixgrid(h, g, v) + t * (1.0 - t) * (a[:, None, :] * (1.0 - t) + b[:, None, :] * t)
    # Smoothly tuck the extremities into the belt. The corners are tied to the
    # surveyed ends of the pillar seals and the three side panel profiles.
    q = sill(linear(1566.0, 1680.0, v))
    e = sill(linear(4205.0, 3675.0, v))
    q += col(v**2) * (g[0] - sill(1680.0))
    e += col(v**2) * (g[-1] - sill(3675.0))
    p += step(1990.0, 1680.0, x)[:, None, None] * (q - p[0])[None]
    p += step(3420.0, 3675.0, x)[:, None, None] * (e - p[-1])[None]
    # Blend variable spacing before measuring the reveal
    for j in (51, 168):
        weight = (
            gauss((np.arange(len(x)) - j) / 7.5)[:, None, None] * (4 * v * (1.0 - v))[None, :, None]
        )
        p += weight * (gaussian_filter1d(p, 2.2, axis=0) - p)
    # Solve for an offset curve, correcting for skew in the frame sections
    a = unit(np.gradient(g, axis=0))
    length = norm(cross(np.diff(p, axis=1), a[:, None, :]))
    span = np.c_[np.cumsum(length[:, ::-1], axis=1)[:, ::-1], np.zeros(len(x))]
    width = 32.0 + 2.9 * step(2160.0, 1840.0, x) + 1.9 * step(3220.0, 3580.0, x)
    width = linear(width, np.interp((1618.0 - 1566.0) / 114.0, v, span[0]), step(1900.0, 1680.0, x))
    width = linear(
        width, np.interp((4205.0 - 3726.0) / 530.0, v, span[-1]), step(3550.0, 3675.0, x)
    )
    gap = span - width[:, None]
    return x, p, gap


def rail_cuts():
    x, p, gap = archway()
    # Reparameterise along each strip, rolling each outer skin into the reveal.
    vals = np.array(
        [4.9, 3.6, 2.8, 2.4, 2.23, 2.1, 1.9, 1.5, -1.5, -1.9, -2.1, -2.23, -2.4, -2.8, -3.6, -4.9]
    )
    inner = linear(gap[:, 0:1], 5.0, ls(38))[:, :-1]
    outer = linear(-5.0, gap[:, -1:], ls(14))[:, 1:]
    s = np.column_stack((inner, np.tile(vals, (len(x), 1)), outer))
    points = np.stack([CubicSpline(q[::-1], u[::-1], axis=0)(t) for q, u, t in zip(gap, p, s)])
    k0 = inner.shape[1]
    k1 = k0 + len(vals)
    roll = np.array([0.0, 0.085, 0.26, 0.61, 1.12, 1.61, 2.84, 5.3])
    normal = unit(np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1)))
    edge = points[:, k0:k1].copy()
    points[:, k0:k1] -= col(np.r_[roll, roll[::-1]]) * normal[:, k0:k1]
    m = k0 + 8
    # A separate short gap links the two upper door frames at the B pillar.
    cut = []
    for band in points[:, m:].transpose(1, 0, 2):
        d = band[:, 0] - 2797.4 - 0.204 * (band[:, 2] - 1354.0)
        j = np.searchsorted(d, 0.0)
        cut.append(mix(band[j - 1], band[j], d[j - 1] / (d[j - 1] - d[j])))
    return points, m, np.array(cut)


def divided(m, p, hint):
    # Form both door edges under the rolled header. The panel joint runs
    # diagonally down the B pillar and narrows as the panels turn inward.
    d = p[..., 0] - 2797.4 - 0.204 * (p[..., 2] - 1354.0)
    u = (d[:, 0] < -7.75) & (np.max(d, 1) < -7.75)
    v = (d[:, 0] > 7.75) & (np.min(d, 1) > 7.75)
    side = np.array([6.65, 4.55, 3.58, 2.95, 2.49, 2.21, 2.04, 1.89, 1.81])
    t = np.r_[-side, side[::-1]]
    radius = np.array([0.0, 0.027, 0.113, 0.267, 0.518, 0.976, 1.701, 2.74, 4.33])
    depth = np.r_[radius, radius[::-1]]
    mid = np.stack(
        [CubicSpline(k, q, axis=0)(t) for k, q in zip(d.T, p.transpose(1, 0, 2))], axis=1
    )
    mid -= depth[:, None, None] * unit(np.array([0.0, 1.0, 0.318]))
    j = len(side)
    m.grid("red", np.vstack([p[u], mid[:j]]), hint)
    m.grid("gap", mid[j - 1 : j + 1], hint)
    m.grid("red", np.vstack([mid[j:], p[v]]), hint)


def rails(m):
    p, j, bpost = rail_cuts()
    hint = Y + 0.5 * Z
    m.grid("red", p[:, :j], hint)
    m.grid("gap", p[:, j - 1 : j + 1], hint)
    with m.group("Upper door frames"):
        divided(m, p[:, j:], hint)
    for x0, x1 in [(1680.0, 1566.0), (3675.0, 4205.0)]:
        s = ls(93)
        k = linear(x1, x0, s)
        a = sill(k)
        b = a + col(s**2) * (outer(x0) - sill(x0))
        m.bridge("red", a, b, Y + Z)
        k = 1618.0 if x0 < 2000.0 else 3726.0
        index = 0 if k < 2000 else -1
        h = (p[index, j] + p[index, j - 1]) * 0.5
        m.tube("gap", np.stack([sill(k), h + Y * 4.1 + Z * 1.7]), 2.1, 7, axis=X)


def side_windows(m):
    x = seq(ls(217, 1680, 3675), 2640.0, 2729.0, 2820.0, 3524.0)
    t = ls(29)
    z0 = lower(x)
    z1 = upper(x)

    def lay(z, recess=0):
        return aperture(x, z) + col(recess) * Y

    def curve(a, b, r=0):
        return np.stack([lay(a, r), lay(b, r)], 1)

    from laminate import inset, rollups

    rollups(m)
    topw = 7.2 * np.sqrt(1 + upper(x, 1) ** 2)
    a = lay(z1)
    e = lay(z0)
    # The rubber seal thickens in the corner radius of the movable glazing.
    fillet = (
        12.0 * gauss((x - 2725) / 23.0)
        + 14.0 * gauss((x - 2870) / 23.0)
        + 7.0 * gauss((x - 3531) / 22.0)
    )
    z2 = np.maximum(z0 + 7, z1 - 3.27 * topw - fillet)
    m.grid(
        "seal",
        np.stack(
            [
                a,
                lay(z1 - topw, -0.6),
                lay(z2 + 5.0, -6.0),
                lay(z2, -9.6),
                lay(z2 - 1.0, inset(x, z2) - 2.5),
            ],
            1,
        ),
        Y,
    )
    m.grid(
        "chrome",
        np.stack(
            [
                lay(z1, 0.3),
                lay(z1 - 0.79, 1.0),
                lay(z1 - 0.31 * topw, 1.3),
                lay(z1 - 0.78 * topw, 1.12),
                lay(z1 - topw, 0.12),
            ],
            1,
        ),
        Y,
    )
    m.grid("frit", curve(z2 - 3.0, z1 - topw - 5, -16.6), Y)
    m.grid(
        "seal",
        np.stack(
            [e, lay(z0 + 8.0, 4), lay(z0 + 19.0, 0.6), lay(z0 + 24.0, -7), lay(z0 + 23.0, -17.2)], 1
        ),
        Y,
    )
    m.grid(
        "chrome",
        np.stack(
            [
                lay(z0, 0),
                lay(z0 + 0.88, 4),
                lay(z0 + 3.5, 5.1),
                lay(z0 + 16.3, 4),
                lay(z0 + 18.6, 2),
                lay(z0 + 19.0, 0),
            ],
            1,
        ),
        Y,
    )
    m.grid("frit", curve(z0 + 12, z0 + 29, -17.3), Y)

    # Matte, folded pillar caps. The sash center projects farther out than the gaskets.
    def post(x0, x1, x2, x3, mat="trim", recess=1.0, pillar=False):
        w = seq(ls(16), 0.01, 0.022, 0.038, 0.962, 0.978, 0.99)
        h = ls(34)
        u = linear(x0, x1, w)
        v = linear(x2, x3, w)
        xi = linear(u[:, None], v[:, None], h)
        z = linear(lower(xi) + 19.0, upper(xi) - 7.2, h)
        bulge = 1.5 * sin(pi * w[:, None])
        if pillar:
            bulge = (
                bulge
                + 3.7 * sin(pi * h[None, :])
                - 0.9
                - 2.9 * step(0.047, 0.0, np.minimum(w, 1.0 - w))[:, None]
            )
        p = aperture(xi, z) + Y * col(recess + bulge)
        m.grid(mat, p, Y)
        for edge in [p[0], p[-1]]:
            m.band("seal", edge, -19.0 * Y)
            m.tube("seal", edge - 1.4 * Y, 1.6, 7, axis=Y)
        return p

    left = post(2640, 2727, 2724.5, 2795.15, "pillar", 1.55, True)
    right = post(2732, 2818, 2799.65, 2870.0, "pillar", 1.55, True)
    for sign, edge in [(-1, left[0]), (1, right[-1])]:
        k = ls(11)
        b = mixgrid(edge, edge + 4.2 * sign * X - 15.0 * Y, k)
        b += Z * col(np.ones(len(k))) * 0.1
        m.grid("trim", b, Y)
        m.tube("seal", edge + sign * 3.4 * X - 9.3 * Y, 2.18, 7, axis=Y)
    m.bridge("gap", left[-1] - 2 * Y, right[0] - 2 * Y, Y)
    m.tube(
        "gap",
        aperture(np.linspace(2729.0, 2729.55, 6), lower(2729.0) + ls(6, 0, 20)) + 4.3 * Y,
        2.2,
        8,
        axis=Y,
    )
    m.tube(
        "gap",
        aperture(np.linspace(2797.4, 2799.0, 5), upper(2799.0) + ls(5, -8.0, 0.0)) + 1.0 * Y,
        2.23,
        8,
        axis=Y,
    )
    trim = post(3524.0, 3541.0, 3536.0, 3553.0, "seal", -5.4)
    m.tube("gunmetal", trim[6] + Y * 1.77, 2.0, 8, axis=Y)
    post(3541, 3675, 3553, 3675, "frit", -8.0)
    post(1680, 1812, 1680, 1799, "trim", -3.6)
    m.bridge("seal", base(x), base(x) - 18 * Y + 18 * Z, Y)
    weatherstrip(m, "seal", a, 1.39, 7)
    for u in (2580.0, 3460.0):
        seat = sill(u) - 57.0 * Y
        m.cylinder("seal", seat - 3.0 * Z, Z, 10.0, 7.0, 19, 1.5)
        m.cylinder("satin", seat + 3.0 * Z, Z, 4.92, 35.0, 16, 1.8)
        m.cylinder("gunmetal", seat + 37.0 * Z, Z, 5.95, 5.0, 17, 2.0)


def build(m):
    with m.group("Windscreen"):
        screen(m, WG)
    with m.group("Rear glass"):
        screen(m, BG, True)
    with m.group("Roof"):
        build_roof(m)
    with m.mirror():
        with m.group("Roof rails"):
            rails(m)
        with m.group("Door glass"):
            side_windows(m)


if __name__ == "__main__":
    from quick import read_model

    m = read_model("sides")
    build(m)
    m.audit()
    m.save(WORK / "canopy.pkl")
