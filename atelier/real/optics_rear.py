"""Optical internals of the North American two-strip 300C lamp.
Prism arrays, reflectors, lamp wells and bulbs are independent geometry.
"""

from forge import *
from sheet import *
from lamps import lamp


def surface(u, h, r=0.0):
    v = (h - 733.0) / 330.0
    q = lamp(u, v)
    if np.isscalar(r) and not r:
        return q
    return q - col(r) * normal(lamp, u, v)


def diamond(m, at, nx, ny, wrap=False):
    # Independent corner cubes. Each pin has three orthogonal faces in its own
    # local frame. Merely bending a plane with a diamond pattern damages that
    # geometry on the wraparound side reflex.
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    x = ix.ravel() + 0.5 * (iy.ravel() % 2)
    y = iy.ravel()
    u = (x + 0.54) / (nx + 0.58)
    v = (y + 0.57) / (ny + 0.16)
    base = at(u, v, 1.12)
    du = at(u + 0.47 / nx, v, 0.24) - at(u - 0.47 / nx, v, 0.24)
    dv = at(u, v + 0.461 / ny, 0.24) - at(u, v - 0.461 / ny, 0.24)
    n = unit(cross(du, dv))
    e = unit(du)
    f = unit(cross(n, e))
    # Pin size varies with the space in the mould. Do not merge normals at
    # a step, irrespective of the smoothing used on the transparent cover.
    d = np.minimum(norm(du), norm(dv) * 1.155) / np.sqrt(3.0)
    alpha = (np.arange(3) * 120.0 - 90.0) * pi / 180.0
    b = col(d)[:, None, :] * (
        col(cos(alpha)) * e[:, None, :]
        + col(sin(alpha)) * f[:, None, :]
        + n[:, None, :] / np.sqrt(2.0)
    )
    if np.max(abs(dot(unit(b), unit(np.roll(b, 1, axis=1))))) > 0.001:
        raise ValueError("skew pin")
    colors = ["sidePrism", "sidePrism", "rubyEdge"] if wrap else ["rubyEdge", "lightred", "prism"]
    for j, mat in enumerate(colors):
        p = base + b[:, j]
        q = base + b[:, (j + 1) % 3]
        w = np.stack([base, p, p + q - base, q], axis=1)
        N = unit(cross(p - base, q - base))
        vv = w.reshape(-1, 3)
        m.raw(mat, vv, np.repeat(N, 4, axis=0), np.arange(len(vv)).reshape(-1, 4), X + Y)


def coupler(m):
    # A narrow red outer return around the aft end of the quarter panel.
    # Its sloping boundary is parallel to the change in the face of the lens.
    def wall(u, v, d):
        a = 0.794 + 0.01 * v + 0.023 * step(0.68, 0.978, v)
        b = 0.949 + 0.016 * v
        t = linear(a, b, u)
        h = (
            750.2
            + 7.17 * u
            + v * (196.2 - 11.2 * u)
            - 2.73 * gauss((u - 0.083) / 0.073) * step(0.89, 1.0, v)
        )
        return surface(t, h, 4.52 + d)

    u, v = params(14, 31)
    q = wall(u, v, 1.2)
    m.grid("ruby", q - 0.32 * Y, Y)
    for offset, mat, r in [(0.0, "rubyEdge", 1.54), (0.034, "wine", 0.92)]:
        k = linear(offset, 1 - offset, ls(13))
        v = linear(offset * 0.5, 1.0 - offset * 0.5, ls(39))
        p = polyline(
            wall(k, v[0], 0.35),
            wall(k[-1], v, 0.35),
            wall(k[::-1], v[-1], 0.35),
            wall(k[0], v[::-1], 0.35),
        )
        m.tube(mat, p, r, 6, closed=True)
    diamond(m, lambda u, v, d: wall(0.064 + 0.882 * u, 0.018 + 0.964 * v, d), 17, 87, True)
    # The top of the stack has a separate turned rim behind the long side
    # reflector which catches a thin line of light under the exterior corner.
    u, v = params(ls(42), ls(13, 0.0, pi * 0.5))
    h = wall(u, 1.0, 1.0)
    e = unit(tangents(h, 0))
    normal = unit(cross(e, Z))
    arc = h - col(7.0 * (1 - cos(v))) * normal + col(7.0 * sin(v)) * Z
    m.grid("sleeve", arc, Y + Z)
    m.band("rubyFoil", arc[:, -1], -Y * 9.0, Z)
    w = ls(61)
    for t, r in [(0.044, 0.42), (0.066, 0.31), (0.952, 0.41)]:
        m.tube("rubyEdge", wall(t, w, 0.18), r, 6, axis=X)


def crossbeam(m, slits, out):
    # Microprism panels just above and between the slots. The base is curved,
    # and every cell has independent facet normals, including in the GLB.
    def decorate(lo, hi, nrows):
        s, t = params(ls(73, 0.069, 0.718), ls(4, lo, hi))
        m.grid("rubyEdge", surface(s, t, 6.14), X)

        def pad(u, v, d):
            return surface(0.071 + 0.644 * u, lo + 0.74 + v * (hi - lo - 1.48), 4.23 + d)

        diamond(m, pad, 70, nrows)
        u = ls(48, 0.07, 0.719)
        for z in (lo, hi):
            m.tube("lightred", surface(u, z, 3.1), 0.596, 5)

    decorate(778.45, 796.44, 7)
    decorate(824.0, 838.1, 6)
    s, h = params(ls(41, 0.058, 0.723), ls(5, 738.0, 750.4))
    m.grid("rubyEdge", surface(s, h, 4.38), X)
    # Reverse reflectors, each split into dissimilar polished sections.
    for j, (h0, h1) in enumerate(slits):
        u = ls(56, *out)
        h = ls(9, h0, h1)
        rim = polyline(
            surface(u, h0), surface(u[-1], h), surface(u[::-1], h1), surface(u[0], h[::-1])
        )
        m.tube("ruby", rim - 3.81 * X, 1.34, 8, True)
        for value, sign in [(h0, 1.0), (h1, -1.0)]:
            w = (3.46 if sign == 1 else 2.14) + 0.22 * j
            s, t = params(u, w * np.array([0.0, 0.062, 0.123, 0.498, 0.846, 0.956, 1.0]))
            q = surface(s, value + sign * t, 3.04 + 0.116 * (t - 1.85) ** 2)
            m.grid("beamEdge", q, X + Y * 0.6)
            m.tube("bright", q[:, 0], 0.52, 6, axis=X)
            m.tube("frost", q[:, -1], 0.45, 6, axis=X)
        s, t = params(u, [0, 1])
        m.grid("steel", surface(s, linear(h0, h1, t), 18.5), X + 0.81 * Y)
        # The end cells are angled away, the centre ones nearly flat.
        b = np.array([0.0, 0.072, 0.181, 0.313, 0.433, 0.542, 0.64, 0.743, 0.872, 0.947, 1.0])
        tilt = np.array([-1.9, 3.6, -2.15, 2.4, -3.7, 1.17, 4.8, -0.92, -4.26, 1.28]) * (
            1.0 if j else -0.9
        )
        for k in range(len(tilt)):
            v, t = params(ls(11), ls(10))
            s = linear(out[0], out[1], linear(b[k], b[k + 1], v))
            h = linear(h0 + 1.71, h1 - 2.21, t)
            d = (
                12.7
                + 0.624 * tilt[k] * (v - 0.5)
                - 6.43 * (t - 0.451) ** 2
                - close_radius(v, t, k, j)
                + 0.947 * sin(4.78 * k) * (t - 0.5)
            )
            d += (-1.87 if j else 3.26) * (t - 0.5) + 1.049 * sin(2.1 * k + 0.6) * sin(pi * v)
            d += ((1.74 if j else 5.79) * sin(4.34 * k - 0.33) + 1.64 * cos(k * 9.715)) * (t - 0.5)
            d += 1.81 * (v - 0.5) * (t - 0.5) * cos(k * 0.72 + 0.41) * (-1.0 if j else 1.7)
            q = surface(s, h, d)
            m.grid("beamFoil" if k % 4 or not j else "reflectorFoil", q, X + 0.53 * Y)
            m.tube("frost", q[0], 0.156, 4)
            if not j:
                line = q[np.arange(10) * 10 // 10, np.arange(10) if k % 2 else np.arange(9, -1, -1)]
                m.tube("satin", line + X * 0.29, 0.234, 5)
            m.bridge("steel", q[0], surface(s[0], h[0], 17.9))
            m.bridge("satin", q[-1], surface(s[-1], h[-1], 17.9))
        # Thin paired central lens ribs.
        for k in [0.42, 0.43, 0.505, 0.574]:
            t = ls(9, h0 + 3.9, h1 - 3)
            m.tube("clearEdge", surface(linear(*out, k), t, 3.0), 0.162 if k != 0.505 else 0.33, 5)


def close_radius(v, t, k, j):
    return 0.78 * (v - 0.5) ** 2 + 0.12 * sin(t * 4 + v * 2 + k + j)


def setup_fast_depth():
    # Cover inverse lookup for the reflectors, with a differentiable interpolant.
    ys = ls(105, 631.0, 809.0)
    zs = ls(138, 823.0, 1058.0)
    x, z = params(ys, zs)
    u0 = np.zeros_like(x)
    u1 = np.ones_like(x)
    v = clip((z - 733.0) / 330.0)
    for _ in range(18):
        u = (u0 + u1) * 0.5
        q = lamp(u, v)
        v = clip(v + (z - q[..., 2]) / 330.0)
        a = q[..., 1] < x
        u0 = np.where(a, u, u0)
        u1 = np.where(a, u1, u)
    return RectBivariateSpline(ys, zs, lamp((u0 + u1) / 2, v)[..., 0])


@lru_cache(maxsize=1)
def cap():
    return setup_fast_depth()


def cover(y, z):
    return cap().ev(y, z)


# Dimensions from the matched rim silhouettes in bullseye.py. The lower
# cup is deeper and the smaller reflector overlaps its rim at twelve o'clock.
def stamped(a, r, top):
    c = cos(a)
    s = sin(a)
    if top:
        y = 721.7 + 43.81 * r * c + 1.64 * s * r
        z = 989.38 + 46.12 * r * s * (1.0 + 0.011 * c)
        # There is a shallower setback at the outer edge of the upper bowl.
        inset = 8.29 - 3.91 * c + 3.44 * s - 2.48 * c * s
    else:
        y = 729.95 + 59.51 * c * (1.0 - 0.074 * s) + 1.7 * s
        z = 904.4 + 60.52 * s * (1.0 + 0.028 * c)
        inset = 24.73 - 1.315 * c - 1.13 * s - 1.96 * c * s
        # The upper lamp overlaps this one by 22 mm. Trim its projected rim
        # toward the smaller cup, retaining thickness through the junction.
        oc = (y - 720.18) / 46.1
        h = 989.38 - 48.18 * np.sqrt(np.maximum(0.009, 1.0 - oc**2))
        depth = 0.5 * (z - h + np.hypot(z - h, 1.3))
        z -= depth * step(0.986, 0.75, abs(oc)) * step(0.0, 0.47, s) * 0.94
        y, z = 729.95 + (y - 729.95) * r, 904.4 + (z - 904.4) * r
    return y, z, inset


@lru_cache(maxsize=1)
def template():
    p = A / "reflector-die.npy"
    if p.is_file():
        return np.load(p)
    return np.zeros((2, 2, 7))


def stamping(a, coef):
    # Limit the die to three harmonics to avoid distorting a circular stamp
    # to fit a particular viewing angle or a glint in the clear cover.
    d = np.stack([np.ones_like(a)] + [f(j * a) for j in [1, 2, 3] for f in [cos, sin]], -1)
    return np.moveaxis(d @ coef.T, -1, 0)


def rim_guide(a, r, top):
    y, z, h = stamped(a, r, top)
    b, s = stamping(a, template()[int(top)])
    blend = 1.0 if top else 1.0 - step(0.49, 0.9, sin(a)) * step(0.81, 0.23, abs(cos(a)))
    return y + r * b * cos(a), z + r * b * sin(a) * blend, h + s


def reflector_panel(m):
    # yz traces meet inside the lower edge of the two lip returns.
    a = ls(128, 0, 2 * pi, True)
    top = Polygon(np.stack(rim_guide(a, 1.033, True)[:2], 1))
    bot = Polygon(np.stack(rim_guide(a, 1.028, False)[:2], 1)).buffer(0.0)
    cut = top.union(bot).buffer(2.0).buffer(-2.0)
    if cut.geom_type == "MultiPolygon":
        cut = top.union(Polygon(np.stack([729.95 + 60.8 * cos(a), 904.4 + 61.86 * sin(a)], 1)))
    hole = np.asarray(cut.exterior.coords)[:-1]
    outer = splitline(
        np.array(
            [
                [642.0, 832.0],
                [798.0, 832.0],
                [803.0, 858.0],
                [802.0, 908.0],
                [795.0, 956.0],
                [785.0, 991.0],
                [765.0, 1027.0],
                [743.0, 1050.0],
                [664.0, 1051.0],
                [649.0, 927.0],
            ]
        ),
        4.5,
        True,
    )

    def seat(yz):
        y, z = yz.T
        h = 38.2 + 34.0 * step(977.0, 930.0, z)
        h += 12.0 * step(734.0, 788.0, y) * step(886.0, 962.0, z)
        h -= 11.0 * step(680.0, 654.0, y)
        h -= 22.0 * step(880.0, 835.0, z)
        h -= 7.0 * step(1020.0, 1051.0, z)
        h += 1.54 * cos((y - 659.0) * 0.156) * step(920.0, 869.0, z)
        return xyz(cover(y, z) - h, y, z)

    sheet(m, "stopCavity", seat, outer, [hole], density=3.2, hint=X)
    lip = seat(outer)
    m.tube("prism", lip, 0.58, 7, True)
    turned = lip - 22.0 * X - 6.0 * Y
    corner = col(step(996.0, 1046.0, lip[:, 2]) * step(690.0, 745.0, lip[:, 1]))
    turned += (8.21 * X - 11.0 * Y - 24.6 * Z) * corner
    m.bridge("reflectorCase", lip, turned, -X, True)
    w = seat(hole)
    q = unit(w - [4669.0, 727.0, 923.0]) * 3.5
    m.bridge("rubyFoil", w, w + q - 18.0 * X, X, True)
    # The shelf under the larger cup is scalloped to bounce light forward.
    for j in range(14):
        k, h = params(ls(7), ls(5))
        y = 644.0 + j * 10.9 + k * 10.93
        z = 837.0 + h * (7.67 + 0.0034 * (y - 724.0) ** 2)
        p = xyz(cover(y, z) - 12.0 - h * 31.0 - 3.67 * sin(k * pi), y, z)
        m.grid("rubyFoil" if j % 3 else "prism", p, X + Z)


def stoplamp(m, top):
    offset = 8.29 if top else 24.73

    def footprint(angle, r):
        return rim_guide(angle, r, top)[:2]

    def trace(a, r, h):
        yy, zz, shift = rim_guide(a, r, top)
        return xyz(cover(yy, zz) - h - shift + offset, yy, zz)

    def polished(mat, profile):
        a, r = params(ls(120, 0, 2 * pi, True), np.array(profile)[:, 0])
        m.grid(mat, trace(a, r, np.array(profile)[None, :, 1]), X, (True, False))

    depth = 55.0 if top else 63.0
    # Rolled, stamped reflectors. The broad cylindrical skirts sit in front
    # of the polished surround and carry a step about 18 mm behind the lip.
    a = ls(224, 0, 2 * pi, True)

    def roll(w, mat):
        aa, u = params(a, np.asarray(w)[:, 0])
        yy, zz, shift = rim_guide(aa, u, top)
        y1, z1, s1 = rim_guide(aa, 1.0, top)
        d = np.asarray(w)[None, :, 1]
        h = step(0.0, 21.0, d)
        dx = np.minimum(cover(y1, z1) - s1 - d, cover(yy, zz) - 3.32)
        e = xyz(0.0, cos(a), sin(a))
        m.grid(mat, xyz(dx, yy, zz), e, (True, False))

    roll(
        [
            (1.036, 2.3),
            (1.0375, 2.7),
            (1.0385, 3.33),
            (1.039, 4.05),
            (1.0391, 6.0),
            (1.0391, 12.0),
            (1.039, 17.66),
            (1.0399, 18.21),
            (1.0428, 18.61),
            (1.057, 18.98),
            (1.062, 19.35),
            (1.064, 19.72),
            (1.065, 20.4),
            (1.0649, 24.0),
            (1.0648, 38.0),
            (1.065, 48.0),
            (1.065, 58.0),
        ],
        "sleeve",
    )
    polished(
        "lipSilver",
        [
            (1.036, offset + 2.31),
            (1.035, offset + 0.93),
            (1.031, offset + 0.42),
            (1.025, offset - 0.112),
            (1.017, offset - 0.493),
            (1.007, offset - 0.697),
            (0.996, offset - 0.74),
            (0.985, offset - 0.606),
            (0.978, offset - 0.307),
            (0.972, offset + 0.2),
            (0.966, offset + 1.0),
        ],
    )
    # Consecutive rolled edges show up as two distinct arcs in the
    # unmounted lens. A clear shoulder leaves a fine shadow between them.
    aa = ls(196, 0, pi * 2, True)
    m.tube("lipSilver", trace(aa, 1.023, offset - 0.18), 0.647, 12, True)
    m.tube("hotFoil", trace(aa, 1.031, offset + 0.78), 0.426, 10, True)
    polished(
        "ruby",
        [
            (0.982, offset + 0.4),
            (0.976, offset + 0.28),
            (0.971, offset + 0.1),
            (0.958, offset + 1.3),
            (0.95, offset + 5.2),
            (0.937, offset + 8.6),
        ],
    )
    # The back of the bowl is an annulus normal to the bulb. The outer
    # opening is swept back toward the flank to follow the cover.
    n = unit([1.0, -0.009, 0.006])
    p = np.array([4636.2, 725.05, 990.1]) if top else np.array([4631.4, 732.4, 905.7])
    yc, zc = p[1:]
    rad = 30.7 if top else 36.28

    def bowl(a, r, h=0.0):
        yy = yc + rad * cos(a)
        zz = zc + rad * sin(a)
        ty, tz, shift = rim_guide(a, 0.957, top)
        y0 = linear(yy, ty, r + 0.176 * (r - r * r))
        z0 = linear(zz, tz, r + 0.122 * (r - r * r))
        xr = cover(ty, tz) - shift - 4.7
        # The flared inner half is convex, the outer one nearly parallel.
        delta = 0.683 if top else 0.742
        bow = delta * (r - r * r) * np.maximum(0.0, xr - p[0] - 19.0)
        x0 = linear(p[0] + 19.0, xr, r) + h - bow
        x0 = np.minimum(x0, cover(y0, z0) - 3.35)
        return xyz(x0, y0, z0)

    a = ls(103, 0, 2 * pi, True)
    m.bridge("rubyFoil", bowl(a, 1.0), trace(a, 0.963, offset + 7.0), X, True)
    # back wall of the socket, annular dish and bulb retainer
    for mat, prof in [
        (
            "wine",
            [
                (9.0, 1.0),
                (10.0, 1.0),
                (10.6, 1.1),
                (11.0, 7.0),
                (12.0, 9.4),
                (14.6, 10.0),
                (15.7, 9.4),
                (16.0, 7.0),
                (16.3, 2.0),
            ],
        ),
        (
            "ruby",
            [
                (15.7, 2.1),
                (15.9, 7.9),
                (16.7, 10.4),
                (17.1, 10.76),
                (18.0, 10.53),
                (18.7, 9.3),
                (18.55, 6.4),
                (18.2, 5.9),
            ],
        ),
        (
            "rubyFoil",
            [
                (18.0, 5.6),
                (19.0, 5.4),
                (20.0, 5.9),
                (rad * 0.776, 8.15),
                (rad * 0.83, 9.2),
                (rad * 0.85, 10.3),
            ],
        ),
        (
            "rubyFoil",
            [
                (rad * 0.831, 10.1),
                (rad * 0.85, 11.0),
                (rad * 0.88, 11.5),
                (rad * 0.885, 10.1),
                (rad * 0.91, 9.1),
            ],
        ),
        (
            "reflectorFoil",
            [
                (rad * 0.897, 9.05),
                (rad * 0.92, 9.2),
                (rad * 0.985, 13.8),
                (rad, 18.6),
                (rad + 0.1, 20.41),
            ],
        ),
    ]:
        m.spin(mat, p, n, prof, 84, X)
    # The individual facets have discontinuous normals. The walls between
    # facets do not continue to the base of the bulb.
    N = 24 if top else 28
    for k in range(N):
        u, v = params(
            np.array([0.0, 0.056, 0.213, 0.5, 0.789, 0.964, 1.0]),
            [
                0.0,
                0.018,
                0.064,
                0.11,
                0.147,
                0.211,
                0.251,
                0.341,
                0.405,
                0.486,
                0.562,
                0.639,
                0.721,
                0.775,
                0.834,
                0.912,
                0.961,
                1.0,
            ],
        )
        a = 2 * pi * (k + u) / N
        h = 1.74 * sin(u * pi) * (0.52 + 0.2 * cos(a)) + 0.48 * sin(3 * k + 0.65) * sin(pi * u)
        h += 1.01 * sin(7.62 * v + k * 0.291) * sin(pi * v) + 0.384 * sin(
            18.8 * v + 0.136 * k
        ) * sin(pi * v)
        g = bowl(a, v, h)
        g += col(
            1.55 * sin(pi * u) * sin(v * pi) * sin(2.71 * v + 0.69 * k)
            + 0.319 * sin(6.0 * pi * v + u) * sin(pi * v)
        ) * xyz(0.0, cos(a), sin(a))
        mat = [
            "rubyFoil",
            "reflectorFoil",
            "rubyFoil",
            "chrome",
            "rubyFoil",
            "reflectorFoil",
            "stopCavity",
            "reflectorFoil",
        ][k % 8]
        m.grid(mat, g[:, :7], X)
        m.grid(mat, g[:, 6:], X)
        m.tube("lipSilver", g[0, :7], 0.193, 5)
        seg = (
            np.array([0.012, 0.171, 0.48, 0.921, 0.97, 1.0])
            if top
            else np.array([0.0, 0.081, 0.515, 0.74, 0.889, 1.0])
        )
        t, r = params(seg, [rad * 0.831, rad * 0.88, rad * 0.92, rad * 0.98, rad * 1.009])
        t = 2 * pi * (k + t) / N
        x = np.array([9.6, 9.9, 10.7, 15.23, 19.0]) + 0.6 * np.sin(t * N)
        z0 = xyz(x, r * cos(t), r * sin(t)) + p
        m.grid("hotFoil" if k % 5 else "reflectorFoil", z0, X)
        m.tube("rubyEdge", z0[0], 0.21, 5)
        if k % 2 == 1:
            m.tube(
                "rubyFoil",
                np.linspace(p + xyz(6.0, 19.0 * cos(t[0, 0]), 19.0 * sin(t[0, 0])), z0[0, 0], 3),
                0.29,
                4,
                axis=X,
            )
    # Lip and the fluted wall immediately behind it
    a = ls(108, 0, 2 * pi, True)
    for r, d, mat, t in [
        (0.978, 1.21, "hotFoil", 0.62),
        (0.924, 8.7, "rubyEdge", 0.339),
        (0.965, 4.1, "wine", 0.492),
    ]:
        m.tube(mat, trace(a, r, offset + d), t, 5, closed=True)
    m.cylinder("darksteel", p + 1.4 * n, n, 9.3, 7.7, 40, 0.57)
    m.spin("steel", p, n, [(8.8, 8.7), (9.8, 9.1), (10.4, 10.1), (9.7, 11.3), (8.6, 11.5)], 48, X)
    m.spin(
        "lens",
        p,
        n,
        [
            (8.0, 8.0),
            (9.0, 12.0),
            (10.4, 15.0),
            (10.58, 21.4),
            (10.31, 26.1),
            (9.65, 29.6),
            (8.1, 32.0),
            (6.8, 33.9),
            (4.0, 35.1),
            (1.0, 35.54),
            (0.05, 35.6),
        ],
        50,
        X,
    )
    for k in [-1, 1]:
        m.tube(
            "stopBulb",
            p + xyz([9.0, 16.0, 21.0, 27.0], np.array([3.55, 4.1, 4.1, 3.6]) * k, -1.41),
            0.394,
            6,
        )
        m.tube(
            "stopBulb",
            p + xyz([9.0, 17.0, 21.0, 24.0], np.array([2.12, 4.1, 4.25, 3.45]) * k, 2.64),
            0.285,
            5,
        )
    for j, h in [(26.6, -1.41), (23.65, 2.64)]:
        t = ls(45, -3.6, 3.6)
        m.tube("stopBulb", p + xyz(j + 0.392 * sin(9.6 * t), t, h + 0.392 * cos(9.6 * t)), 0.185, 4)
    for r, d in [(9.7, 10.13), (9.89, 20.2)]:
        m.tube("rubyEdge", p + xyz(d, r * cos(a), r * sin(a)), 0.253, 5, closed=True, axis=X)


def surfaces(m, slits, out):
    coupler(m)
    crossbeam(m, slits, out)
    stoplamp(m, False)
    stoplamp(m, True)
