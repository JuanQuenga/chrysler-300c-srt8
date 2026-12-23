"""Front bumper with separate openings, a continuous side return and molded lip."""

from nose import *
from sheet import *
from sides import side, arches, frontFloor, corner
from draft import issue
from scipy.ndimage import gaussian_filter1d


def inset(p, amount):
    tangent = tangents(p, 0, True)
    return p + amount * tangent[:, ::-1] * [-1, 1]


def flow(p, d, radius):
    # Use an integrated normal field over each corner. Uniform radial offsets
    # self-cross at the tight S-turn where the intake meets the fog light.
    closed = np.vstack([p, p[:1]])
    t = np.r_[0.0, np.cumsum(norm(np.diff(closed, axis=0)))]

    def point(u):
        return np.stack([np.interp(u % t[-1], t, x) for x in closed.T], axis=-1)

    chord = point(t[:-1] + radius) - point(t[:-1] - radius)
    return p + (d / (2.0 * radius)) * chord[:, ::-1] * [-1.0, 1.0]


import chincrown
from nose import path as original_path


def path(pts):
    return chincrown.cover(original_path(pts), pts[..., 0])


def bump_q(pts):
    return path(pts)


def circles():
    a = duct_path()
    b = fog_path()
    center = slot_path()
    return [center, a, b, a[::-1] * [-1, 1], b[::-1] * [-1, 1]]


def creaseZ(u):
    """Height of the lower crease, ignoring the fog lamp. Level under the slots,
    then easing down to the mark at the wheel opening."""
    w = np.abs(u)
    return 260.2 + 1.0 * step(110, 506, w) - 10.45 * smoother(560.0, 872.0, w)


def bezelZ(u):
    """Lower edge of the rim around the fog lamp, concentric with its opening."""
    t = (np.abs(u) - 654.48) / 83.0
    return 319.13 - 79.6 * np.sqrt(np.maximum(1.0 - t * t, 0.0))


def lowerZ(u):
    # The crease wraps under the rim between two tight corners.
    a, b = creaseZ(u), bezelZ(u)
    h = np.maximum(4.2 - abs(a - b), 0.0) / 4.2
    return np.minimum(a, b) - 4.2 * h**3 / 6.0


def lipZ(u):
    w = abs(u)
    return (
        198.45 - 2.64 * step(69.0, 391.0, w) + 2.62 * step(403, 710, w) - 15.43 * step(701, 880, w)
    )


def rail_bottom(u, height=None):
    return bumper(u, lowerZ(u) if height is None else height)


def rail_axis():
    return seq(
        ls(351, -880, 880),
        ls(148, -877.0, -538.0),
        ls(148, 538.0, 877.0),
        ls(71, -270, 270),
        ls(19, -325, -273),
        ls(19, 273, 325),
        [-298.0, -287.0, 0.0, 287.0, 298.0],
    )


def border():
    a = ls(84, -880, 880)
    u = rail_axis()
    l = ls(66, float(lowerZ(880)), FZ)
    r = grille(ls(131, Gs, 1))
    head = np.vstack(
        [
            uv(ls(68, 880, 347.6), FZ),
            r[1:, 1:3],
            r[-2::-1, 1:3] * [-1, 1],
            uv(ls(68, -347.6, -880), FZ)[1:],
        ]
    )
    return polyline(uv(u, lowerZ(u)), uv(880, l), head, uv(-880, l[::-1]))


def band(m, mat, rings, closed=True, hint=None):
    return m.grid(mat, np.stack(rings, 1), hint, (closed, False))


def reveal(m, outer, kind, level):
    # True returns to a separate recessed grille, with painted chamfer and dark depth.
    spec = {
        "duct": (5.17, 10.0, 78.0, 5.9),
        "center": (4.71, 9.0, 61.0, 3.25),
        "fog": (4.38, 8.8, 64.0, 5.4),
    }
    r, blend, d, shrink = spec[kind]
    q = lambda w, z: path(flow(outer, w, (r + shrink) * (2.31 if kind == "duct" else 1.27))) + X * z
    C = np.mean(outer, 0)
    p = path(outer)
    inward = unit(np.mean(p, 0) - p)
    edge = band(
        m,
        "red",
        [
            p,
            q(0.77, 0.05),
            q(0.57 * r, 0.61),
            q(0.87 * r, 1.79),
            q(r, 2.99),
            q(r * 1.15, blend * 0.7),
        ],
        True,
        -X + inward * 0.6,
    )
    a = q(r * 1.15, blend * 0.7)
    b = q(r + shrink, d)
    if kind == "duct":
        # raised upper and lower returns, narrowing into a rectangular throat
        k = step(524.0, 352.0, b[:, 1])
        b += xyz(
            -16 * k - 8.0, 33.6 * k + 3.8 * step(550.0, 571.0, b[:, 1]), (326.0 - b[:, 2]) * 0.073
        )
        n = unit(np.mean(a, 0) - a)
        # Radius at each corner of the duct is visible all the way to the throat.
        inward = unit(uv(np.where(a[:, 1] < 474.0, 1.0, -1.0), np.sign(326.0 - a[:, 2])))
        taper = step(17.0, 43.0, abs(a[:, 2] - 326.0)) * step(64.0, 86.0, abs(a[:, 1] - 466.0))
        h = np.column_stack([np.zeros_like(k), inward]) * col(taper)
        band(
            m,
            "red",
            [
                a,
                mix(a, b, 0.086) + 0.43 * n + 0.47 * h,
                mix(a, b, 0.211) + 0.93 * n + 1.56 * h,
                mix(a, b, 0.512) + 1.91 * n + 3.38 * h,
                mix(a, b, 0.803) + 1.64 * n + 4.82 * h,
                b + 4.91 * h,
            ],
            True,
            n,
        )
        b += 4.91 * h
        # Air enters behind the mid-plane splitter. Only the throat is black.
        from venturi import duct

        duct(m, b, n)
        v = ls(16)
        u = ls(56, 358, 576.45)
        b0 = path(uv(u, 329.48 + 1.67 * step(395.0, 533.0, u)))
        b0[:, 0] += 8.19 + step(446.0, 344.0, u) * 4.27
        lattice = np.array(
            [
                [71.0, -6.6],
                [18.0, -5.93],
                [8.0, -5.86],
                [2.13, -5.42],
                [-0.43, -4.36],
                [-1.75, -2.1],
                [-2.14, -0.25],
                [-2.05, 0.8],
                [-1.33, 2.39],
                [-0.263, 3.75],
                [1.28, 4.77],
                [3.64, 5.50],
                [8.2, 5.85],
                [34.66, 6.19],
                [72.0, 6.51],
            ]
        )
        m.grid("red", b0[:, None] + xyz(lattice[:, 0], 0, lattice[:, 1])[None], -X)
        for x in [414, 537]:
            p0 = bumper(x, 332.2)
            m.block("matte", p0 + X * 73, [14.0, 3.0, 84.0], 1.0)
    elif kind == "center":
        n = unit(np.mean(a, 0) - a)
        from venturi import airbox

        airbox(m, a, b, n)
    else:
        from liproll import param

        center = np.array([param("H10_X", 186.07), param("H10_Y", 644.09), param("H10_Z", 312.77)])
        a1 = unit(np.array([-1.0, param("H10_S", -0.0083), param("H10_U", -0.086)]))
        gauge = param("H10_R", 1.0417)
        k = ls(len(outer), 0.0, 2 * pi, True)
        dy = unit(cross(Z, -a1))
        disk = flatloop(
            center + X * 9, dy, cross(-a1, dy), oval(59.1 * gauge, 59.1 * gauge, len(k))
        )
        cutoff = disk.copy()
        cutoff[:, 0] = np.maximum(a[:, 0] + 6.5, cutoff[:, 0])
        n = unit(np.mean(a, 0) - a)
        # A short flared lead-in precedes the black reveal at the lamp perimeter.
        rim = mix(a, cutoff, 0.84)
        fog_slot(m, a, cutoff)
        band(m, "return", [rim, cutoff, cutoff + 7.0 * X], True, n)
        band(m, "seal", [cutoff + 7 * X, cutoff + 55 * X], True, n)
        m.disk("matte", cutoff + X * (55.0 if level else 0.0), -X)
        if level:
            M = np.eye(3) * gauge + (1.0 - gauge) * np.outer(a1, a1)
            with m.move(M, center - M @ center):
                driving_lamp(m, center, a1)


def fog_slot(m, a, end):
    # Small vertical service opening visible on the ceiling of each lamp well.
    # Photographed from below on the workshop lift, frame 48.
    n = len(a)
    u = ls(n + 1, 0.0, n * 3.62)

    def builder(p):
        return CubicSpline(u, np.vstack([p, p[:1]]), bc_type="periodic")

    Q0 = builder(a)
    Q1 = builder(end)
    c0 = np.mean(a, 0)

    def ceiling(P):
        arc, dist = split(P)
        v = dist / 47.0
        q = Q0(arc)
        r = Q1(arc)
        return mix(q, r, v) - unit(c0 - q) * col(1.33 * np.sin(pi * v / 0.84))

    shape = polyline(
        uv(u, 0.0), uv(u[-1], ls(10, 0, 39.48)), uv(u[::-1], 39.48), uv(0.0, ls(10, 39.48, 0))
    )
    cut = splitline(rounds(14.76, 30.21, 6.78, 9) + [108.65, 22.21], 2.73, True)
    night = inset(cut, 1.68)
    patch = sheet(
        m, "red", ceiling, shape, [cut], [inset(cut, -1.38), inset(cut, -3.57)], 4.1, hint=-1
    )
    lip = ceiling(cut)
    inner = ceiling(night)
    band(m, "red", [lip, mix(lip, inner, 0.53) + 0.22 * Z, inner + 1.51 * Z], True, -Z)
    band(m, "seal", [inner + 1.51 * Z, inner + 9.52 * Z])
    m.disk("matte", inner + 9.52 * Z, -Z)


def driving_lamp(m, p, n):
    # A vacuum-plated vertically fluted back, ribbed light tunnel, and two-part
    # H10 capsule. The reflector narrows behind the 110 mm glass retaining ring.
    y = unit(cross(n, Z))
    z = cross(y, n)
    m.spin(
        "seal",
        p,
        n,
        [
            (37.0, -52.0),
            (55.0, -34.0),
            (57.8, -13.0),
            (58.36, -4.0),
            (58.1, -2.2),
            (56.0, -1.9),
            (54.0, -2.2),
        ],
        88,
    )
    m.spin(
        "beamEdge",
        p,
        n,
        [
            (57.31, -4.1),
            (57.67, 0.25),
            (57.35, 3.1),
            (56.84, 4.9),
            (55.5, 5.92),
            (54.0, 6.36),
            (52.0, 6.2),
            (50.0, 3.33),
            (49.0, 1.0),
        ],
        112,
        n,
    )
    m.spin("zinc", p, n, [(56.72, 3.14), (57.32, 3.54), (57.18, 4.33), (56.26, 4.85)], 112, n)
    m.spin(
        "beamEdge",
        p,
        n,
        [
            (54.83, 4.4),
            (54.2, 5.7),
            (53.47, 6.9),
            (52.13, 7.26),
            (51.6, 7.49),
            (50.1, 7.03),
            (49.9, 6.2),
            (48.8, 3.44),
        ],
        96,
        n,
    )
    # Mouth of the cup, with the individual longitudinal ribs molded into it.
    a, r = params(ls(552, 0.0, 2.0 * pi, True), [0.0, 0.08, 0.18, 0.45, 0.81, 0.98, 1.0])
    out = cos(a)[..., None] * y + sin(a)[..., None] * z
    rib = (0.74 - 0.26 * cos(a * 2)) * cos(a * 138)
    radius = 50.42 - 11.73 * r + 0.583 * sin(pi * r) + rib * 0.37
    q = p + col(radius) * out + col(5.78 - 32.21 * r) * n
    m.grid("fogRibs", q, -out, (True, False))
    # Primary paraboloid, cut into alternating vertical reflector facets.
    u, v = params(ls(94, -1, 1), ls(34, -1, 1))
    t = u * 41.01
    span = np.sqrt(np.maximum(0.1, 41.61**2 - t * t))
    w = v * span
    r = np.hypot(t, w)
    depth = -47.24 + 0.0132 * (w * w) + 0.0131 * (t * t)
    depth += 0.416 * cos(
        2 * pi * t / (6.91 + 0.67 * v * v) + 0.24 * sin(t * 0.93) + 0.65 * v + 0.75 * sin(t * 0.181)
    ) * (1.0 + 0.19 * abs(v)) + 0.17 * gauss(w / 2.2)
    q = (
        p
        + col(t) * y
        + col(w - 1.62) * z
        + col(depth + 0.86 * sin(t * 0.31) * v + 0.28 * sin(w * 0.35) * sin(t * 0.22)) * n
    )
    m.grid("reflectorFoil", q, n)
    m.spin("satin", p, n, [(10.2, -46.5), (9.3, -43.8), (8.1, -42.9), (7.8, -44.0)], 48, n)
    m.cylinder("darksteel", p - 45.0 * n, n, 7.9, 3.7, 36, 0.61)
    m.cylinder("crystal", p - 43.0 * n, n, 6.48, 19.23, 48, 0.98)
    m.cylinder("stopBulb", p - 25.1 * n, n, 5.93, 5.45, 36, 1.54)
    m.cylinder("steel", p - 20.75 * n, n, 5.35, 2.2, 40, 1.0)
    m.cylinder("darksteel", p - 33.0 * n + 27.11 * z, n, 1.67, 2.44, 14, 0.45)
    # Shallowly crowned cover, crest and two alignment lugs.
    m.spin(
        "fogGlass",
        p,
        n,
        [
            (54.54, 4.11),
            (54.32, 6.23),
            (53.72, 7.47),
            (51.83, 8.39),
            (46.7, 9.36),
            (37.0, 10.51),
            (21.0, 11.9),
            (10.0, 12.38),
            (0.0, 12.57),
        ],
        88,
        n,
    )
    for s in [-1.0, 1.0]:
        m.block("crystal", p + 54.2 * s * y + 5.35 * n, [4.92, 7.08, 4.42], 0.86, n, Z)


def lower_face(m, level=1):
    holes = circles()
    points = []
    for p in holes:
        for v in [-1.6, -4.5, -9.5]:
            points.append(inset(p, v))
    u = seq(ls(122, -880, 880), ls(90, 575, 735), ls(90, -735, -575))
    for d in [1.25, 4.0, 9.0, 16.0]:
        points.append(uv(u, lowerZ(u) + d))
    sheet(m, "red", bump_q, border(), holes, points, 10.0, -X)
    with m.group("Center inlet"):
        reveal(m, holes[0], "center", level)
    with m.mirror():
        with m.group("Brake inlet"):
            reveal(m, holes[1], "duct", level)
        with m.group("Fog lamp"):
            reveal(m, holes[2], "fog", level)


@lru_cache(maxsize=1)
def calibration():
    t = np.load(A / "lip-fit.npz")
    return chincrown.calm(CubicSpline(t["axis"], t["delta"]))


@lru_cache(maxsize=1)
def taper_out():
    """Run the lower ridge out toward the wheel in one easy curve. Several rolls
    end within 80 mm of each other there and their sum leaves a small hook."""
    w = ls(881, 0.0, 880.0)
    q, _ = chin_section(w, fair_end=False)
    even = gaussian_filter1d(q, 27.0, axis=0, mode="nearest")
    # Mirror the slope at the wheel so the end does not flatten.
    pad = 2.0 * q[-1] - q[-101:-1][::-1]
    even[-101:] = gaussian_filter1d(np.concatenate([q[-201:], pad]), 27.0, axis=0)[100:201]
    k = step(610.0, 690.0, w) * step(879.0, 842.0, w)
    return CubicSpline(w, (even - q) * k[:, None, None])


def chin_section(u, apply=True, fair_end=True):
    # The small return above the secondary slot casts a hard shadow. Along the
    # sides this section becomes the part line wrapping under the fog-lamp cup.
    u = np.asarray(u)
    w = abs(u)
    sg = np.sign(u)
    # Build the lip under an uninterrupted crease. The fog lamp comes last.
    p = rail_bottom(u, creaseZ(u))
    end = step(759, 880, w)
    angle = step(475, 882, w)
    n = unit(xyz(-1 + angle, sg * (angle + 0.19 * step(260, 650, w)), 0.0))
    bz = lipZ(u)
    h = p[..., 2] - bz
    base = bumper(u, 222.0)
    # Reference the plan apex to the center of the lower lip.
    plan = fn(
        [
            [0.0, 7.65],
            [42.0, 8.33],
            [101.0, 12.26],
            [159.0, 18.49],
            [242.0, 32.84],
            [310.0, 44.26],
            [432.0, 71.17],
            [522.0, 96.89],
            [613.0, 122.1],
            [675.0, 145.4],
            [741.0, 172.1],
            [797.0, 204.7],
            [880.0, 269.0],
        ]
    )
    front = xyz(plan(w), base[..., 1] - 0.91 * sg * step(553, 734, w), bz)
    # Shut line, rounded leading edge, opening and lower flange.
    a = p + 0.9 * n - 1.58 * Z
    b = p + 1.89 * n - 2.78 * Z
    j = p + 1.32 * n - 3.86 * Z
    r = p + (0.52 * n) - 4.66 * Z
    lower = front + 13.8 * Z
    wing = step(525.0, 778.0, w)
    z0 = p[..., 2] - 6.6
    # The upper return stands further back than the lower extremity.
    back = step(322.0, 0.0, w)
    m0 = mix(front, xyz(p[..., 0], p[..., 1], bz), 0.55) + X * col(
        (9.25 * back - 1.4) * step(674.0, 355.0, w)
    )

    # C-shaped top roll, a fairly flat face and a second lip all in body color.
    def place(q, z):
        return xyz(q[..., 0], q[..., 1], z)

    s1 = place(mix(p, m0, 0.52), z0)
    s2 = place(m0, z0 - 2.55)
    s3 = place(m0 + n * 1.25, z0 - 4.9)
    s4 = place(m0 + n * 0.58, z0 - 7.18)
    s5 = place(m0 - n * 2.45, z0 - 8.82)
    s6 = place(lower - 3.83 * n, bz + 16.74)
    s7 = place(lower - 0.84 * n, bz + 15.38)
    s8 = lower + n * 0.06
    # Three radiused levels inside the slot. The sidewalls disappear into the
    # joggle through a very short blend next to the raised tip of the inlet.
    roll = step(316.0, 282.0, w)
    mid = step(311.0, 293.0, w)
    inset0 = step(304.0, 278.0, w)
    d0 = mix(s5, s6, 0.025) - n * col(12.5 * roll)
    d1 = mix(s5, s6, 0.122) - n * col(68.0 * mid)
    d2 = mix(s5, s6, 0.86) - n * col(68.0 * mid)
    d3 = mix(s5, s6, 0.975) - n * col(14.2 * roll)
    s5 = s5 - n * col(3.3 * roll)
    s6 = s6 - n * col(3.0 * roll)
    e1 = front + 9.8 * Z
    e2 = front - 1.4 * n + 6.1 * Z
    e3 = front - 4.1 * n + 3.66 * Z
    e4 = front - 8.8 * n + 1.4 * Z
    e5 = front - 19.7 * n
    # At the ends the profile shares the exact edge of the adjoining fender.
    q = np.stack(
        [p, a, b, j, r, s1, s2, s3, s4, s5, d0, d1, d2, d3, s6, s7, s8, e1, e2, e3, e4, e5], axis=-2
    )
    # Preserve tangent and depth as we meet the quarter panel. Lateral movement
    # vanishes at the end of the bumper, alongside the front wheel.
    adjust = step(678, 880, w)
    s0 = step(587.0, 851.0, w)
    for i in range(1, 22):
        edge = corner(q[..., i, 2].clip(183.0, 268.0))
        amount = (
            (q[..., i, 2] - p[..., 2]) * 0.204
            if i < 20
            else (q[..., i, 2] - p[..., 2]) * 0.203 - [3.0, 13.0][i - 20]
        )
        relief = [
            0.0,
            0.17,
            0.29,
            0.19,
            -0.12,
            -0.15,
            0.04,
            0.55,
            0.66,
            0.42,
            0.16,
            0.07,
            0.01,
            0.03,
            0.12,
            0.18,
            0.26,
            0.32,
            0.15,
            -0.8,
            -0.54,
            -0.65,
        ][i]
        q[..., i, 0] = linear(q[..., i, 0], p[..., 0], s0)
        q[..., i, 1] = linear(q[..., i, 1], p[..., 1] + sg * (relief + amount), s0)
        from sides import cheek, sill_edge

        q[..., i, 1] = linear(
            q[..., i, 1],
            sg
            * (cheek(q[..., i, 0], q[..., i, 2]) - (13.0 if i == 21 else (3.0 if i == 20 else 0))),
            smoother(756.0, 858.0, w),
        )
        q[..., i, 1] += sg * smoother(720.0, 857.0, w) * sill_edge(q[..., i, 2] - q[..., 0, 2])
    # Molded diagonal ends of the secondary air slot. Ease into the painted
    # face rather than stopping the vertical sidewall at the lower ledge.
    taper = gauss((w - 302.0) / 39.0)
    q[..., 8:16, 1] += col(taper * sg) * [-6.0, -12.0, -11.0, -8.0, 1.9, 6.5, 12.0, 9.0]
    q[..., 7:16, 2] += col(step(256.0, 290.0, w) * step(365.0, 315.0, w)) * [
        -0.94,
        -1.83,
        -2.52,
        -3.08,
        -3.88,
        0.81,
        2.22,
        2.53,
        1.65,
    ]
    q[..., 8:17, 0] += col(taper) * [-1.2, -0.72, 0.27, 0.6, 1.0, 2.2, 3.7, 2.28, 1.22]
    # Roll the bottom edge toward the fender. Its section flattens beside
    # the fog lamp before arcing back to the wheel-opening tangent.
    edgeL = step(659.0, 777.0, w) * step(879.0, 802.0, w)
    q[..., 14:, 2] += col(edgeL) * [1.33, 3.17, 5.62, 6.49, 7.12, 7.54, 7.32, 6.43]
    q[..., 12:, 1] -= col(edgeL * sg) * [0.47, 0.89, 1.5, 1.93, 2.15, 2.31, 2.4, 2.8, 3.7, 4.4]
    q[..., -1, 2] -= 1.75 * end
    q[..., 13:17, 2] += col(step(294.0, 207.0, w)) * [1.56, 2.36, 1.18, 0.14]
    q[..., 15, 0] -= 0.096 * step(287.0, 172.0, w)
    # Below the specular edge the lower flange is extended at the ends.
    # The midsection rolls in just behind the plate.
    cornerdrop = step(388.0, 613.0, w) * step(861.0, 738.0, w)
    q[..., 16:, 2] -= col(cornerdrop) * [0.48, 1.59, 3.57, 5.08, 6.91, 7.35]
    q[..., 11:, 0] += col(step(499.0, 151.0, w)) * [
        0.6,
        1.49,
        2.98,
        4.3,
        5.62,
        6.77,
        7.45,
        7.62,
        7.83,
        7.93,
        7.63,
    ]
    if apply and (A / "lip-fit.npz").is_file():
        d = calibration()(w.clip(0.0, 880.0)) * xyz(1.0, sg, 1.0)
        # The correction merges into the aperture and continues around the rolled lip.
        q[..., 9:, :] += d[..., None, :] * col(
            np.array([0.0, 0.04, 0.11, 0.39, 0.61, 0.90, 0.992, 1.0, 1.0, 1.0, 1.0, 0.98, 0.95])
        )
    from liproll import rolled

    q = chincrown.finish(rolled(q, u), u)
    if not fair_end:
        return q, n
    q[..., 5:, :] += taper_out()(w.clip(0.0, 880.0))[..., 5:, :] * xyz(1.0, sg, 1.0)[..., None, :]
    return wrap_bezel(q, u), n


def wrap_bezel(q, u):
    """Cut the fog-lamp rim into the finished lip without moving the lip."""
    w = np.abs(u)
    pick = (w > 560.0) & (w < 750.0) & (lowerZ(u) < creaseZ(u) - 1e-9)
    if not np.any(pick):
        return q
    q = q.copy()
    v = np.asarray(u)[pick]
    old = q[pick]
    rim = chincrown.cover(rail_bottom(v), v)
    new = old.copy()
    # The groove keeps its section and follows the rim.
    new[:, :5] = old[:, :5] + (rim - old[:, 0])[:, None]
    foot = old[:, 12, 2]
    ratio = (new[:, 4, 2] - foot) / (old[:, 4, 2] - foot)
    for i in range(len(v)):
        order = np.argsort(old[i, 4:13, 2])
        height = old[i, 4:13, 2][order]

        def lip(z):
            return np.array([np.interp(z, height, c) for c in old[i, 4:13][order].T]).T

        z = foot[i] + (old[i, 5:12, 2] - foot[i]) * ratio[i]
        # Close the small step between the rim and the face within 7 mm.
        step_ = new[i, 4] - lip(new[i, 4, 2])
        new[i, 5:12] = lip(z) + step_ * smoother(7.0, 0.0, new[i, 4, 2] - z)[:, None]
        new[i, 5:12, 2] = z
    q[pick] = new
    return q


def underlip(m, u, p):
    # Painted return and the two cutouts visible in the shop shot.
    # Use u as the transverse parameter so the arc ends meet the rolled edge.
    def base(q):
        s = q[..., 0]
        v = q[..., 1] / 315.0
        root = chin_section(s)[0][..., -1, :]
        f = step(422.0, 681.0, abs(s))
        dest = xyz(351.0 + 60.0 * step(422.0, 850.0, abs(s)), s * 0.823, 194.0 - 14.5 * f)
        a = mix(root, dest, v)
        # The undertray folds away from the bright painted edge at a second
        # radius. Steel fasteners and the two cutouts are visible from below.
        # Section is constrained by 48 (on lift), 19 and the low press views.
        run = fn(
            [
                [0.0, 0.0],
                [0.025, 3.25],
                [0.053, 7.98],
                [0.132, 20.33],
                [0.181, 26.84],
                [0.23, 33.74],
                [0.289, 37.06],
                [0.326, 38.16],
                [0.394, 38.21],
                [0.59, 32.41],
                [0.832, 17.5],
                [1.0, 0.0],
            ]
        )
        core = 1.0 - step(279.0, 731.0, abs(s))
        roll = step(758, 655, abs(s))
        a[..., 2] -= run(v.clip(0, 1)) * ((0.23 + 0.77 * core) * roll)
        a[..., 2] += (
            (0.17 + 2.97 * step(121.0, 280.0, abs(s)))
            * step(0, 0.22, v)
            * (1.0 - step(0.41, 0.89, v))
        )
        return a

    edge = polyline(
        uv(u, 0), uv(880, ls(16, 0, 315)), uv(u[::-1], 315.0), uv(-880, ls(16, 315.0, 0))
    )
    q = np.array(
        [
            [491.0, 118.0],
            [496.0, 112.0],
            [510.0, 111.0],
            [636.0, 122.0],
            [649.0, 128.0],
            [652.0, 136.0],
            [657.0, 233.0],
            [644.0, 244.0],
            [514.0, 240.0],
            [504.0, 232.0],
        ]
    )
    a = splitline(subdiv(q, True, 2), 8.4, True)
    b = a[::-1] * [-1, 1]
    guides = [
        uv(ls(157, -878.0, 878.0), d)
        for d in [2.0, 5.0, 9.0, 16.0, 26.0, 42.0, 56.0, 73.0, 84.0, 92.0, 104.0]
    ]
    sheet(m, "red", base, edge, [a, b], guides, density=13.0, hint=-Z)
    for hole in [a, b]:
        g = base(hole)
        d = unit(g.mean(0) - g)
        r = g + d * 3.8 + Z * 8.0
        band(m, "red", [g, g + d * 2.2 + Z * 2.2, r, r + Z * 24.0], True, -Z + d)
        band(m, "shade", [r + 24.0 * Z, r + 66 * Z], True, d)
        m.disk("matte", r + 66.0 * Z, -Z)
    far = base(uv(u, 315.0))
    m.band("return", far, 23 * Z)
    # The central shield bolts and a raised underside rib show up at grazing angles.
    for y in [-428, -315, -133, 0, 133, 315, 428]:
        a = base(np.array([y, 242.0]))
        m.cylinder("shade", a, Z * -1, 13.0, 1.53, 20, 0.44)
        m.cylinder("iron", a - Z, -Z, 6.0, 4.0, 6, 0.8)
    for x in [64.0, 219.0]:
        m.tube("return", base(uv(ls(63, -463, 463), x)) + Z * 2.65, 3.36, 6, axis=Z)


def blade(m):
    u = rail_axis()
    sect, n = chin_section(u)
    nn = gridnorm(sect)
    if dot(nn[:, 3], n).sum() < 0:
        nn = -nn

    def patch(mat, mask, i, j):
        m.grid(mat, sect[mask, i : j + 1], n[mask], N=nn[mask, i : j + 1])

    patch("red", slice(None), 0, 9)
    for f in [u <= -298.0, u >= 298.0]:
        patch("red", f, 9, 14)
    center = abs(u) <= 298.0
    patch("red", center, 9, 10)
    patch("shade", center, 10, 11)
    patch("matte", center, 11, 12)
    patch("red", center, 12, 13)
    patch("red", center, 13, 14)
    patch("red", slice(None), 14, 21)
    underlip(m, u, sect[:, -1])
    for sg in [-1, 1]:
        for z, length, dx, h in [(230.0, 40.0, 64.0, 40.0), (304.0, 56.0, 62.0, 60.0)]:
            k = np.array([dx, sg * 81.45, z])
            m.block("red", k, [length, 6.8, h], 2.5)
    # lower line continues all the way around to the arch
    x = ls(40, FR, 440.0)
    with m.mirror(False):
        from sides import lip_line

        # The groove starts a little behind the joint with the bumper skin.
        g = x[x > FR + 15.0]
        a = side(g, lip_line(g) + 1.17)
        m.tube("return", a, 0.73, 6, axis=Z)
        m.band("return", side(x, frontFloor(x)), -43 * Y, -Z)


def lineplate(m):
    # US plate carrier on the real car. Four different fastener styles, two
    # rectangular sockets and a pair of upper diagonal slots visible from below.
    def face(q, d=0):
        u, v = split(q)
        return xyz(5.95 + 1.18 * (u / 160.0) ** 2 + 0.0052 * v + 0.778 * d, -u, 403.58 + v)

    border = splitline(rounds(320.0, 169.0, 13.5, 10), 7.6, True)
    inset0 = splitline(rounds(311.0, 160.0, 9.0, 10), 7.6, True)
    holes = []
    for s in [1.0, -1.0]:
        a = rounds(28.2, 29.2, 2.6, 5) + [s * 120.6, 2.0]
        sn = 0.71 * s
        cs = 0.71
        b = rounds(28.3, 13.29, 2.82, 5) @ np.array([[cs, -sn], [sn, cs]]) + [s * 117.33, 57.2]
        holes += [a, b]
    sheet(m, "plinth", face, inset0, holes, density=15.0, hint=-X)
    for j, r in enumerate(holes):
        a = face(r)
        b = face(r, 7.38 if j % 2 else 6.87)
        n = unit(a.mean(0) - a)
        band(m, "seal", [a, mix(a, b, 0.16) + n, b + n * 2.6], True, n)
        if j % 2:
            # The two angled clearance slots have visible metal retaining clips.
            m.disk("black", b, -X)
            t = rounds(25.47, 10.89, 2.24, 6)
            sign = 1.0 if j == 1 else -1.0
            v = t @ np.array([[0.7071, -0.7071 * sign], [0.7071 * sign, 0.7071]]) + [
                sign * 117.33,
                57.2,
            ]
            m.tube("zinc", face(v, 6.41), 1.32, 8, True, axis=X)
            m.tube("satin", face(v, 3.64), 0.72, 6, True, axis=X)
        else:
            m.disk("seal", mix(a, b, 0.76), -X)
            m.tube("zinc", face(r, 5.94), 1.07, 7, True, axis=X)
    # Outer raised lip and curved closure where the carrier seats on the bumper.
    q = rounds(320.0, 169.0, 13.5, 12)
    p = rounds(311.0, 160.0, 9.0, 12)
    rear = face(q, 34.1)
    t = rear[:, 2]
    y = rear[:, 1]
    rear[:, 0] = (
        6.57 + 0.000275 * y * y + 10.8 * step(389.0, 321.0, t) + 3.6 * step(447.0, 482.0, t)
    )
    band(
        m,
        "plinth",
        [
            face(p),
            face(p, -4.3),
            face(p, -5.8),
            face(mix(p, q, 0.46), -6.4),
            face(q, -5.2),
            face(q, -2.5),
            face(q, 2.69),
            rear,
        ],
        True,
        -X,
    )
    # A tapered web behind the plate clears the convex diamond lattice.
    m.band("seal", rear, -0.89 * X, closed=True)
    m.tube("seal", face(q, -3.9), 0.83, 6, True, axis=X)
    for s in [-1.0, 1.0]:
        for y, d in [(120.6, 2.0), (90.4, -63.5)]:
            center = face(np.array([s * y, d]), 0.0)
            a = center.copy()
            a[0] = 9.34 if y > 110 else 6.66
            m.cylinder("darksteel", a, -X, 7.85, 1.61, 28, 0.36)
            m.cylinder("steel", a - 1.25 * X, -X, 6.94, 1.19, 26, 0.35)
            m.cylinder("bright", a - 2.44 * X, -X, 6.45, 3.5, 6, 0.48)
            m.cylinder("satin", a - 5.92 * X, -X, 4.82, 0.64, 26, 0.19)
            if y < 110:
                m.block("steel", a - 6.52 * X, [7.0, 1.12, 0.28], 0.08, -X, Z)
        m.block("plinth", face(np.array([145.4 * s, 70.8]), -2.42), [12.4, 15.3, 4.56], 1.28, -X, Z)
        m.block("black", face(np.array([140.3 * s, 70.8]), -3.56), [1.16, 15.6, 3.86], 0.51, -X, Z)
    for s in [1.0, -1.0]:
        q = face(np.array([s * 79.0, -80.4]), 7.94)
        m.cylinder("seal", q, -Z, 7.0, 4.8, 19, 0.65)
        m.cylinder("gunmetal", q - 4.27 * Z, -Z, 4.4, 1.56, 7, 0.33)
    center = face(np.array([0.0, 2.51]))
    m.cylinder("seal", center, -X, 6.8, 1.45, 23, 0.19)
    m.cylinder("darksteel", center - 1.23 * X, -X, 5.38, 1.93, 24, 0.34)
    m.cylinder("zinc", center - 3.1 * X, -X, 2.94, 0.68, 6, 0.15)


def rubber_strip(m):
    from markers import build

    build(m)


def build(m, detail=1):
    with m.group("Front fascia"):
        lower_face(m, detail)
        blade(m)
    with m.mirror():
        with m.group("Corner molding"):
            rubber_strip(m)
    with m.group("Front plate plinth"):
        lineplate(m)


if __name__ == "__main__":
    from quick import read_model
    import hood

    m = read_model("canopy")
    hood.build(m)
    build(m)
    m.audit()
    m.save(WORK / "chin.pkl")
