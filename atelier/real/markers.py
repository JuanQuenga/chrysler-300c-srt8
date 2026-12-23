"""Two-zone front marker lens in the bumper guard. Dimensions in mm.
Registration uses the lens corners read independently on the primary orbit.
"""

from sheet import *
from nose import beadline

L, H = 565.0, 78.0
ow, oh = 0.179 * L, 0.594 * H
center = np.array([(0.803 + 0.982) * L * 0.5, (0.186 + 0.78) * H * 0.5])
edge = rounds(L, H, 6.86, 11) + np.array([L / 2.0, H / 2.0])
outer = splitline(edge, 4.4, True)


def ovalr(shrink):
    return splitline(
        rounds(ow - 2.0 * shrink, oh - 2.0 * shrink, max(0.88, 3.8 - shrink * 0.72), 7) + center,
        3.8,
        True,
    )


def shield(uvs, dist=0.0):
    t, s = split(uvs)
    u = t / L
    v = s / H
    p = beadline(u, v)
    # The main face returns toward the fascia through three distinct radii.
    dg = linear(1.0, 0.48, step(0.65, 0.81, u))
    b = 4.35 * (step(6.0, 0.0, t) + step(L - 5.0, L, t)) + dg * (
        5.35 * step(8.0, 0.0, s) + 5.73 * step(H - 8.0, H, s)
    )
    b *= 1.0 - 0.25 * (step(7.0, 0.0, t) + step(L - 6.0, L, t)) * (
        step(10.0, 0.0, s) + step(H - 10.0, H, s)
    )
    bead = step(1.0, 0.91, u) * step(0.813, 0.781, u)
    # Narrow indentation immediately below the crown of the molding.
    crease = 0.55 * gauss((s - H * 0.784) / 2.19) + 0.15 * gauss((s - H * 0.776) / 4.46)
    b += bead * (
        crease - 0.72 * gauss((s - H * 0.85) / 4.52) + 0.64 * step(H * 0.663, H * 0.193, s)
    )
    return p + col(dist - b) * outside(u)


def outside(u):
    k = step(0.471, 0.827, u)
    return unit(xyz(-1.0 + 0.632 * k, k + 0.233 * step(0.09, 0.57, u) * (1.0 - k), 0.0))


def wrap(m, mat, layers):
    return m.grid(mat, np.stack(layers, 1), -0.46 * X + Y, (True, False))


def build(m):
    aperture = ovalr(-0.8)
    guides = []
    for a in [0.8, 1.55, 2.35, 3.7, 5.6, 7.0, 8.52, 10.2, 12.57, 16.0, 20.1, 26.2, 33.2]:
        guides.append(
            splitline(
                rounds(L - a * 2, H - a * 2, max(0.7, 6.86 - a * 0.55), 7) + [L / 2, H / 2],
                5.0,
                True,
            )
        )
    guides.extend(
        uv(ls(151, 1, L * 0.81), H * 0.784 + d)
        for d in [-4.0, -2.2, -1.25, -0.74, 0, 0.68, 1.23, 2.35, 3.7, 5.0, 6.25]
    )
    guides.extend(ovalr(-t) for t in [1.7, 2.61, 4.43, 6.51])
    sheet(m, "red", shield, outer, [aperture], guides, 5.0, hint=-X + 0.38 * Y)
    q = shield(outer)
    s = outside(outer[:, 0] / L)
    # Gasket in the land between the guard and the bumper.
    upper = step(H - 6.1, H - 0.5, outer[:, 1]) * smoother(0.83, 0.705, outer[:, 0] / L)
    lip = step(H - 6.0, H - 0.5, outer[:, 1])
    q1 = q - s * 1.52 + Z * col(upper * 0.53)
    r = smoother(0.82, 0.68, outer[:, 0] / L) * smoother(-0.01, 0.069, outer[:, 0] / L)
    tip = q - s * 24.1 + Z * col(upper * (18.61 - 8.64 * r)) + X * col(29.44 * upper * r)
    # The top of the guard runs straight back to the foot of the bumper face.
    from lampshelf import seat

    rim = step(H - 6.1, H - 0.5, outer[:, 1])
    land = rim * smoother(1.0, 0.985, outer[:, 0] / L)
    # A little past the paint so that no gap can open along the joint.
    tip = mix(tip, seat(q) - 1.8 * s * xyz(1.0, 1.0, 0.0), land)

    # A second, darker break below the sill of the lamp. A shallow taper
    # carries the painted bridge into the convex rib on the front molding.
    def roll(v):
        return mix(q1, tip, v) - Z * col(clip(upper - land) * 1.73 * 4.0 * v * (1.0 - v))


    ring = np.stack(
        [q, q1, roll(0.05), roll(0.18), roll(0.42), roll(0.72), roll(0.91), roll(1.0)], 1
    )
    # Outermost contour traverses CCW in the molding quadrilateral.
    normal = gridnorm(ring, (True, False))
    for k, sel in [("red", lip > 0.5), ("shade", lip <= 0.5)]:
        idx = topo(*ring.shape[:2], True, False).reshape(len(q), -1, 4)
        # The narrow transition triangle follows the material of its first corner.
        f = idx[sel].reshape(-1, 4)
        outward = unit(q - shield(np.broadcast_to([L * 0.5, H * 0.5], outer.shape)))
        if np.mean(dot(outward, normal[:, 1])) < 0:
            m.raw(k, ring, -normal, f[:, ::-1])
        else:
            m.raw(k, ring, normal, f)
    gasket = 0.21 + (1.0 - lip) * (0.28 + 0.88 * step(9.0, 0.0, outer[:, 1]))
    m.tube(
        "gap", q1 - s * 1.67 - Z * col(0.71 * step(9.0, 0.0, outer[:, 1])), gasket, 9, True, axis=Y
    )
    q = shield(aperture)
    m.band("shade", q, -Y * 9.0, closed=True)
    m.tube("gap", q - 0.42 * Y, 0.82, 6, True, axis=Y)
    glass(m)


def glass(m):
    # Radius on the clear front cover. First and last rows align to the pocket.
    p = ovalr(0.22)
    c = center

    def band(k, h):
        return shield(c + (p - c) * [1 - k * 2 / ow, 1 - k * 2 / oh], h)

    wrap(
        m,
        "orange",
        [
            band(0, -5.53),
            band(0, -0.2),
            band(0.12, 0.82),
            band(0.65, 1.35),
            band(1.55, 1.6),
            band(2.53, 1.3),
            band(3.22, 0.55),
        ],
    )
    m.tube("amber", band(1.39, 1.58), 0.31, 5, True, axis=Y)
    sheet(m, "markerCover", lambda p: shield(p, 1.4), ovalr(2.19), density=3.6, hint=Y)
    # Asymmetric backing. The forward zone has diagonal retroreflector optics,
    # the slightly larger rear field diffuses the 194 bulb and is darker in daylight.
    lo, hi = c - [ow / 2 - 2.31, oh / 2 - 2.31], c + [ow / 2 - 2.31, oh / 2 - 2.31]
    t0, t1 = lo[0], hi[0]
    a0 = 0.48 * t1 + 0.52 * t0
    u, v = params(ls(43, t0, t1), ls(25, lo[1], hi[1]))
    m.grid("orange", shield(uv(u, v), -3.64), Y)
    for start, end, num, zones, material in [
        (t0, a0, 23, 19, "amberPrism"),
        (a0, t1, 20, 16, "sideBulb"),
    ]:
        t, s = params(ls(num + 1, start, end), ls(zones + 1, lo[1], hi[1]))
        # Stagger the cells, including the edges across the diagonal field.
        t = t.copy()
        t[1:-1, ::2] += (end - start) * 0.43 / num
        points = shield(uv(t, s), -2.65)
        a, b, c, d = points[:-1, :-1], points[1:, :-1], points[1:, 1:], points[:-1, 1:]
        bulge = step(t0, t1, t[:-1, :-1])
        h = 0.86 + 0.36 * bulge
        peak = a * 0.224 + b * 0.233 + c * 0.281 + d * 0.262 + col(h) * unit(Y - 0.369 * X)
        # Flat, hard normals on the prisms. Four planes meet at the tip of each cell.
        T = np.stack(
            [np.stack([left, right, peak], -2) for left, right in [(a, b), (b, c), (c, d), (d, a)]],
            -3,
        ).reshape((-1, 3, 3))
        normal = unit(cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
        mat = np.arange(len(normal)) % 4
        for j, k in [(mat == 3, "sideEdge"), (mat != 3, material)]:
            tt = T[j].reshape(-1, 3)
            m.raw(k, tt, normal[j].repeat(3, axis=0), np.arange(len(tt)).reshape(-1, 3), Y)
    m.tube("orange", shield(uv(a0, ls(23, lo[1], hi[1])), -0.94), 0.533, 6, axis=Y)
