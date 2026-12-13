"""Swept airfoil badge, border extrusion and the molded diamond lattice."""

from forge import *
import grilleshoe
from nose import grille, G0k
from sheet import *
from shapely.geometry import Polygon, LineString
from fascia import band
from weavespec import val, camber, wave, die


def housing_x(y, z):
    h = z - 425
    return 29.15 + 0.052 * h + 0.000225 * h * h + 0.000188 * y * y


def radiator_position(y, z, offset=0):
    return xyz(housing_x(y, z) + offset, y, z)


def trim(v):
    q = grille(v)
    tangent = grille(v, 1) + Z * col(16.2 * v / (0.040**2) * np.exp(-((v / 0.040) ** 2)))
    n = unit(xyz(0, tangent[..., 2], -tangent[..., 1]))
    # top bar widens into the wing plinth
    w = (
        18.65
        + 16.99 * step(0.367, 0.302, v)
        + 9.46 * step(0.325, 0.027, v)
        + 33.4 * step(0.086, 0, v)
        + 8.41 * np.exp(-((v / 0.041) ** 2))
        - 4.21 * np.exp(-((v / 0.029) ** 2))
    )
    return q, n, w + grilleshoe.shifts(v)[..., 2]


def surround(m):
    a = seq(ls(223), ls(33, 0.0, 0.113))
    q, n, w = trim(a)
    crossline = [
        (0, 6.5),
        (0.006, 2.4),
        (0.036, 0.6),
        (0.12, -2.6),
        (0.25, -4.7),
        (0.40, -5.89),
        (0.59, -6.05),
        (0.78, -5.15),
        (0.92, -3.5),
        (0.986, -1.4),
        (1.0, 1.1),
        (1.01, 9.8),
        (1.012, 15.0),
    ]
    bead = q + n * col(w)
    diff = (lattice_x(bead[:, 1], bead[:, 2]) - 5.05 - bead[:, 0]).clip(-27.0, 6.0)
    diff -= step(1.0, 0.5, a) * 1.3
    (
        x,
        h,
        dw,
        _,
    ) = split(grilleshoe.shifts(a))
    original = bead - col(dw + h) * n - col(x) * X
    d0 = (lattice_x(*split(original[:, 1:])) - 5.05 - original[:, 0]).clip(-27.0, 6.0) - step(
        1.0, 0.5, a
    ) * 1.3
    diff = grilleshoe.fold(a, diff, d0)
    cap = step(0.766, 0.925, a)
    p = np.array(
        [
            q
            + n * col(w * k)
            + (a0 * (1.0 - 0.269 * col(cap) if a0 < 0 else 1.0) + col(diff) * step(0.02, 0.96, k))
            * X
            for k, a0 in crossline
        ]
    ).swapaxes(0, 1)
    c = m.grid("surround", p, -X)
    c.n[: len(crossline), 1] = 0.0
    c.n[-len(crossline) :, 1] = 0.0
    c.n = unit(c.n)
    edge = q + n * col(w)
    inner = edge + X * col(15.0 + diff)
    inner0 = edge + X * col(42.0 + diff)
    inner1 = radiator_position(edge[:, 1], edge[:, 2], 95.0)
    m.grid("trim", np.stack([inner, inner0, inner1], 1), n)
    m.tube("seal", q + 0.1 * X, 1.9, 7, axis=X)
    return edge


def lattice_x(y, z):
    # From the spatial frequency of the two diagonals over nine calibrated
    # views, then checked at the grazing, unobscured silhouette in photo 02.
    h = (z - 600.0) / 140.0
    s = (y / 286.0) ** 2
    x = 18.01 + 23.46 * h + 20.08 * h * h + 36.97 * s - 1.58 * s * h
    # Roll the lattice into its socket at the upper and lower beads.
    x += 7.1 * step(683.0, 727.0, z) * step(176.0, 22.0, abs(y))
    x += 9.84 * step(503.0, 428.0, z) * step(259.0, 58.0, abs(y))
    return x


def lattice(m, edge, pitch=32.018):
    pitch = val("WEB_PITCH", pitch)
    other = edge[::-1] * [1, -1, 1]
    shape = Polygon(np.concatenate([edge, other[1:-1]])[:, 1:]).buffer(0.97)
    # This is one molded part. Each diagonal has a polished leading round,
    # a straight drafted flank and a scalloped front face at the junctions.
    # A real part viewed from the top reveals the depth of these flanks.
    z0 = val("WEB_ZERO", 621.263)
    pz = val("WEB_RISE", 32.005)
    for sign in [-1.0, 1.0]:
        slope = sign * pz / pitch
        along = unit(Y + slope * Z)
        side = unit(cross(X, along))
        for j in range(-19, 20):
            center = val("WEB_LATERAL", 1.18)
            zline = z0 + pz * j - center * slope
            line = LineString([(-510, zline - 510 * slope), (510, zline + 510 * slope)])
            seg = shape.intersection(line)
            if seg.length < 1.0:
                continue
            if seg.geom_type != "LineString":
                seg = max(seg.geoms, key=lambda g: g.length)
            (u, v), (x, z) = seg.coords[0], seg.coords[-1]
            # Terms alternate at *every* intersection, independently of row.
            period = pitch / val("WEB_STEPS", 16)
            y = seq(
                [u, x],
                np.arange(np.ceil((u - center) / period), np.floor((x - center) / period) + 1)
                * period
                + center,
            )
            y = y[np.r_[True, np.diff(y) > 0.08]]
            if len(y) < 2:
                continue
            h = zline + y * slope
            t = np.cos((y - center) * (2 * pi / pitch)) * sign
            h = h + val("WEB_BOW", 0.595) * (y / 285.0) ** 2
            deviation, twist = die(y, h, sign)
            front = lattice_x(y, h) + deviation
            depth = wave(t) * twist
            p = xyz(front, y, h)
            prof = np.array(
                [
                    [-1.39, 1.62],
                    [-1.31, 0.785],
                    [-1.09, 0.341],
                    [-0.65, 0.073],
                    [0, -0.08],
                    [0.65, 0.073],
                    [1.09, 0.341],
                    [1.31, 0.785],
                    [1.39, 1.62],
                ]
            )
            prof[:, 1] *= val("WEB_ROLL", 0.769)
            prof[:, 0] *= val("WEB_GAUGE", 0.924)
            leading = (p + col(depth) * X)[:, None] + (
                prof[:, 0, None] * side + prof[:, 1, None] * X
            )[None]
            m.grid("blackwire", leading, -X)
            core = val("WEB_CORE", 10.93)
            draftwidth = val("WEB_EXIT", 1.593)
            for s in [-1.0, 1.0]:
                hem = leading[:, 0 if s < 0 else -1]
                draft = p + (draftwidth - 0.035) * s * side + (core - 0.71) * X
                inner = p + draftwidth * s * side + core * X
                m.grid(
                    "weave",
                    np.stack([hem, mix(hem, draft, 0.15) - s * 0.048 * side, draft, inner], axis=1),
                    side * s,
                )
            m.grid(
                "grille",
                np.stack([p - draftwidth * side + core * X, p + draftwidth * side + core * X], 1),
                X,
            )
    # Ray clearance through the open diamonds continues into the two cooling cores.
    p = polyline(edge, other)
    q = radiator_position(p[:, 1], p[:, 2], 95.0)
    from exchanger import install

    install(m, p, q)


def seal(m, pos, n, f=1.0):
    # Trace of the factory seal, with the inset at its measured 70 × 47 mm.
    # All the fields, border, medallion, two tails, cord and type are solids.
    from emblem import lettering, emboss

    def stamp(q, d):
        t = ((q[:, 0] / 34.8) ** 2 + (q[:, 1] / 23.36) ** 2).clip(0.0, 1.0)
        return pos(q[:, 0] * f, q[:, 1] * f, (d + 0.407 * (1.0 - t)) * f)

    def oval_rim(mat, sections):
        a = ls(144, 0.0, 2 * pi, True)
        s = np.stack([pos(x * cos(a) * f, y * sin(a) * f, h * f) for x, y, h in sections], 1)
        m.grid(mat, s, n, (True, False))

    oval_rim(
        "chrome",
        [
            (52.0, 34.1, -10.0),
            (53.6, 35.1, -4.5),
            (51.7, 34.1, 0.4),
            (49.0, 33.35, 2.7),
            (46.3, 32.4, 4.83),
            (43.0, 30.85, 5.85),
            (40.6, 29.66, 6.24),
            (37.92, 27.54, 6.01),
            (36.28, 26.3, 5.64),
            (35.7, 24.7, 4.73),
            (35.69, 23.71, 2.9),
        ],
    )
    oval_rim(
        "gunmetal",
        [(36.0, 24.27, 3.3), (35.56, 24.08, 4.78), (35.04, 23.57, 4.98), (34.55, 23.36, 3.44)],
    )
    oval_rim(
        "onyx",
        [
            (35.39, 23.67, 3.29),
            (34.98, 23.49, 4.74),
            (34.27, 23.12, 5.12),
            (33.09, 22.43, 5.4),
            (29.7, 19.97, 5.49),
            (19.0, 12.0, 5.52),
            (0.1, 0.08, 5.52),
        ],
    )
    # Two individual dark crescents are apertures through one polished gold field.
    outer = oval(32.06, 20.54, 135)
    center = oval(18.99, 18.68, 124)
    cuts = [center]
    for sgn in [-1.0, 1.0]:
        t = ls(64, -0.871, 0.871)
        c = uv(29.86 * cos(t), 18.92 * sin(t))
        d = uv(22.1 * cos(t / 0.871 * 0.743), 21.34 * sin(t / 0.871 * 0.743))
        c[:, 0] -= 0.21
        cuts.append(polyline(c, d[::-1]) * [sgn, 1.0])
    emboss(m, "gilt", stamp, outer, 5.79, back=5.42, holes=cuts, sides="bronze")
    for arc0 in (outer, *cuts):
        m.tube("gilt", stamp(arc0, 5.812), 0.113 * f, 5, True, axis=n)
    tail = np.array(
        [[7.22, -8.9], [12.55, -5.12], [15.11, -6.83], [13.21, -15.96], [10.35, -14.15]]
    )
    for k, l in enumerate([tail, tail + [-2.67, -3.03]]):
        d = 5.846 + k * 0.232
        emboss(m, "gilt", stamp, l, d, back=5.46, sides="bronze")
        emboss(m, "badgeBlue", stamp, mix(l, l.mean(0), 0.249), d + 0.06, back=d - 0.091)
    # Scallops and the raised twisted-rope border catch light independently.
    t = ls(136, 0.0, 2 * pi, True)
    a = 14.54 + 0.306 * cos(t * 8 + 1.11) + 0.29 * sin(t * 6 - 0.19) - 0.11 * cos(t * 11)
    ring = uv(a * cos(t), a * sin(t) * 0.944)
    emboss(m, "bronze", stamp, ring, 6.11, back=5.54, sides="gunmetal")
    emboss(m, "pebbled", stamp, ring * 0.922, 6.32, back=6.07, sides="bronze")
    for size, depth, r in [(1.0, 6.04, 0.134), (0.936, 6.29, 0.337)]:
        m.tube("gilt", stamp(ring * size, depth), f * r, 7, True, n)
    for mat, r, w in [
        ("bronze", 11.15, 0.179),
        ("gilt", 9.07, 0.187),
        ("bronze", 8.62, 0.19),
        ("gilt", 8.25, 0.21),
        ("gilt", 7.45, 0.194),
    ]:
        m.tube(mat, stamp(oval(r, r, 124), 6.415), w * f, 7, True, n)
    for i in range(69):
        a = 2 * pi * i / 69
        t = ls(4)
        v = uv(9.49 + 1.53 * t, -0.64 + t * 1.53 + 0.06 * sin(t * pi))
        cord = stamp(v @ np.array([[cos(a), sin(a)], [-sin(a), cos(a)]]), 6.49)
        m.tube("gilt", cord, (0.375 + 0.069 * sin(pi * t)) * f, 5, False, n)
    for r, k in [(11.82, 92), (12.55, 83)]:
        t = ls(k, 0, 2 * pi, True)
        a = stamp(uv(r * cos(t), r * sin(t)), 6.32)
        tangent = unit(cross(Z, n))
        up = unit(cross(n, tangent))
        b = np.stack(
            [
                a + e * d
                for e, d in [
                    (tangent, 0.186 * f),
                    (up, 0.276 * f),
                    (-tangent, 0.186 * f),
                    (-up, 0.276 * f),
                ]
            ],
            1,
        )
        # Low raised facets in the stippled inner band
        v = np.concatenate([b, a[:, None] + 0.247 * f * n], axis=1).reshape(-1, 3)
        tri0 = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        faces = (tri0[None] + 5 * np.arange(k)[:, None, None]).reshape(-1, 3)
        m.raw(
            "gilt",
            v,
            unit(np.concatenate([b - a[:, None] + 0.7 * f * n, np.tile(n, (k, 1, 1))], 1)),
            faces,
            n,
        )
    emboss(m, "wax", stamp, oval(7.43, 7.43, 93), 6.498, back=6.25)
    chip = np.array(
        [[-5.07, 1.58], [-0.81, 5.37], [-0.19, 4.78], [2.91, 6.05], [0.031, 3.86], [-0.91, 4.22]]
    )
    for sg in (-1, 1):
        emboss(m, "gilt", stamp, chip * sg, 6.695, back=6.42)
    a = 0.503

    def ribbon(pts, d):
        return stamp(pts @ np.array([[cos(a), sin(a)], [-sin(a), cos(a)]]), d)

    emboss(m, "gilt", ribbon, rounds(27.86, 7.43, 1.417, 7), 7.04, back=6.19, sides="bronze")
    emboss(m, "badgeBlue", ribbon, rounds(26.39, 5.967, 1.11, 7), 7.085, back=6.94)
    lettering(m, "gilt", ribbon, "CHRYSLER", 23.82, 4.66, 7.286, 6.995, italic=True, reduce=0.004)
    # Rounded eye over the cast metal and cloisonne. A distinct polymer shell
    # preserves sharp metal lettering underneath the broad cover reflection.
    vals = [(35.08, 23.48, 4.79), (35.05, 23.44, 5.15), (34.65, 23.17, 5.72)]
    for q in np.r_[0.977, 0.95, np.linspace(0.917, 0.008, 23)]:
        vals.append((q * 34.7, q * 23.18, 6.12 + val("SEAL_DOME", 2.84) * (1.0 - q * q) ** 0.766))
    oval_rim("enamelGlaze", vals)


def wing(m, center, normal, up=Z, rear=False, letter=True):
    # Three continuous blades with scalloped ends, stamped on an oval center.
    p = np.array(center, float)
    n = unit(np.asarray(normal, float))
    z = unit(up - n * dot(n, up))
    a = unit(cross(z, n))
    scale = 0.793 if rear else 1.0
    xy0 = 246.25 if rear else 287.6

    def pos(u, v, h):
        return p + col(u) * a + col(v) * z + col(h) * n

    seal(m, pos, n, scale)
    for sign in [-1.0, 1.0]:
        for layer in range(3):
            span = xy0 * [1.0, 0.747, 0.464][layer]
            low = [34.9, 43.5, 36.8][layer] * scale
            r = low + (span - low) * (0.5 - 0.5 * cos(ls(66, 0.0, pi)))
            t = r / xy0
            f = step(span - 43.0, span, r)
            inner = step(83.0 * scale, low, r)
            # near level top rails. The outer corners taper sharply upwards into the tip
            upper = (
                (22.55 - layer * 14.43) * scale
                + (1.5 if rear else -0.6) * t
                - 4.65 * (t * t if not rear else -t * t)
            )
            upper += inner * [5.42, 1.0, -1.4][layer] * scale
            h = (15.6 - layer * 0.39) * scale * (1.0 - f * 0.66) - f * f * 3.23
            y = -(13.9 if rear else 34.2) * t * t + (0.7 + layer * 0.19) * scale
            prof = [
                (-0.045, -8.0),
                (-0.029, -1.3),
                (0.001, 1.78),
                (0.11, 3.86),
                (0.23, 4.2),
                (0.50, 2.9),
                (0.77, 1.54),
                (0.941, 1.73),
                (1.0, 0.7),
                (1.08, -1.6),
                (1.12, -8.6),
            ]
            q = np.stack(
                [pos(sign * r, upper - h * k, y + v * scale * (1 - 0.63 * f)) for k, v in prof],
                axis=1,
            )
            m.grid("chrome", q, n)
            for i in [0, -1]:
                m.disk("satin", q[i], sign * a * (1 if i < 0 else -1))
            m.tube("gunmetal", q[:, 9, :] + n * 0.6, 0.55 * scale, 6, axis=n)
            if not rear:
                # return into the underlying stamped chrome grille
                m.band("satin", q[:, -1], -n * 16.0)


def build(m):
    with m.group("Mesh grille"):
        with m.mirror(False):
            outline = surround(m)
        lattice(m, outline)
    with m.group("Hood badge"):
        wing(m, [61.1, 0.0, 769.92], [-1.0, 0.0, 0.22])


if __name__ == "__main__":
    from quick import read_model

    m = read_model("chin")
    build(m)
    m.audit()
    m.save(WORK / "surround.pkl")
