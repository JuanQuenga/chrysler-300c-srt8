"""Dark slate seating, lumbar bolsters, head restraints and twin rear displays."""

from forge import *
from sheet import *
from emblem import flat, lettering, emboss, S, R, T, eight, E0, E1
from fascia import band


def track(m, cx, cy):
    for k in [-1.0, 1.0]:
        p = xyz(cx - 209.0, cy + 176.0 * k, 303.0)
        m.block("matte", p, [526.0, 44.0, 40.0], 5.0)
        m.block("darksteel", p + 8.0 * Z, [445.0, 37.0, 31.0], 4.0)
        for x in [-251.0, 243.0]:
            m.cylinder("steel", p + X * x + 11.0 * Z, Z, 11.0, 10.0, 6, 1.0)
    m.block("black", [cx - 196.0, cy, 346.0], [497.0, 512.0, 92.0], 42.0)
    sign = np.sign(cy)
    m.block("black", [cx - 208.0, cy + 249.0 * sign, 369.0], [458.0, 68.0, 97.0], 29.0)
    for x, z in [(-182.0, 371.0), (-277.0, 376.0)]:
        m.block("trim", [cx + x, cy + 277.0 * sign, z], [65.0, 17.0, 24.0], 8.0)
    m.cylinder("seal", [cx - 85.0, cy + 282.0 * sign, 371.0], Y * sign, 19.0, 7.0, 32, 2.0)
    m.cylinder("matte", [cx - 85.0, cy + 288.0 * sign, 371.0], Y * sign, 16.0, 8.0, 26, 2.0)


def interpolate(stations, knots):
    a = np.array(stations, float)
    return CubicSpline(a[:, 0], a[:, 1:], bc_type="natural")(knots)


def pad(m, front, lean, station, base=0.0, mat="leather", backstrip=True):
    # Parametric upholstery cut with a more convex thigh/shoulder roll at each side.
    # Section is [s, half width, core depth, bolster height, shell depth].
    t = seq(ls(41, station[0][0], station[-1][0]), np.asarray(station)[:, 0])
    w, d, b, e = split(interpolate(station, t))
    a = seq(
        ls(29, -1.0, 1.0),
        [
            0.0,
            -0.622,
            -0.608,
            -0.595,
            0.595,
            0.608,
            0.622,
            -0.71,
            0.71,
            -0.844,
            0.844,
            -0.964,
            0.964,
        ],
    )
    u = abs(a)
    edge = d * 0.61
    raise0 = gauss((u - 0.824) / 0.13)
    raise1 = gauss((u - 0.612) / 0.022)
    r = col(d) * (1.0 - 0.239 * a * a) + col(b) * raise0 - col(np.minimum(4.0, 0.165 * b)) * raise1
    r -= col(0.57 * d) * step(0.875, 1.0, u)
    p = front(col(t), col(w) * a, r)
    idx = np.flatnonzero(a == 0.608)[0]
    left = len(a) - 1 - idx

    def fabric(part, k):
        m.grid(k, part, lean)

    mid = p[:, left : idx + 1]
    if backstrip:
        j = np.searchsorted(
            t,
            station[0][0]
            + (station[-1][0] - station[0][0]) * (0.684 if abs(lean[0]) > 0.5 else 0.28),
        )
        for g, k in [
            (mid[: j + 1], "seat" if abs(lean[0]) > 0.5 else mat),
            (mid[j:], mat if abs(lean[0]) > 0.5 else "seat"),
        ]:
            fabric(g, k)
        m.tube("seam", mid[j], 1.45, 5, axis=lean)
    else:
        fabric(mid, mat)
    for piece in [p[:, : left + 1], p[:, idx:]]:
        fabric(piece, mat)
    for k in [left, idx]:
        m.tube("seam", p[:, k], 1.8, 6, axis=lean)
    for k in [0, -1]:
        m.tube("accent", p[:, k], 1.78, 6, axis=lean)
        # slim contrasting stitch next to the rolled seam
        m.tube("accent", p[:, 2 if k == 0 else -3], 0.79, 5, axis=lean)
    # Round the foam around to the rear shell and carry the same shape to the caps.
    z = ls(24, 0, pi)
    low = front(
        col(t),
        col(w) * cos(z) * (1.0 + 0.016 * sin(z)),
        col(-e) * power(sin(z), 0.68) + col(r[:, -1]) * cos(z) ** 6,
    )
    m.grid(mat, low, -lean)
    for j, n in [(0, -1), (-1, 1)]:
        loop = polyline(p[j], low[j])
        q = mix(loop, np.mean(loop, 0), 0.18)
        normal = unit(p[j].mean(0) - p[1 if j == 0 else -2].mean(0))
        q += normal * 3.15
        m.bridge(mat, loop, q, normal, True)
        m.disk(mat, q, normal)
    return p


def seat_badge(m, pos, up):
    stencil = flat(pos, unit(cross(up, Y)), up)

    def art(r):
        v = (np.asarray(r) - [430.0, 65.0]) * [0.131, -0.123]
        return subdiv(v, True, 1)

    for k in [S, R, T]:
        emboss(m, "white", stencil, art(k), 1.0, back=-2.0)
    eightpatch = np.array([[720.0, 8.0], [900.0, 8.0], [796, 121.0], [614.0, 121.0]])
    emboss(m, "magenta", stencil, art(eightpatch), 0.94, back=-1.5)
    emboss(m, "white", stencil, art(eight), 1.35, holes=[art(E0), art(E1)], back=0.75)


def head(m, x, y, top, display=True):
    # Hinged leather casing and charcoal screen, with a gently raked glass face.
    p = np.array([x, y, top - 97.0])
    with m.move(rot(Y, 0.222), p):
        t = ls(42, 0, 2 * pi, True)
        loops = []
        for h, w, dep, r in [
            (-96.0, 127.0, 68.0, 17.0),
            (-92.0, 138.0, 81.0, 16.0),
            (-82.0, 145.0, 92.0, 14.0),
            (-68.0, 148.0, 95.0, 11.0),
            (-14.0, 148.0, 94.0, 1.0),
            (39.0, 147.0, 88.0, -6.0),
            (68.0, 140.0, 79.0, -12.0),
            (83.0, 132.0, 71.0, -13.0),
            (92.0, 120.0, 62.0, -12.0),
            (96.0, 97.0, 44.0, -11.0),
            (97.0, 76.0, 20.0, -11.0),
        ]:
            loops.append(xyz(power(cos(t), 0.49) * dep + r, power(sin(t), 0.49) * w, h))
        m.grid("leather", np.stack(loops, 0), -1, (False, True))
        m.disk("leather", loops[0], -Z)
        m.disk("leather", loops[-1], Z)
        for j in [4, 17, 25, 38]:
            m.tube("accent", np.array(loops)[:, j], 1.05, 6)
        if display:
            with m.move(rot(Y, -0.26), [94.0, 0.0, -6.0]):
                for mat, x_, w, h, r in [
                    ("leather", -7.0, 263.0, 171.0, 18.0),
                    ("seal", 3.0, 242.0, 151.0, 13.0),
                    ("steel", 6.2, 231.0, 141.0, 10.0),
                    ("trim", 7.6, 213.0, 128.0, 7.0),
                    ("screen", 8.28, 192.0, 106.0, 4.0),
                ]:
                    m.block(
                        mat,
                        [x_, 0, 2.31],
                        [w, h, 24.0 if x_ < 0 else 4.9],
                        r if x_ < 0 else 2.0,
                        X,
                        Z,
                    )
                m.block("trim", [10.5, 0.0, -63.0], [135.0, 18.0, 5.0], 2.0, X, Z)
                for j in range(6):
                    m.block("satin", [13.36, -44.0 + j * 17.0, -63.0], [11.0, 4.0, 1.9], 0.66, X, Z)
                m.cylinder("black", [12.0, 59.0, -63.0], X, 5.0, 1.48, 18, 0.6)
    for s in [-1.0, 1.0]:
        m.cylinder("steel", [x - 31.0, y + s * 74.0, top - 266.0], Z, 6.67, 93.0, 21, 0.85)
        m.cylinder("seal", [x - 31.0, y + s * 74.0, top - 224.0], Z, 12.8, 14.0, 23, 1.87)


def frontseat(m, sign):
    driver = sign < 0
    y = 392.0 * sign
    x = 2533.0 if driver else 2654.0
    z = 480.0 if driver else 511.0
    top = 1243.0 if driver else 1276.0
    label = "Driver" if driver else "Passenger"
    with m.group(label + " bucket"):
        track(m, x, y)

        def cushion(t, w, d):
            return xyz(x + t, y + w, z + d - 0.081 * (t + 301.0))

        bottom = [
            [-504, 185, -21, 6, 59],
            [-495, 226, 10, 9, 62],
            [-461, 261, 32, 19, 78],
            [-381, 269, 40, 44, 88],
            [-317, 266, 37, 64, 89],
            [-212, 261, 32, 74, 90],
            [-119, 263, 28, 52, 88],
            [-39, 254, 30, 43, 77],
            [-19, 244, 12, 16, 59],
        ]
        p = pad(m, cushion, Z, bottom)

        def back(t, w, d):
            return xyz(x + t * 0.362 - d, y + w, z + t)

        spine = [
            [0, 205, 47, 49, 55],
            [35.0, 241.0, 56.0, 72.0, 61.0],
            [117, 277, 76, 114, 66],
            [201, 276, 78, 139, 73],
            [289, 273, 72, 142, 76],
            [361, 274, 62, 117, 85],
            [430, 281, 58, 74, 83],
            [493, 272, 62, 53, 79],
            [522, 248, 54, 37, 76],
            [535, 214, 43, 21, 63],
            [542, 172, 27, 9, 52],
            [546, 105, 13, 3, 35],
        ]
        backface = pad(m, back, -X + 0.38 * Z, spine)
        seat_badge(m, back(452, 0, 62.6), unit([0.34, 0, 1.0]))
        # back-pocket seam and seatbelt latch
        line = np.array(
            [
                [x + 143.0, y - 182.0, z + 225],
                [x + 154.0, y - 120.0, z + 234],
                [x + 169.0, y, z + 231],
                [x + 154.0, y + 120.0, z + 234],
                [x + 143.0, y + 182.0, z + 225],
            ]
        )
        m.tube("seam", sample(line, 33), 3.5, 7, axis=Z)
        p = np.array([x - 105.0, y - sign * 255.0, 501.0])
        m.block("matte", p, [41.0, 35.0, 92.0], 9.0)
        m.block("magenta", p + Z * 46.0, [32.0, 26.0, 7.0], 3.0)
    with m.group(label + " head restraint"):
        head(m, x + 218.0, y, top)


def bench(m):
    # Split rear cushion, side bolsters and a fold-down center armrest.
    with m.group("Rear bench"):
        m.block("leather", [3348.0, 0.0, 424.0], [493.0, 1392.0, 146.0], 55.0)
        m.block("leather", [3715.0, 0.0, 766.0], [110.0, 1069.0, 508.0], 54.0)

        def center(t, w, d):
            return xyz(3564.0 + 0.40 * t - d, w, 516 + t)

        pad(
            m,
            center,
            -X + 0.4 * Z,
            [
                [0, 155, 49, 15, 89],
                [200, 154, 64, 11, 71],
                [446, 155, 55, 6, 67],
                [492, 137, 18, 9, 49],
            ],
            backstrip=False,
        )
        m.tube(
            "accent",
            flatloop([3595, 0, 754], Y, unit([0.39, 0, 1]), rounds(295.0, 406.0, 38.0, 14)),
            1.5,
            6,
            True,
            axis=X,
        )
        with m.mirror(False):

            def cushion(t, w, d):
                return xyz(3576 + t, 422.0 + w, 506 + d - 0.086 * t)

            pad(
                m,
                cushion,
                Z,
                [
                    [-502.0, 199.0, -9.0, 0.0, 71.0],
                    [-487.0, 248.0, 22.0, 10.0, 76.0],
                    [-438.0, 262.0, 40.0, 20.0, 70.0],
                    [-365.0, 266.0, 32.0, 26.0, 65.0],
                    [-160.0, 271.0, 24.0, 34.0, 64.0],
                    [-38.0, 252.0, -1.0, 29.0, 77.0],
                ],
            )

            def rear(t, w, d):
                return xyz(3576.0 + 0.403 * t - d, 414 + w, 514.0 + t)

            pad(
                m,
                rear,
                -X + 0.37 * Z,
                [
                    [0.0, 246.0, 57.0, 27.0, 69.0],
                    [92.0, 264.0, 64.0, 51.0, 78.0],
                    [274.0, 270.0, 64.0, 65.0, 81.0],
                    [417.0, 258.0, 61.0, 51.0, 91.0],
                    [481.0, 247.0, 54.0, 24.0, 77.0],
                    [521.0, 205.0, 21.0, 12.0, 44.0],
                ],
            )
            m.block("black", [3503.0, 169.0, 536.0], [52.0, 31.0, 42.0], 7.0)
            m.block("magenta", [3494.0, 169.0, 558.0], [33.0, 23.0, 5.0], 2.0)
    with m.group("Rear head restraints"):
        with m.mirror(False):
            with m.move(rot(Y, 0.29), [3754.0, 447.0, 1101.0]):
                m.block("leather", [0, 0, 0], [161.0, 302.0, 171.0], 65.0)
                m.tube(
                    "accent",
                    flatloop([3.0, 0.0, 0], Y, Z, rounds(302.0, 171.0, 52.0, 9)),
                    1.41,
                    6,
                    True,
                    axis=X,
                )
            for s in [-1, 1]:
                m.cylinder("chrome", [3752.0, 450.0 + s * 74.0, 993.0], Z, 6.0, 91.0, 18)
        m.block("leather", [3785.0, 0.0, 1024.0], [164.0, 288.0, 106.0], 39.0)


def build(m):
    for sign in [-1, 1]:
        frontseat(m, sign)
    bench(m)


if __name__ == "__main__":
    m = Model()
    build(m)
    m.audit()
    m.save(WORK / "seats.pkl")
