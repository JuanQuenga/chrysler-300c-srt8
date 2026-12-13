"""Instrument panel, analog clock, four-spoke steering wheel and floor shifter."""

from forge import *
from sheet import *
from emblem import lettering, flat, emboss
from forging import ring, polar, rad
from contextlib import contextmanager
from chairs import interpolate


def forward(slope):
    return np.column_stack([Y, unit(Z - X * slope), unit(X + Z * slope)])


def plate(m, mat, x, y, d, w, h, k, r=2.0):
    m.block(mat, [x, y, d], [w, h, k], min(k * 0.5, r))


def oblong(m, mat, x, y, d, w, h, r, thick=3.0):
    p = np.array(
        [
            flatloop([x, y, d + k], X, Y, rounds(w - 2 * f, h - 2 * f, max(0.1, r - f), 7))
            for k, f in [(-thick, 1.0), (-1.0, 0.0), (-0.33, 0.16), (0.0, 0.94)]
        ]
    )
    m.grid(mat, p, -1, (False, True))
    m.disk(mat, p[-1], Z)
    m.disk(mat, p[0], -Z)


def pipe(m, mat, x, y, d, r, t, k=42):
    m.tube(mat, ring(r, d, ls(k, 0, pi * 2, True)) + x * X + y * Y, t, 6, True, axis=Z)


def base(m):
    y = ls(103, -765.0, 765.0)
    k = abs(y) / 770.0
    delta = 155 * k**2
    # broad dash top and steep instrument face behind the leather wheel
    q = []
    for x, z in [
        (1280, 732),
        (1347, 963),
        (1376, 983),
        (1421, 987),
        (1527, 990),
        (1622, 994),
        (1690, 994),
        (1730, 989),
        (1771, 971),
        (1802, 936),
        (1827, 882),
        (1839, 828),
        (1847, 784),
        (1853, 738),
        (1857, 687),
        (1849, 653),
        (1798, 607),
        (1678, 566),
        (1595, 543),
        (1361, 560),
    ]:
        b = step(1670, 1370, x)
        u = step(829, 957, z)
        center = step(278, 111, abs(y)) * 11
        q.append(
            xyz(x + b * delta - 45 * k * k * (1 - b) + center * u, y, z + u * (center - k * k * 34))
        )
    p = np.stack(q, axis=1)
    m.grid("dash", p, X + Z)
    for i, n in [(0, -Y), (-1, Y)]:
        m.disk("dash", p[i], n)
    # defroster grille just inside the glass, the two top vents and cowl outlets
    for j in [-1.0, 1.0]:
        with m.move(rot(Z, -0.19 * j), [1545.0, j * 445.0, 980.5]):
            m.block("matte", [0, 0, 0], [51, 297.0, 8.0], 3.0)
            for x in [-16, -7, 2, 11, 20]:
                m.block("dash", [x, 0, 5.1], [2.0, 288.0, 4.0], 0.85)
        m.cylinder("seal", [1661.0, j * 658.0, 961.0], Z, 53.0, 9.3, 40, 2.0)
        for r in range(7, 51, 5):
            pipe(m, "black", 1661.0, j * 658.0, 970.0, r, 0.72, 24)
        with m.move(forward(0.375), [1818.0, j * 662.0, 863.0]):
            vent(m, 0.0, 3.0, 82.0, 97.0, 10.0)
            if j < 0:
                plate(m, "matte", 0.0, -80.0, 3.0, 82.0, 54.0, 7.0, 3.0)
                m.cylinder("trim", [3.0, -80.0, 0.0], Z, 19.0, 23.0, 31, 2.0)
                m.cylinder("dash", [3.0, -80.0, 21.0], Z, 17.0, 8.0, 28, 1.0)
                plate(m, "dial", 2.0, -73.0, 29.0, 1.75, 9.4, 0.86)
    with m.move(forward(0.135), [1859.0, 385.0, 715.0]):
        plate(m, "dash", 0.0, 0.0, -9.0, 415.0, 145.0, 19.0, 7.0)
        oblong(m, "seam", 0.0, -1.0, 2.0, 407.0, 124.0, 8.0)
        plate(m, "dash", 0.0, 0.0, 2.0, 400.0, 118.0, 5.0, 3.0)
        plate(m, "black", -35.0, 31.0, 6.0, 105.0, 22.0, 4.0, 2.0)
        plate(m, "trim", -35.0, 34.0, 9.0, 102.0, 11.0, 6.0, 1.0)
    # long brushed silver strip
    a = ls(53, 174.0, 600.0)
    p = xyz(1847.0 - 41.0 * (a / 770.0) ** 2, a, 809.0)
    m.grid(
        "darksteel",
        np.stack(
            [p - Z * 16 + 3.0 * X, p - Z * 14 + 5.0 * X, p + 17.0 * Z + 4.0 * X, p + 18.0 * Z - X],
            1,
        ),
        X,
    )
    m.tube("satin", p + Z * 11.0 + X * 7.0, 1.45, 6)
    m.tube("chrome", p - Z * 13.0 + X * 6.0, 1.55, 6)


def vent(m, x, y, w, h, z):
    oblong(m, "steel", x, y, z, w + 5, h + 5, 4.0, 7.0)
    oblong(m, "black", x, y, z + 1, w, h, 3.0)
    plate(m, "matte", x, y, z + 1.0, w - 5.0, h - 4.0, 3.0)
    for u in ls(4, -0.35, 0.35):
        plate(m, "trim", x + w * u, y, z + 3.0, 2.4, h - 7, 3.0, 0.9)
    for v in ls(7, -0.4, 0.4):
        plate(m, "black", x, y + h * v, z + 4.4, w - 5.0, 2.3, 3.9, 1.04)
    plate(m, "steel", x, y + 2.0, z + 7.1, 17.0, 5.0, 4.0, 1.4)
    plate(m, "darksteel", x, y - h * 0.5 - 7, z + 1.0, w * 0.7, 8.0, 5.0)
    plate(m, "trim", x, y - h * 0.5 - 6, z + 3.0, 13.0, 5.0, 6.0)


def clock(m):
    for mat, k, r, h in [
        ("chrome", 11.0, 29.0, 6.0),
        ("darksteel", 16.8, 26.0, 2.6),
        ("dial", 19.2, 23.5, 0.7),
    ]:
        m.cylinder(mat, [0.0, 133.0, k], Z, r, h, 42, 0.23)
    c = np.array([0.0, 133.0, 20.2])
    for i in range(12):
        a = i * 2 * pi / 12.0
        m.tube("black", [c + ring(18.0, 0.0, a), c + ring(21.0, 0.0, a)], 0.64, 4)
    for a, w in [(-0.54, 17.0), (1.89, 11.0)]:
        m.tube("trim", [c, c + ring(w, 0.0, a)], 0.89, 5)
    pipe(m, "chrome", 0.0, 133.0, 20.0, 24.0, 1.4)
    m.cylinder("lens", [0.0, 133.0, 21.2], Z, 23.0, 0.33, 37)


def hvac(m):
    with m.move(forward(0.191), [1876.0, 0.0, 779.0]):
        oblong(m, "dash", 0.0, 0.0, 1.0, 339.0, 451.0, 45.0, 86.0)
        oblong(m, "satin", 0.0, 6.0, 6.0, 299.0, 422.0, 25.0, 11.0)
        oblong(m, "bright", 0.0, 6.0, 7.0, 291.0, 417.0, 21.0, 4.0)
        oblong(m, "satin", 0.0, 6.0, 8.0, 286.0, 414.0, 21.0)
        for sign in [-1.0, 1.0]:
            vent(m, 82.0 * sign, 134.0, 63.0, 114.0, 8.9)
        clock(m)
        plate(m, "trim", 0.0, 85.0, 11.0, 69.0, 17.0, 5.0)
        m.tube(
            "magenta",
            [[0.0, 89.0, 14.0], [-4.0, 81.0, 14.0], [4.0, 81.0, 14.0]],
            1.0,
            6,
            True,
            axis=Z,
        )
        # Navigation bezel and softkeys
        oblong(m, "black", 0.0, 2.0, 14.0, 241.0, 116.0, 5.0, 8.0)
        plate(m, "screen", 0.0, 2.0, 15.0, 167.0, 93.0, 4.0)
        for s in [-1.0, 1.0]:
            for j in range(4):
                plate(m, "trim", s * 103.0, 42.0 - j * 16.5, 16.0, 22.0, 14.0, 5.0, 1.4)
            m.cylinder("chrome", [103 * s, -39.0, 15.0], Z, 11.25, 5.5, 22, 1.0)
            m.cylinder("black", [103 * s, -39.0, 19.2], Z, 9.9, 9.5, 24, 1.0)
        # heater controls, tray and seat warmer buttons
        oblong(m, "dash", 0.0, -111.0, 13.0, 210.0, 91.0, 8.0, 8.0)
        plate(m, "trim", 0.0, -86.0, 14.0, 207.0, 18.0, 8.0)
        plate(m, "matte", 0.0, -85.0, 19.0, 145.0, 4.0, 4.0)
        for j in range(3):
            plate(m, "black", (j - 1) * 29.0, -107.0, 15.0, 26.0, 14.0, 4.0)
        for x, r, z in [
            (-87.0, 22.0, -115.0),
            (-27.0, 15.0, -132.0),
            (27.0, 15.0, -132.0),
            (87.0, 22.0, -115.0),
        ]:
            m.cylinder("trim", [x, z, 13.0], Z, r + 3, 8.0, 32, 1.0)
            m.cylinder("steel", [x, z, 20.0], Z, r * 0.808, 5.0, 32, 1.0)
            m.cylinder("black", [x, z, 24.0], Z, r * 0.762, 14.4, 24, 1.6)
            pipe(m, "satin", x, z, 26.0, r * 0.76, 0.67, 26)
            plate(m, "white", x, z + r * 0.56, 38.9, 2.22, 5.7, 1.0)
        plate(m, "matte", 0.0, -176.0, 12.0, 185.0, 34.0, 9.0, 3.0)
        plate(m, "black", 0.0, -209.0, 14.0, 250.0, 38.0, 6.0)
        for x in [-103.0, 103.0]:
            plate(m, "trim", x, -206.0, 17.0, 26.0, 26.0, 4.0)


def dial(m, x, y, r, scale):
    t = ls(60, 0, pi * 2, True)
    c = np.array([x, y, 0.0])
    v = [(r + 4.0, -7.0), (r + 4.0, 2.0), (r + 2.0, 6.0), (r + 0.75, 6.0), (r, 5.0), (r, 1.0)]
    m.spin("chrome", c, Z, v, 48, Z)
    m.cylinder("dial", c, Z, r, 0.8, 52)
    for j in range(scale * 4 + 1):
        a = rad(221.0 - 262.0 * j / (scale * 4))
        t0 = c + ring(r * 0.94, 1.21, a)
        t1 = c + ring(r * (0.882 if j % 4 else 0.814), 1.21, a)
        m.tube(
            "magenta" if j > scale * 3.42 else "black", [t0, t1], 0.84 if j % 4 == 0 else 0.44, 4
        )
        if j % 4 == 0 and r > 35:
            text = str((j // 4) * (20 if scale > 9 else 1))
            v = polar(r * 0.716, a)
            lettering(
                m, "matte", flat(c, Z, Y), text, 2.96 * len(text), 4.77, 1.29, 1.01, v, reduce=0.012
            )
    m.cylinder("gunmetal", c, Z, r * 0.12, 4.8, 17, 0.8)
    m.tube("black", [c + Z * 3.0, c + ring(r * 0.85, 3.0, rad(219))], 1.5, 5)
    m.cylinder("lens", c + 5.6 * Z, Z, r, 0.4, 38)


def cluster(m):
    # Rolled dark brow over two large and two minor dials
    v = ls(51, -1.0, 1.0)
    u = ls(21)
    y = -393.0 + v * 233.0
    a = 1074.0 - 94.0 * v * v - 24.0 * v**6
    q = xyz(1840.0 - 90.0 * v * v, y, a)
    p = xyz(1511.0 + 18.0 * v * v, y, 967.0 - 11.0 * v * v)
    fore = mixgrid(p, q, u) + Z * col(np.sin(pi * u) * col(23.0 * (1 - v * v)))
    m.grid("dash", fore, Z)
    m.band("black", q, -21.0 * Z, X)
    m.tube("dash", q - Z * 6.4, 7.4, 8, axis=Z)
    with m.move(forward(0.29), [1842.0, -393.0, 944.0]):
        oblong(m, "black", 0.0, 0.0, -39.0, 405.0, 166.0, 39.0, 12.0)
        oblong(m, "trim", 0.0, 0.0, -15.0, 358.0, 141.0, 48.0, 29.0)
        for s in [-1.0, 1.0]:
            dial(m, s * 62.0, 2.0, 52.0, 10 if s < 0 else 8)
            dial(m, s * 141.0, -26.0, 25.8, 4)
        plate(m, "lcd", 0.0, 46.0, 0.68, 48.0, 13.0, 2.0)
        plate(m, "lcd", 0.0, 0.0, 0.58, 18.0, 48.0, 2.0)


def helm(m):
    origin = np.array([2136.0, -392.0, 936.0])
    m0 = forward(0.47)
    a = m0[:, 2]
    m.cylinder("dash", origin - a * 446.0, a, 60.0, 355.0, 33, 9.0)
    m.cylinder("trim", origin - a * 114.0, a, 43.0, 91.0, 30, 8.0)
    m.tube("black", [origin - a * 155.0, origin - a * 110.0 - 177.0 * Y - 30 * Z], 9.0, 14)
    for s in [-1.0, 1.0]:
        q = origin - a * 110.0 + s * 110 * Y - 15 * Z
        m.cylinder("black", q, s * Y, 15.0, 73.0, 27, 1.9)
        m.cylinder("satin", q + s * 69 * Y, s * Y, 14.2, 3.8, 21, 0.8)
    with m.move(m0, origin):
        # Leather rim with thumb rests, alloy joins and inner raised stitching
        arc = ls(144, 0, pi * 2, True)
        r = 171.3
        h = ring(r, 0, arc)
        thick = 18.6 + 3.15 * gauss((sin(arc) - 0.34) / 0.129)
        m.tube("leather", h, thick, 17, True, axis=Z)
        m.tube("piping", ring(r - 16.1, 7.77, arc), 0.96, 5, True, axis=Z)
        for k in [rad(18), rad(162), rad(232), rad(308)]:
            m.tube("satin", ring(r, 0.0, ls(4, k - 0.013, k + 0.013)), 19.6, 15, False, axis=Z)
        # top switch bars and silver diagonals
        for s in [-1.0, 1.0]:
            with m.move(rot(Z, s * 0.04), [110.0 * s, 18.0, -0.5]):
                plate(m, "satin", 0.0, 0.0, 0.0, 123.0, 47.0, 24.0, 7.0)
                plate(m, "black", s * 3.0, 0.0, 12.0, 59.0, 31.0, 4.0, 1.0)
                for u in range(2):
                    for v in range(2):
                        plate(
                            m,
                            "trim",
                            s * 3.0 + (u - 0.5) * 29.0,
                            (v - 0.5) * 14.5,
                            15.0,
                            27.0,
                            13.0,
                            3.0,
                            1.0,
                        )
                        m.cylinder(
                            "satin",
                            [s * 2.0 + (u - 0.5) * 29.0, (v - 0.5) * 14.5, 17.0],
                            Z,
                            1.48,
                            0.65,
                            7,
                        )
            with m.move(rot(Z, -s * 0.72), [78.0 * s, -101.0, -2.0]):
                m.block("dash", [0.0, 0.0, 0.0], [117.0, 39.0, 31.0], 10.0)
                plate(m, "satin", 0.0, 0.0, 16.0, 101.0, 30.0, 4.0)
        # molded airbag crash pad and the miniature Chrysler wing
        m.spin(
            "dash",
            [0.0, -10.0, 0.0],
            Z,
            [
                (30.0, -75.0),
                (53.0, -45.0),
                (68.0, -21.0),
                (79.0, -3.0),
                (77.5, 16.0),
                (72.0, 27.0),
                (65.0, 31.0),
                (44.0, 34.0),
                (0.0, 35.0),
            ],
            56,
            Z,
        )
        pipe(m, "seam", 0.0, -9.0, 32.0, 55.0, 1.07)
        p = turnplane = np.array(
            [
                [-55.0, -5.0],
                [0.0, -6.0],
                [55.0, -5.0],
                [49.0, -8.0],
                [13.0, -12.0],
                [0.0, -16.0],
                [-13.0, -12.0],
                [-49.0, -8.0],
            ]
        )
        emboss(m, "chrome", flat([0, 0, 34.0], Z, Y), p, 2.3, back=-5.0)
        m.cylinder("gold", [0.0, -11.0, 36.0], Z, 7.7, 2.9, 24, 1.4)
        pipe(m, "chrome", 0.0, -11.0, 38.0, 8.0, 1.66, 26)
        m.tube("blue", [[-6.0, -13.0, 39.0], [6.0, -9.0, 39.0]], 1.13, 5)


def console(m):
    m.block("dash", [2320.0, 0.0, 408.0], [976.0, 272.0, 280.0], 41.0)
    m.block("trim", [2148.0, 0.0, 534.0], [568.0, 253.0, 46.0], 16.0)
    for y in [-128.0, 128.0]:
        m.block("satin", [2309.0, y, 542.0], [862.0, 13.0, 18.0], 6.0)
    m.block("satin", [2095.0, 0.0, 565.0], [342.0, 212.0, 18.0], 5.0)
    m.block("gunmetal", [2095.0, 0.0, 575.0], [304.0, 189.0, 8.0], 3.0)
    m.block("satin", [2090.0, -19.0, 578.0], [296.0, 130.0, 7.0], 2.0)
    m.block("matte", [2099.0, 72.0, 580.0], [293.0, 42.0, 6.0], 2.0)
    # gate and selector
    q = np.array(
        [
            [1988.0, -27.0, 582.0],
            [2040.0, -27.0, 582.0],
            [2040.0, -9.0, 582.0],
            [2079.0, -9.0, 582.0],
            [2079.0, 27.0, 582.0],
            [2151.0, 27.0, 582.0],
            [2151.0, -21.0, 582.0],
            [2191.0, -21.0, 582.0],
        ]
    )
    m.tube("black", q, 7.0, 8, axis=Z)
    m.cylinder("chrome", q[0], unit([0.085, 0, 1]), 8.8, 71.0, 22)
    m.ball("leather", [1997.0, -27.0, 680.0], [31.0, 29.0, 42.0], 21, 14)
    m.tube(
        "piping", [[2020.0, -27.0, 665.0], [2024.0, -27.0, 686.0], [2014.0, -27.0, 710.0]], 0.79, 5
    )
    for j, k in enumerate("PRND"):
        m.block("black", [2022.0 + 46.0 * j, -63.0, 582.5], [18.0, 12.0, 3.0], 1.0)
        lettering(
            m,
            "white",
            flat([2022.0 + 46.0 * j, -63.0, 583.7], Z, -X),
            k,
            6.0,
            7.0,
            1.0,
            0.0,
            reduce=0.012,
        )
    for y in [-53.0, 53.0]:
        c = np.array([2353.0, y, 543.0])
        m.cylinder("satin", c, Z, 51.0, 23.0, 40, 5.0)
        m.cylinder("black", c + 12 * Z, Z, 42.0, 11.7, 40)
        m.spin(
            "trim",
            c,
            Z,
            [(46.0, 17.0), (47.0, 22.0), (46.0, 25.0), (42.0, 26.0), (39.0, 25.0), (39.0, 17.0)],
            48,
        )
    m.block("black", [2622.0, 0.0, 498.0], [394.0, 275.0, 188.0], 39.0)
    m.block("leather", [2605.0, 0.0, 623.0], [384.0, 269.0, 83.0], 34.0)
    m.tube(
        "accent",
        flatloop([2605.0, 0.0, 651.0], X, Y, rounds(362.0, 244.0, 36.0, 12)),
        1.0,
        5,
        True,
        Z,
    )
    with m.move(forward(0.0), [2814.0, 0.0, 497.0]):
        for s in [-1.0, 1.0]:
            vent(m, s * 52.0, 0.0, 85.0, 79.0, 7.0)


def build(m):
    with m.group("Dashboard"):
        base(m)
    with m.group("Center stack"):
        hvac(m)
    with m.group("Instrument cluster"):
        cluster(m)
    with m.group("Steering wheel"):
        helm(m)
    with m.group("Console"):
        console(m)


if __name__ == "__main__":
    from quick import read_model

    m = read_model("seats")
    build(m)
    m.audit()
    m.save(WORK / "cockpit.pkl")
