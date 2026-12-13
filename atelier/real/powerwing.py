"""Swinging capsules, fixed triangular foot, mirror saddle and glass.
A common casting is turned toward the driving seat by different angles.
All field calculations use a positive lateral coordinate.
"""

from forge import *
import wingskin as skin
from strakes import aperture, upper, lower
from sheet import subdiv, splitline
from emblem import lettering
from fascia import band
from finishes import mat

data = np.load(A / "mirror-case.npy")
shaping = np.load(A / "saddle.npz")
# Arc sections in the underside of the fixed and pivoting support.
# y, leading edge, trailing edge, bottom, upper front lip, upper rear lip
tapers = np.array(
    [
        [795.0, 1746.0, 1865.0, 997.9, 1038.0, 1058.0],
        [807.0, 1746.0, 1865.0, 999.3, 1035.0, 1053.0],
        [817.0, 1749.0, 1865.0, 1000.7, 1032.0, 1049.6],
        [826.0, 1754.0, 1866.0, 1003.7, 1029.0, 1047.0],
        [840.0, 1761.0, 1869.0, 1007.4, 1027.3, 1044.0],
        [862.0, 1773.0, 1873.0, 1011.6, 1027.5, 1040.0],
        [886.0, 1784.0, 1879.0, 1014.1, 1028.7, 1038.0],
        [906.0, 1792.0, 1884.0, 1016.5, 1030.2, 1036.4],
        [929.0, 1803.0, 1891.5, 1019.1, 1032.2, 1036.7],
        [942.0, 1812.0, 1896.0, 1020.5, 1033.2, 1037.2],
        [958.0, 1828.0, 1901.0, 1022.8, 1035.0, 1037.8],
        [969.0, 1846.0, 1905.0, 1024.0, 1036.5, 1039.3],
        [979.0, 1862.0, 1908.0, 1026.2, 1038.0, 1041.2],
        [989.0, 1886.0, 1911.0, 1028.8, 1041.0, 1044.3],
        [995.0, 1901.0, 1912.0, 1031.8, 1044.0, 1046.0],
    ]
)
form = CubicSpline(tapers[:, 0], tapers[:, 1:], bc_type="natural")
# Top of the arm, cross section, outer and lower edge radii and overlap.
cross_section = np.array(
    [
        [0.043, 0.996],
        [0.021, 0.989],
        [0.006, 0.951],
        [0.0, 0.875],
        [0.012, 0.73],
        [0.042, 0.537],
        [0.083, 0.345],
        [0.13, 0.2],
        [0.203, 0.086],
        [0.301, 0.027],
        [0.424, 0.003],
        [0.596, 0.0],
        [0.778, 0.003],
        [0.901, 0.015],
        [0.967, 0.061],
        [0.986, 0.146],
        [0.997, 0.313],
        [1.0, 0.562],
        [0.998, 0.746],
        [0.993, 0.918],
        [0.974, 0.988],
        [0.946, 1.0],
        [0.82, 1.0],
        [0.677, 1.0],
        [0.479, 1.0],
        [0.204, 1.0],
        [0.103, 1.0],
    ]
)


def tray(y, sgn, param=None, profile=cross_section):
    u, w = np.broadcast_arrays(*profile.T)
    f, r, b, h, j = np.moveaxis(form(y), -1, 0)
    shift = (5.8 + sgn * 4.3) * step(859.0, 986.0, y)
    # The machined shoulder next to the hinge is tapered, never a free lip.
    out = step(859.0, 987.0, y)
    fillet = step(824.0, 879.0, y)
    x = linear(f, r, u) + shift + 2.1 * sgn * (u - 0.5) - 6.2 * step(0.56, 0.96, u) * out
    # Rise to the shell, then turn inward and down beneath the glass pocket.
    edge = 6.32 * step(809.0, 849.0, y) - 3.9 * step(931.0, 990.0, y)
    seat = 1.0 - step(0.48, 1.0, u)
    ledge = linear(h + edge, j - 2.45, u) + 3.2 * step(0.098, 0.51, u) * seat * fillet
    pad = step(0.08, 0.441, u) * step(0.973, 0.72, u) * fillet
    high = ledge + pad * (14.3 + 12.5 * step(907.0, 838.0, y) - 4.2 * out)
    z = (
        linear(b + 5.66 * step(823.0, 929.0, y) - 1.8 * step(924.0, 991.0, y), high, w)
        + shift * 0.147
    )
    if param is not None:
        d = param
        q = np.clip((y - 814.0) / 170.0, 0.0, 1.0)
        dx = (
            (1.0 - q) ** 2 * ((1.0 - u) * d[0] + u * d[1])
            + 2.0 * q * (1.0 - q) * ((1.0 - u) * d[2] + u * d[3])
            + q * q * d[4]
        )
        low = (1.0 - q) ** 2 * d[5] + 2.0 * q * (1.0 - q) * d[6] + q * q * d[7]
        top = (1.0 - q) * (d[8] * (1.0 - u) + d[9] * u) + q * (d[10] * (1.0 - u) + d[11] * u)
        x = x + dx
        z = z + linear(low, top, w) + d[12] * (1.0 - w) * (u - 0.5) * (1.0 - q)
    # Roll the unsupported outer tip into the underside of the black case.
    z = z + (9.47 - 7.83 * w) * step(968.0, 989.0, y)
    x = x + step(967.0, 990.0, y) * linear(3.72, -1.53, u)
    # The forward corner of the joint radiuses into the sail, and the top
    # edge blends upward into the neck under the mirror.
    anchor = 1.0 - step(799.0, 846.0, y)
    x = x + anchor * (18.5 * step(0.41, 0.04, u) + 2.43 * step(0.56, 0.94, u))
    z = (
        z
        - 1.52 * anchor
        + 9.22
        * step(0.925, 0.997, w)
        * step(0.204, 0.64, u)
        * step(0.96, 0.74, u)
        * gauss((y - 834.0) / 24.0)
    )
    z = z - 2.64 * gauss((y - 821.0) / 24.0) * step(0.65, 0.97, u)
    y = y + step(850.0, 801.2, y) * np.clip(footing(x, z)[..., 1] - 802.7, -11.0, 21.0)
    return xyz(x, y, z)


def saddle(m, s):
    # The joint travels across the underside, and is a narrow crescent as
    # the assembly turns around the pad. Ends are buried inside both castings.
    y0 = 801.2
    y1 = 988.6
    stepform = shaping["k"]
    # Sample the sharp corner of the arc at near-uniform intervals in y.
    t = np.arange(len(stepform) + 1)
    knots = np.r_[stepform, stepform[0]]
    knots = np.where(knots > 972.0, 0.66 * knots + 0.34 * 974.0, knots)
    knots[0] = knots[-1] = 882.6
    knots[1:7] = [882.5, 883.0, 884.0, 890.0, 908.0, 928.0]
    knots[[23, 24, 25, 26]] = [849.0, 849.0, 867.0, 877.0]
    samples = np.concatenate(
        [
            ls(max(1, int(np.ceil(abs(a - b) / 3.45))), j, j + 1, True)
            for j, (a, b) in enumerate(zip(knots, knots[1:]))
        ]
    )
    interp = CubicSpline(t, np.vstack((cross_section, cross_section[:1])), bc_type="periodic")
    profile = interp(samples)
    k = CubicSpline(t, knots, bc_type="periodic")(samples)[None, :]
    a = linear(y0, k - 2.1, ls(47)[:, None])
    b = linear(k + 2.1, y1, ls(38)[:, None])
    y = np.concatenate(
        [a, k + np.array([-1.44, -1.0, -0.8, -0.71, 0.71, 0.8, 1.0, 1.44])[:, None], b]
    )

    # A swept surface does not change shape at the seam, only its local relief.
    def at(y, t):
        return tray(y, s, shaping["param"], interp(t))

    p = at(y, samples)
    N = unit(
        cross(
            at(y + 0.014, samples) - at(y - 0.014, samples),
            at(y, samples + 0.006) - at(y, samples - 0.006),
        )
    )
    if np.median(N[:, np.searchsorted(samples, 10.0), 2]) > 0:
        N = -N
    seam = 46
    roll = np.array([0.0, 0.06, 0.265, 0.65, 1.21, 1.21, 0.65, 0.265, 0.06, 0.0])
    p[seam : seam + 10] -= (
        N[seam : seam + 10]
        * roll[:, None, None]
        * ((0.568 - 0.446 * gauss((samples - 3.0) / 1.64))[None, :, None])
    )
    m.grid("saddle", p[: seam + 5], N[: seam + 5], (False, True))
    m.grid("seal", p[seam + 4 : seam + 6], N[seam + 4 : seam + 6], (False, True))
    m.grid("trim", p[seam + 5 :], N[seam + 5 :], (False, True))
    m.lid("trim", p[-1], Y)
    m.lid("saddle", p[0], -Y)


def footing(x, z):
    # The gasket compresses along a circumferential rail over the upper door trim.
    q = aperture(x, z)
    return q + Y * col(-3.975 + 7.42 * step(997.0, 1146.0, z))


def sail(m):
    shape = np.array(
        [
            [1714.0, 991.8],
            [1746.0, 1025.4],
            [1842.0, 1093.8],
            [1904.0, 1140.46],
            [1910.0, 1137.75],
            [1885.0, 1019.7],
            [1876.0, 997.0],
            [1805.0, 995.3],
        ]
    )
    t = splitline(subdiv(shape, True, 2), 4.65, True)
    center = np.array([1827.4, 1046.0])
    rings = []
    for shrink, d in [
        (0.982, -6.71),
        (1.001, -2.61),
        (1.004, 1.8),
        (0.997, 3.06),
        (0.977, 3.82),
        (0.954, 4.1),
        (0.92, 5.22),
    ]:
        rings.append(footing(*split((t - center) * shrink + center)) + Y * d)
    band(m, "seal", rings[:5], True)
    band(m, "saddle", rings[4:], True, Y)
    p = footing(*split(0.95 * (t - center) + center))
    x, z = split(t)

    def shell(k):
        q = footing(*split((t - center) * (0.92 * k) + center))
        return q + Y * col(5.22 + 7.92 * (1.0 - k**1.93))

    arm = np.stack([shell(k) for k in ls(16, 1.0, 0.04)], 1)
    m.grid("saddle", arm, Y, (True, False))
    m.disk("saddle", arm[:, -1], Y)
    # Black gasket reaches through the visible exterior corner of the upper trim.
    m.disk("frit", rings[0], -Y)
    # Reinforcing casting under the closed door's upper triangular cap.
    shape = np.array(
        [
            [1738.0, 996.5],
            [1831.0, 1061.5],
            [1851.0, 1064.0],
            [1861.0, 1053.0],
            [1866.0, 999.8],
            [1857.0, 997.2],
        ]
    )
    tri = splitline(subdiv(shape, True, 2), 4.2, True)
    cent = np.array([1816.0, 1027.0])
    core = [
        footing(*split((tri - cent) * f + cent)) - Y * d
        for f, d in [(1.0, 6.21), (1.0, 9.52), (0.96, 11.91), (0.902, 12.66), (0.832, 13.8)]
    ]
    band(m, "seal", core, True, -Y)
    m.disk("seal", core[-1], -Y)
    for x, z in [(1759.0, 1004.0), (1853.0, 1008.4), (1842.0, 1048.0)]:
        p = footing(x, z)
        m.cylinder("gunmetal", p - 9.0 * Y, -Y, 6.56, 7.7, 26, 0.96)
        m.cylinder("alloy", p - 15.84 * Y, -Y, 2.73, 11.64, 21, 0.65)
        m.cylinder("black", p - 26.0 * Y, -Y, 1.98, 2.31, 19, 0.74)
    m.block("black", footing(1800.0, 1011.0) - 14.1 * Y, [27.0, 10.0, 16.0], 2.04)
    m.block("paper", footing(1800.0, 1011.0) - 19.2 * Y, [16.0, 7.54, 12.0], 0.59)
    for px in [-5.0, 0.0, 5.0]:
        for pz in [-2.2, 2.2]:
            m.block(
                "matte",
                footing(1800.0, 1011.0) + X * px - 22.97 * Y + Z * pz,
                [2.9, 0.42, 2.4],
                0.11,
            )


def garnish(m):
    p = np.array(
        [
            [1660.0, 954.0],
            [1707.0, 1012.0],
            [1878.0, 1131.0],
            [1904.0, 1151.0],
            [1917.0, 1148.0],
            [1912.0, 1096.0],
            [1906.0, 972.0],
            [1897.0, 951.0],
        ]
    )
    e = splitline(subdiv(p, True, 2), 4.21, True)
    c = np.array([1838.0, 1021.0])
    skirts = []
    for f, h in [
        (1.0, 15.8),
        (0.997, 22.3),
        (0.989, 34.7),
        (0.975, 38.86),
        (0.947, 41.51),
        (0.899, 42.96),
        (0.83, 43.86),
        (0.69, 45.06),
        (0.41, 46.33),
        (0.15, 47.15),
    ]:
        x, z = split((e - c) * f + c)
        skirts.append(footing(x, z) - Y * col(h + 5.0 * step(1105.0, 957.0, z)))
    band(m, "seal", skirts[:4], True, -Y)
    band(m, "dash", skirts[3:], True, -Y)
    m.disk("dash", skirts[-1], -Y)


def contact(a):
    # Separation between the painted shell and the folding lower carrier.
    q = np.array(
        [
            [0.0, 0.085],
            [32.0, 0.084],
            [78.0, 0.089],
            [118.0, 0.108],
            [143.0, 0.165],
            [154.0, 0.294],
            [163.0, 0.494],
            [177.0, 0.712],
            [195.0, 0.84],
            [218.0, 0.873],
            [244.0, 0.914],
            [267.0, 0.929],
            [283.0, 0.887],
            [297.0, 0.798],
            [303.0, 0.611],
            [308.0, 0.336],
            [316.0, 0.213],
            [329.0, 0.103],
            [351.0, 0.088],
            [360.0, 0.085],
        ]
    )
    return PchipInterpolator(q[:, 0], q[:, 1])(np.degrees(a))


def cap(m, t, s):
    center = t[:3]
    n, d, v = skin.axes(t)
    a = ls(144, 0.0, pi * 2, True)

    def at(arc):
        return skin.surface(
            t, a[:, None] if np.ndim(arc) == 2 else a, np.arcsin(arc ** (1.0 / t[12]))
        )

    splitline = contact(a)
    # Rolled shell edge with dark seal set down under the paint
    rim = at(np.zeros_like(a))
    u0 = splitline[:, None]

    def grid(Aa, mat, hint=None):
        q = at(Aa)
        m.grid(mat, q, hint, (True, False))
        return q

    edge = np.maximum(0.036, 0.024 + 0.016 * cos(a)) * 1.0
    lower = grid(linear(edge[:, None], u0 - 0.012, ls(28)), "trim", -n)
    u = linear(u0 + 0.012, 1.0 - 0.000006, (1.0 - (1.0 - ls(47)) ** 1.7)[None, :])
    u = np.minimum(u, 0.999994)
    upper = grid(u, "red", -n)
    m.disk("red", upper[:, -1], -n)
    # Black internal return behind the aperture and actuator.
    inside = at(linear(edge[:, None] + 0.009, 0.36, ls(21)))
    m.grid("matte", inside + 0.49 * unit((center - 48.0 * n) - inside), n, (True, False))
    hull = center - n * 42.0
    b = lower[:, -1]
    c = upper[:, 0]

    def h(factor, r):
        z = at(splitline + factor)
        return z - r * unit(z - hull)

    band(m, "trim", [b, h(-0.009, 0.06), h(-0.007, 0.24), h(-0.005, 0.61)], True, -n)
    band(m, "seal", [h(-0.005, 0.61), h(0.005, 0.59)], True, -n)
    band(m, "red", [h(0.005, 0.59), h(0.007, 0.25), h(0.009, 0.071), c], True, -n)

    # Blunt rim and a second recessed gasket around the actual mirror.
    def lip(shrink, depth):
        return (
            center
            + (
                (rim - center)
                @ np.stack([n, d, v]).T
                * [1.0, 1.0 - shrink / 151.0, 1.0 - shrink / 89.0]
            )
            @ np.stack([n, d, v])
            + n * depth
        )

    band(
        m,
        "trim",
        [lower[:, 0]]
        + [
            lip(a, b)
            for a, b in [
                (0.15, -2.0),
                (0.45, -1.01),
                (1.0, -0.2),
                (1.78, 0.163),
                (2.71, 0.32),
                (4.38, 0.33),
                (6.1, 0.214),
                (6.51, -0.12),
                (6.88, -0.95),
                (7.16, -2.3),
                (7.16, -18.0),
            ]
        ],
        True,
        n,
    )
    m.disk("matte", lip(7.1, -18.0), n)

    def glass(q, h=0.0):
        y, z = split(q)
        # Two sight lines from the real car. The passenger glass is convex.
        b = (
            (y * 0.0356 - z * 0.0253) - 0.00028 * (y * y + z * z)
            if s > 0
            else y * 0.0292 - z * 0.04585
        )
        return center + col(y) * d + col(z) * v + col(-7.63 + b + h) * n

    local = ((rim - center) @ np.stack([d, v]).T) * [1.0 - 11.315 / t[4], 1.0 - 8.295 / t[5]] + [
        -2.835,
        -1.605,
    ]
    w = glass(local)
    m.tube("seal", w, 1.48, 9, True, n)
    band(m, "saddle", [w - 2.89 * n, w - 6.73 * n], True, n)
    t0 = ls(24, 1.0, 0.018)
    p = glass(local[:, None, :] * t0[None, :, None])
    m.grid("mirror", p, n, (True, False))
    m.disk("mirror", p[:, -1], n)
    if s > 0:
        # Fine passenger etching, set into the glass. Lettering uses its own contour.
        for txt, width, z in [
            ("OBJECTS IN MIRROR ARE CLOSER", 64.0, -37.72),
            ("THAN THEY APPEAR", 38.6, -41.47),
        ]:
            lettering(
                m,
                "gunmetal",
                glass,
                txt,
                width,
                2.52,
                0.12,
                0.12,
                (0.0, z),
                True,
                False,
                reduce=0.007,
            )


def build(m):
    for s in [1, -1]:
        with m.group("Power mirror" + (" RH" if s > 0 else " LH")), m.move(np.diag([1.0, s, 1.0])):
            t = skin.each(data, s)
            sail(m)
            saddle(m, s)
            cap(m, t, s)
        with m.group("Sail garnish" + (" RH" if s > 0 else " LH")), m.move(np.diag([1.0, s, 1.0])):
            garnish(m)
