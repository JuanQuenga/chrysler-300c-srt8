"""Alcoa ten-spoke 20 x 9. Local XY spans the rim, positive Z points outside."""

from forge import *
from sheet import *
from emblem import emboss, lettering, flat, S, R, T
from fascia import band
from scipy.interpolate import CubicSpline
from math import radians as rad, degrees


def polar(r, a):
    return uv(r * cos(a), r * sin(a))


def ring(r, d, a):
    return xyz(r * cos(a), r * sin(a), d)


def turn(p, a):
    return p @ np.array([[cos(a), sin(a)], [-sin(a), cos(a)]])


# The front face of the forging runs up the hub, across the spokes and into
# the polished rim. Recesses are milled through this surface, no dark decals.
# Median spoke sections from the unrolled photographs plus the machined
# rim. A small land outside the cap changes tangent at either side.
profile = fn(
    [
        [24.0, 64.3],
        [26.0, 65.75],
        [27.32, 66.63],
        [28.5, 66.96],
        [29.4, 66.84],
        [31.6, 66.24],
        [34.0, 66.46],
        [38.0, 68.3],
        [41.0, 69.01],
        [49.0, 70.17],
        [54.0, 71.4],
        [62.0, 73.6],
        [67.0, 77.5],
        [73.5, 84.8],
        [77.0, 88.6],
        [82.0, 92.8],
        [85.0, 93.08],
        [88.0, 92.96],
        [96.0, 97.7],
        [111.0, 103.5],
        [157.0, 113.5],
        [202.0, 119.9],
        [233.0, 122.2],
        [249.0, 122.65],
        [259.0, 122.6],
        [267.0, 122.05],
        [271.0, 121.53],
        [273.0, 120.86],
    ]
)


def flange(q, d=0.0):
    r = norm(q)
    p = np.arctan2(q[..., 1], q[..., 0])
    x = r * np.sin((p + 0.1 * pi) % (pi * 0.2) - 0.1 * pi)
    k = step(74, 93, r) * (1.0 - step(237, 261, r))
    scallop = 0.28 * (x / 17.4) ** 2 * k
    return xyz(q[..., 0], q[..., 1], profile(r) - scallop + d)


def relief_gap():
    # half-opening with a round inner end and a 7 mm tool runout at the rim
    R = np.array(
        [
            80.6,
            81.0,
            81.8,
            83.3,
            85.5,
            89.0,
            101,
            135,
            168,
            206,
            231,
            243.0,
            250.3,
            255.2,
            258.7,
            261.1,
            261.51,
        ]
    )
    # Width is taken perpendicular to each spoke center, not an angular fraction.
    w = np.array(
        [
            25.1,
            22.4,
            20.47,
            19.2,
            18.55,
            17.8,
            17.22,
            16.74,
            16.51,
            16.61,
            17.28,
            17.58,
            18.1,
            19.02,
            21.27,
            25.1,
            30.1,
        ]
    )
    a = 0.1 * pi - np.arcsin(w / R)
    a[0] = 0.0
    p = polar(R, a)
    # inner arc to one tangency, then toward the upper spoke
    p0 = polar(261.51, ls(17, -a[-1], a[-1]))
    loop = np.vstack([p[::-1], p[1:] * [1, -1], p0[1:-1]])
    return splitline(subdiv(loop, True, 1), 5.7, True)


def step_lathe(m):
    # front radius, return flange and the actual 508 mm bead-seat barrel
    m.spin(
        "alloy",
        [0, 0, 0],
        Z,
        [
            (269.0, profile(269.0) + 0.01),
            (270.62, 121.57),
            (271.82, 121.29),
            (272.55, 120.98),
            (272.89, 120.39),
            (272.93, 117.24),
            (271.8, 115.9),
            (268.0, 114.65),
            (258.0, 112.52),
            (255.0, 109.83),
            (254.0, 108.35),
        ],
        132,
        -1,
    )
    section = [
        (254.0, 108.35),
        (254.0, 104.0),
        (253.3, 86.0),
        (247.4, 79.0),
        (238.0, 47.0),
        (238.0, 19.0),
        (243.0, -17.0),
        (247.0, -58.0),
        (253.6, -91.0),
        (254.0, -113.7),
        (260.0, -114.7),
        (266.0, -115.0),
        (269.0, -116.7),
        (269.2, -119.3),
        (268.7, -121.0),
        (265.0, -122.0),
        (250.0, -122.0),
        (246.0, -118.0),
        (244.0, -115.0),
        (238.0, -91.0),
        (235.0, -66.0),
        (228.0, -20.0),
        (225.5, 22.0),
        (225.5, 47.0),
        (230.0, 55.0),
        (233.78, 61.0),
        (234.55, 74.2),
    ]
    m.spin("darksteel", [0, 0, 0], Z, section, 112, -1)


def rim(m, engraved):
    k = ls(160, 0, 2 * pi, True)
    edge = polar(269.0, k)
    wells = [turn(relief_gap(), a + 0.1 * pi) for a in ls(10, 0, 2 * pi, True)]
    lug_centers = polar(57.5, ls(5, 0, 2 * pi, True))
    bores = [oval(17.05, 17.05, 36) + v for v in lug_centers]
    center = oval(27.63, 27.63, 65)
    pts = [
        polar(r, ls(82, 0, 2 * pi, True))
        for r in [
            28.0,
            28.52,
            29.01,
            30.0,
            31.6,
            33.0,
            35.0,
            39.0,
            42.0,
            47.0,
            53.0,
            64.0,
            69.0,
            72.0,
            76.0,
            79.0,
            82.0,
            83.5,
            85.5,
            88.0,
            91.0,
            98.0,
            103.0,
            263.3,
            265.1,
            267.9,
        ]
    ]
    for p in wells:
        pts.extend([offset_line(p, u, True) for u in (-1.8, -4.0)])
    for p in bores:
        pts.extend([offset_line(p, u, True) for u in (-1.0, -2.0)])
    pockets = stamp(m, engraved)
    for p in pockets:
        pts.append(offset_line(p, -0.6, True))
    sheet(
        m,
        "alloy",
        flange,
        edge,
        [center] + wells + bores + pockets,
        pts,
        density=7.6,
        hint=Z,
        exclusion=0.37,
    )
    step_lathe(m)
    for i, p in enumerate(wells):
        q = flange(p)
        n = unit(np.mean(q, 0) - q)
        inner = offset_line(p, 1.91, True)
        # radiused transition into a flared, satin-finished well
        n0 = flange(offset_line(p, 0.72, True), -0.19)
        a = flange(offset_line(p, 1.35, True), -0.71)
        b = flange(inner, -2.28)
        band(m, "alloy", [q, n0, a, b], True, n + 0.37 * Z)
        side = offset_line(p, 6.14, True)
        # At the inside of the wheel the rim rises in a smooth cone.
        r = norm(side)
        k = step(219.0, 246.0, r)
        back = xyz(*split(side), linear(53.0, 74.2, step(85, 215, r))) - col(
            k * (r - 234.55)
        ) * xyz(*split(unit(side)), 0)
        throat = mix(b, back, 0.62) + 2.3 * Z
        throat -= col(step(232, 248, r) * 0.55) * xyz(*split(unit(side)), 0)
        band(m, "recess", [b, mix(b, throat, 0.13), throat, back + 2 * Z, back], True, n)
        # form a return behind each spoke, facing the brake
        v = unit(p)
        w = xyz(v[:, 0], v[:, 1], 0)
        m.band("darksteel", back, -1.4 * Z + n * (-2.3), closed=True)
    # The 5 x 115 bolt circle is cut completely through the bowl.
    for i, p in enumerate(bores):
        c = lug_centers[i]
        n = xyz(*(split(c - p)), 0)
        a = flange(p)
        b = flange(offset_line(p, 1.34, True), -1.3)
        g = xyz(*split(oval(15.3, 15.3, 36) + c), 46.0)
        band(m, "alloy", [a, flange(offset_line(p, 0.59, True), -0.21), b], True, n)
        band(m, "steel", [b, g + 5.0 * Z, g], True, n)
        m.disk("darksteel", g, Z)
        nut(m, xyz(*c, 45.6))
    m.spin(
        "steel",
        [0, 0, 0],
        Z,
        [
            (70, 53.0),
            (67.0, 33.0),
            (63.0, 25.5),
            (35.75, 25.5),
            (35.75, 42.0),
            (25.9, 48.0),
            (25.9, 63.5),
        ],
        66,
        -1,
    )
    m.spin(
        "alloy",
        [0, 0, 0],
        Z,
        [(27.93, 66.78), (27.63, 66.41), (27.25, 65.8), (26.99, 63.25), (26.99, 58.0)],
        66,
    )
    m.spin("gunmetal", [0, 0, 0], Z, [(27.25, 55.0), (27.29, 65.6), (26.7, 65.1), (24.4, 59.0)], 64)


def nut(m, p):
    # Bright steel flange, beveled hex and the rounded stainless cap.
    m.spin(
        "satin",
        p,
        Z,
        [
            (9.0, 0.0),
            (12.3, 1.9),
            (13.29, 3.15),
            (13.52, 15.9),
            (14.23, 18.2),
            (14.37, 19.87),
            (13.91, 20.47),
            (13.21, 21.1),
            (11.24, 21.78),
            (10.36, 21.82),
        ],
        32,
        Z,
    )
    m.spin("bright", p, Z, [(14.4, 19.7), (14.51, 20.16), (14.25, 20.61), (13.63, 20.96)], 30, 1)
    # Keep the bevel narrow to maintain planar flats on the six sides.
    q = subdiv(oval(12.39, 12.39, 6, phase=pi / 12), True, 0)
    a = np.roll(q, -1, 0)
    q = np.stack([q * 0.953 + a * 0.047, a * 0.953 + q * 0.047], axis=1).reshape(-1, 2)
    h = [
        flatloop(p + d * Z, X, Y, q * k)
        for d, k in [(20.98, 0.935), (21.36, 1.0), (24.34, 1.0), (25.4, 0.963), (26.22, 0.876)]
    ]
    band(m, "satin", h, True)
    m.spin(
        "bright",
        p,
        Z,
        [
            (9.49, 24.45),
            (9.86, 25.67),
            (9.62, 26.2),
            (8.9, 26.87),
            (7.83, 26.92),
            (7.24, 27.28),
            (6.2, 28.03),
            (5.1, 28.53),
            (3.4, 28.93),
            (0.1, 29.36),
        ],
        27,
        Z,
    )
    m.spin("satin", p, Z, [(8.75, 26.84), (8.36, 27.08), (7.77, 27.18), (7.2, 27.29)], 28, Z)


def center_cap(m, a):
    # The 2 1/8 inch chrome cap carries a scalloped seal, ribbon, rope
    # knurl and two short tails. Each element here is actual raised relief.
    m.spin(
        "alloy",
        [0, 0, 0],
        Z,
        [
            (26.33, 57.1),
            (26.83, 63.91),
            (26.92, 65.2),
            (26.41, 66.06),
            (25.2, 66.72),
            (22.37, 67.05),
            (21.1, 67.01),
            (20.67, 66.31),
            (19.62, 66.2),
            (18.51, 66.22),
        ],
        70,
        Z,
    )
    m.spin(
        "steel",
        [0, 0, 0],
        Z,
        [(20.93, 66.3), (20.38, 66.44), (19.75, 66.48), (17.52, 66.56), (0.0, 66.61)],
        72,
        Z,
    )
    with m.move(rot(Z, a)):
        gp = lambda a, d: flatloop([0.0, 0, d], X, Y, a)

        def rim(p, r, z, key="bright", closed=True):
            m.tube(key, gp(p, z), r, 5, closed, axis=Z)

        def stamp(p, k=0.0):
            return (np.asarray(p) - [349.0, 345.0]) * [0.126, -0.13] + [0.0, 1.59 + k]

        ribbon = stamp(
            [
                [348, 447],
                [362, 505],
                [393, 472],
                [401, 488],
                [455, 424],
                [436, 406],
                [414, 422],
                [394, 433],
            ]
        )
        emboss(m, "steel", gp, ribbon, 67.09, back=65.93)
        rim(ribbon, 0.64, 67.24)
        rim(stamp([[379, 487], [430, 426], [423, 416]]), 0.55, 67.28, "bright", False)
        t = ls(82, 0.0, 2 * pi, True)
        shell = polar(15.08 + 0.43 * cos(10 * t + 0.23), t) + [0.0, 2.06]
        emboss(m, "satin", gp, shell, 67.22, back=66.07)
        rim(shell, 0.536, 67.31)
        for r, h in [(11.72, 0.33), (10.32, 0.33), (8.95, 0.308), (7.7, 0.26)]:
            rim(polar(r, t) + [0.0, 2.5], h, 67.42)
        u = ls(59, 0.0, 2 * pi, True)
        a0 = ring(10.86, 67.61, u + 0.042) + 2.5 * Y
        b = ring(11.84, 67.61, u - 0.041) + 2.5 * Y
        for x, y in zip(a0, b):
            if abs(x[1] - 2.5) > 3.4:
                m.tube("bright", [x, y], 0.348, 4, False, axis=Z)
        for y in (8.0, -4.0):
            v = np.array([[-2.3, y + 0.17], [-2.2, y - 0.35], [2.48, y - 0.14], [2.25, y + 0.53]])
            rim(v, 0.284, 67.59, "darksteel", False)
        with m.move(rot(Z, 0.151), [0.0, 2.18, 0.0]):
            p = rounds(30.63, 7.1, 0.84, 4)
            emboss(m, "bright", gp, p, 67.85, back=67.06)
            emboss(m, "steel", gp, offset_line(p, 0.44, True), 68.07, back=67.83)
            for s in [-1.0, 1.0]:
                rim(
                    np.array([[-14.64, s * 3.52], [14.61, s * 3.52]]), 0.437, 68.18, "bright", False
                )
            lettering(
                m, "bright", gp, "CHRYSLER", 27.96, 4.79, 68.52, 68.04, italic=True, reduce=0.005
            )


def balance(m, j):
    # Adhesive balance segments on the inner barrel, inboard of the spoke.
    k = 3 if j == 7 else 6 if j == 9 else 4
    for a in np.arange(k):
        theta = (j + 0.5) * pi * 0.2 + rad(
            (-174.2 if j == 7 else 175.3) + (a - 0.5 * (k - 1)) * 2.96
        )
        with m.move(rot(Z, theta)):
            m.block("matte", [232.1, 0.0, 65.3], [1.2, 11.91, 16.8], 0.36, k=2)
            m.block("zinc", [228.7, 0.0, 65.3], [6.16, 11.3, 16.3], 0.89, k=2)


def stamp(m, j):
    # Mill the initials out of the blank. Carry a rolled edge and a darkened
    # floor in the pocket, continuous even on the crowned face of a spoke.
    a = j * 0.2 * pi
    output = []
    for letter in [S, R, T]:
        v = turn((letter - [313.0, 74.0]) * [0.142, -0.156] + [212.5, 0], a)
        p = splitline(subdiv(v[::-1], True, 1), 2.5, True)
        output.append(p)
        layers = [
            flange(offset_line(p, w, True), d)
            for w, d in [
                (0.0, 0.0),
                (0.135, -0.075),
                (0.308, -0.331),
                (0.409, -0.776),
                (0.53, -0.986),
            ]
        ]
        lateral = unit(np.mean(layers[0], 0) - layers[0])
        band(m, "bright", layers[:3], True, Z)
        band(m, "steel", layers[2:], True, Z)
        q = offset_line(p, 0.53, True)
        sheet(m, "stamp", lambda x: flange(x, -0.986), q, hint=Z)
    return output


def valve(m, a):
    p = ring(242.3, 91.6, a)
    n = unit(ring(-0.665, 1.0, a))
    m.cylinder("seal", p - 6.0 * n, n, 9.7, 9.0, 24, 1.5)
    m.cylinder("bright", p + n * 2.6, n, 8.8, 2.0, 26, 0.3)
    m.cylinder("steel", p + n * 4.1, n, 7.93, 3.6, 6, 0.4)
    m.cylinder("chrome", p + n * 4.0, n, 4.9, 7.45, 22, 0.7)
    m.cylinder("steel", p + n * 7.4, n, 5.73, 8.53, 20, 0.54)
    m.cylinder("bright", p + n * 14.82, n, 5.04, 2.02, 18, 0.65)


def foundry(m, a):
    # The stamp follows the actual ruled cone of the casting. It reads
    # towards the hub, with the wider FORGED row nearest the flange.
    def base(p, d):
        r = 247.15 - p[:, 1] * 0.522
        delta = a + p[:, 0] / r
        return ring(r, 99.90 - p[:, 1] * 0.852, delta) + xyz(-cos(delta), -sin(delta), 0.59) * d

    for name, w, h in [("ALCOA", 45.5, 5.22), ("FORGED", 52.8, -5.22)]:
        lettering(
            m, "stamp", base, name, w, 7.48, 0.328, -0.65, (0.0, h), reduce=0.0027, sides="alloy"
        )


def build(m, phase, engraved=4, angle=0.0, valve_index=0):
    with m.move(rot(Z, phase)):
        with m.group("Alcoa forging"):
            rim(m, engraved)
            a = (valve_index + 0.5) * pi * 0.2
            valve(m, a)
            foundry(m, a + 0.2 * pi)
        with m.group("Balance weights"):
            balance(m, valve_index)
        with m.group("Wheel medallion"):
            center_cap(m, angle - phase)
