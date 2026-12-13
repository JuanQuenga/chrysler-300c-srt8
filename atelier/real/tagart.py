"""Enamel and chrome deck script. All curves are in a flat 1200 by 150 drawing.
The face is machined below the chrome for S R T. The 8 is plated above the red.
"""

from forge import *
from sheet import *
from stern import tx

W = 147.98
H = 18.58
datum = np.array([524.48, 866.89, -0.0358, W, H, 3.47])


def placement():
    y, z, s, w, h, d = datum
    c = tx(y, z)
    a = unit(tx(y + 0.5, z + 0.5 * s) - tx(y - 0.5, z - 0.5 * s))
    b = tx(y, z + 0.35) - tx(y, z - 0.35)
    n = unit(cross(a, b))
    up = cross(n, a)

    def map(t, v):
        x, z = split(t)
        crown = 0.18 + 0.0319 * z - z * z * 0.00252 - x * x * 0.000086
        return flatloop(c + n * v, a, up, t) + col(crown) * n

    return map, n


def stroke(start, *segments):
    pts = [start]
    for item in segments:
        if len(item) == 2:
            pts.append(item)
        else:
            a = np.array(pts[-1])
            b, c, d = np.reshape(item, (3, 2))
            t = ls(11 if norm(d - a) > 18 else 6)[1:, None]
            v = 1.0 - t
            pts.extend(a * v**3 + 3 * b * v * v * t + 3 * c * t * t * v + d * t**3)
    q = polyline(pts)
    p = (q / [1200.0, 150.0] - 0.5) * [W, -H]
    p = splitline(p, 1.41, True)
    return p if Polygon(p).exterior.is_ccw else p[::-1]


S = stroke(
    (29, 99),
    (25, 99, 25, 95, 29, 91),
    (38, 81),
    (43, 76, 48, 74, 56, 74),
    (177, 74),
    (184, 74, 185, 70, 178, 69),
    (124, 59),
    (109, 56, 100, 50, 100, 39),
    (100, 24, 116, 11, 144, 11),
    (336, 11),
    (341, 11, 342, 14, 339, 18),
    (324, 34),
    (322, 36, 319, 37, 316, 37),
    (212, 37),
    (205, 37, 203, 40, 209, 41),
    (258, 50),
    (276, 53, 286, 61, 286, 73),
    (286, 89, 271, 99, 246, 99),
    (29, 99),
)
R = stroke(
    (298, 98),
    (293, 98, 292, 95, 296, 91),
    (368, 19),
    (375, 12, 381, 11, 391, 11),
    (545, 11),
    (578, 11, 585, 21, 567, 42),
    (551, 61, 533, 82, 497, 82),
    (488, 82),
    (480, 82, 480, 84, 484, 88),
    (518, 129),
    (522, 134, 521, 137, 516, 137),
    (474, 137),
    (461, 137, 457, 135, 451, 129),
    (405, 74),
    (399, 67, 401, 61, 410, 61),
    (459, 61),
    (479, 61, 485, 59, 498, 42),
    (501, 38, 500, 37, 494, 37),
    (426, 37),
    (417, 37, 413, 39, 408, 44),
    (361, 91),
    (356, 96, 352, 98, 343, 98),
    (298, 98),
)
T = stroke(
    (604, 11),
    (824, 11),
    (829, 11, 830, 14, 826, 18),
    (812, 33),
    (809, 36, 806, 37, 801, 37),
    (744, 37),
    (740, 37, 738, 38, 735, 41),
    (686, 92),
    (681, 97, 677, 98, 671, 98),
    (622, 98),
    (617, 98, 616, 95, 620, 91),
    (667.12, 42.4),
    (670.83, 38.77, 669.73, 37, 664.36, 37),
    (588, 37),
    (583, 37, 582, 34, 586, 30),
    (600, 15),
    (601, 14, 602, 12, 604, 11),
)
E = stroke(
    (901, 114),
    (892, 113, 891, 108, 899, 99),
    (913, 83),
    (924, 71, 926, 70, 938, 64),
    (939, 56, 944, 52, 953, 42),
    (970, 24, 983, 18, 1008, 18),
    (1052, 16, 1095, 16, 1135, 19),
    (1162, 20, 1170, 28, 1155, 44),
    (1146, 55),
    (1139, 62, 1133, 64, 1126, 65),
    (1125, 73, 1118, 81, 1105, 93),
    (1090, 107, 1080, 114, 1058, 115),
    (1023, 117, 951, 117, 901, 114),
)
E0 = stroke(
    (974, 97),
    (966, 97, 965, 93, 970, 88),
    (978, 79),
    (983, 74, 986, 73, 995, 73),
    (1048, 73),
    (1057, 73, 1061, 76, 1054, 84),
    (1049, 90),
    (1043, 96, 1041, 97, 1029, 97),
    (974, 97),
)
E1 = stroke(
    (1013, 57),
    (1003, 57, 1001, 54, 1006, 48),
    (1011, 42),
    (1015, 38, 1019, 37, 1025, 37),
    (1084, 37),
    (1091, 37, 1093, 40, 1087, 47),
    (1082, 52),
    (1079, 56, 1077, 57, 1070, 57),
    (1013, 57),
)
SILVER = stroke(
    (5, 0),
    (914, 0),
    (922.9, 0, 925.02, 4.26, 918, 11),
    (796, 147),
    (794, 149, 792, 150, 789, 150),
    (5, 150),
    (2, 150, 0, 148, 0, 145),
    (0, 5),
    (0, 2, 2, 0, 5, 0),
)
RED = stroke(
    (930, 3),
    (932, 1, 934, 0, 938, 0),
    (1194, 0),
    (1198, 0, 1200, 3, 1200, 6),
    (1200, 144),
    (1200, 148, 1198, 150, 1194, 150),
    (812, 150),
    (803.1, 150, 800.98, 145.74, 808, 139),
    (930, 3),
)


def build(m):
    draw, n = placement()

    def offset(out, z):
        # Use unit bisectors so unequal adjacent edge lengths do not distort bends.
        d = unit(np.roll(out, -1, axis=0) - out)
        v = unit(d + np.roll(d, 1, axis=0))
        t = v[:, ::-1] * [-1.0, 1.0]
        r = norm(np.roll(out, -1, axis=0) - out)
        r = np.minimum(r, np.roll(r, 1)) / norm(np.roll(d, 1, axis=0) - d).clip(min=0.001)
        r = np.minimum.reduce([np.roll(r, j) * (1.0 + 0.11 * abs(j)) for j in range(-4, 5)])
        dis = np.sign(z) * np.minimum(abs(z), r * 0.73)
        return out + col(dis) * t / col(np.maximum(0.5, dot(d, v)))

    def skin(mat, out, h, holes=()):
        p, f = tri(out, holes, density=1.93, exclusion=0.22)
        m.raw(mat, draw(p, h), surface_normal(lambda t: draw(t, h), p, 0.035), f)

    def fillet(mat, out, law):
        path = np.stack([draw(offset(out, a), b) for a, b in law], axis=1)
        m.grid(mat, path, n, (True, False))

    # Pressure-sensitive backing tape and a black edge to the casting.
    outline = rounds(W - 0.37, H - 0.15, 0.79, 7)
    fillet("gap", outline, [(0.35, -1.53), (0.04, -0.19), (0.0, 0.71), (0.27, 1.17)])
    skin("darksteel", outline, 1.16)
    fillet(
        "scriptPlate",
        SILVER,
        [
            (0.2, 0.83),
            (0.0, 1.06),
            (0.0, 2.66),
            (0.02, 2.97),
            (0.095, 3.21),
            (0.23, 3.39),
            (0.36, 3.47),
        ],
    )
    fillet(
        "srtRed",
        RED,
        [
            (0.2, 0.84),
            (0.0, 1.06),
            (0.0, 2.64),
            (0.031, 3.01),
            (0.13, 3.26),
            (0.235, 3.38),
            (0.36, 3.44),
        ],
    )
    cuts = [S, R, T]
    skin("scriptPlate", offset(SILVER, 0.36), 3.47, [offset(p, -0.177) for p in cuts])
    skin("srtRed", offset(RED, 0.36), 3.44)
    for p in cuts:
        fillet(
            "scriptPlate",
            p,
            [(-0.177, 3.47), (-0.039, 3.431), (0.061, 3.36), (0.13, 3.242), (0.137, 3.002)],
        )
        skin("srtType", offset(p, 0.137), 3.002)
    # The top numeral has its own rounded face and two open counters.
    for p, sign in ((E, 1.0), (E0, -1.0), (E1, -1.0)):
        fillet(
            "scriptPlate",
            p,
            [
                (0.1 * sign, 3.39),
                (0.0, 3.54),
                (0.0, 3.82),
                (0.04 * sign, 4.091),
                (0.12 * sign, 4.225),
                (0.295 * sign, 4.34),
                (0.46 * sign, 4.38),
            ],
        )
    skin("scriptPlate", offset(E, 0.46), 4.38, [offset(p, -0.46) for p in (E0, E1)])


if __name__ == "__main__":
    from scriptfit import macro

    m = Model()
    build(m)
    m.audit()
    macro(datum, "save" in sys.argv)
