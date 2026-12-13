"""Approximate reflective obstacles by simultaneous perspective fit in the museum aisle."""

from quick import *
from scipy.optimize import least_squares

yaw = -np.arctan(0.496)


def shape(arg):
    x, y, z, az, w, h, d, x0, y0, l, b, sub = arg
    R = rot(Z, az)
    pts = np.array(
        [[i * w / 2, j * d / 2, k * h] for k in (0, 1) for j in (-1, 1) for i in (-1, 1)]
    ) @ R.T + [x, y, z]
    pp = pts[:4].copy()
    pp[:, 2] += sub * h
    verts = np.array(
        [[i * l / 2, j * b / 2, k * z] for k in (0, 1) for j in (-1, 1) for i in (-1, 1)]
    ) @ R.T + [x0, y0, 0]
    white = pts + np.array([-1.0, 0.0, 0.0]) @ R.T
    return np.vstack([pts, pp, verts, white])


def solve():
    vals = np.array(
        [-0.919, 1.536, 0.107, 0.0, 0.64, 1.173, 0.645, -1.323, 1.569, 1.942, 0.856, 0.7]
    )
    sd = np.array([0.16, 0.16, 0.035, 0.23, 0.12, 0.18, 0.18, 0.177, 0.19, 0.39, 0.19, 0.129])
    marks = {
        90: {
            0: (44.0, 602.0),
            1: (218.0, 591.0),
            3: (234.0, 565.0),
            4: (1.0, 300.0),
            5: (191.0, 302.0),
            7: (199.0, 307.0),
            8: (16.0, 406.0),
            9: (200.0, 400.0),
            13: (295.0, 630.0),
            17: (293.0, 608.0),
            19: (308.0, 560.0),
        },
        91: {
            4: (239.0, 284.0),
            5: (318.0, 284.0),
            7: (350.0, 282.0),
            8: (243.0, 345.0),
            9: (326.0, 346.0),
            12: (82.0, 484.0),
            16: (80.0, 469.0),
            24: (118.0, 284.0),
            25: (197.0, 286.0),
            27: (222.0, 285.0),
        },
        96: {13: (87.0, 951.0), 17: (83.0, 901.0)},
    }

    def f(arg, show=False):
        q = shape(arg) @ rot(Z, yaw).T * 1000.0
        scores = [(arg - vals) / sd * 3.0]
        for i, own in marks.items():
            p = project(C[i], q[list(own)])
            diff = p - np.array(list(own.values()))
            if show:
                print(
                    i,
                    np.median(abs(diff)).round(2),
                    list(zip(own, diff.round().astype(int).tolist())),
                )
            scores.append(diff.ravel())
        return np.concatenate(scores)

    r = least_squares(f, vals, f_scale=5, loss="soft_l1")
    f(r.x, True)
    print(r.x)
    return r.x


if __name__ == "__main__":
    solve()


def pumps(s):
    # Use the visible widths and fitted corners, including the skew of the base.
    first = len(s.geom)
    s.box(-1.175, 1.175, 0.0, 0.13, -0.366, 0.366, "dark")
    s.box(-1.173, 1.173, 0.014, 0.042, -0.368, 0.37, "charcoal")

    def position(start, x, y):
        s.geom[start:] = (np.array(s.geom[start:]) @ rot(Z, 0.07769).T + [x, y, 0.0]).tolist()

    position(first, -1.503, 1.439)
    for j, c in enumerate(["blue", "white"]):
        mark = len(s.geom)
        s.box(-0.315, 0.315, 0.131, 0.168, -0.124, 0.124, "iron")
        for z, w, d, k in [
            (0.161, 0.327, 0.124, c),
            (0.978, 0.33, 0.13, "silver"),
            (1.005, 0.329, 0.126, c),
            (1.337, 0.314, 0.116, c),
        ]:
            h = 0.978 if z < 0.5 else 1.005 if z < 1.0 else 1.337 if z < 1.3 else 1.352
            s.box(-w, w, z, h, -d, d, k)
        for sign in (-1.0, 1.0):

            def face(w, z0, z1, d, k):
                y = sign * d
                s.box(-w, w, z0, z1, y - 0.002, y + 0.002, k)

            face(0.215, 0.341, 0.936, 0.128, "blueblack")
            face(0.268, 1.038, 1.304, 0.129, "silver")
            face(0.261, 1.04, 1.301, 0.133, "teal" if not j else "grey")
            for z in [1.092, 1.201]:
                face(0.235, z, z + 0.014, 0.137, "silver")
            for z in [0.509, 0.728]:
                face(0.127, z, z + 0.012, 0.135, "oxide")
            for r, d, k in [
                (0.164, 0.132, "white"),
                (0.144, 0.138, "oxide"),
                (0.136, 0.141, "blue"),
                (0.111, 0.146, "teal"),
            ]:
                s.facet(
                    k,
                    *[
                        (r * np.cos(t), sign * d, 0.638 + r * np.sin(t))
                        for t in ls(32, 0, 2 * pi, True)
                    ],
                )
            face(0.136, 0.598, 0.658, 0.15, "grey")
            face(0.095, 0.613, 0.646, 0.154, "silver")
            s.box(0.332, 0.375, 0.963, 1.193, -0.053, 0.062, "iron")
            s.box(0.37, 0.415, 1.088, 1.145, -0.04, 0.034, "charcoal")
        t = ls(34, 0, 1)
        line = np.array(
            [
                0.368 + 0.296 * np.sin(t * np.pi),
                0.026 - 0.102 * np.sin(np.pi * t),
                1.147 - 0.395 * t - 0.566 * np.sin(t * np.pi),
            ]
        ).T
        for a, b in zip(line, line[1:]):
            s.beam(a, b, 0.022, "dark")
        position(mark, -0.99055 - j * 0.99699, 1.55383 - j * 0.07761)
