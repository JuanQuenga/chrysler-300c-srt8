"""Cut polycarbonate covers and two distinct families of headlight optics."""

from nose import *
from sheet import *
from math import tau


def design(y, z):
    s = (y - 592.0) / 156.0
    t = (z - 697.0) / 84.0
    return np.stack([s**i * t**j for i in range(6) for j in range(5 - i // 2)], -1)


qf = head(*params(27, 21)).reshape(-1, 3)
fitX = np.linalg.lstsq(design(qf[:, 1], qf[:, 2]), qf[:, 0], rcond=None)[0]


def lensX(y, z):
    return design(y, z) @ fitX


def wrap(y, z, d):
    return xyz(lensX(y, z) + d, y, z)


def underglass(y, z, mindepth=4):
    return lensX(y, z) + mindepth


# Photo-fitted outer rings. The inner reflector is much further behind
# the cover. Off-axis parallax makes its position particularly apparent.
PROJ = (668.36, 699.44, 79.85)
MAIN = (510.57, 707.11, 72.08)


def barrel(y, z, b, h, depth):
    x = 275.11 + 0.102 * b + 0.012 * h if y > 600 else 258.89 + 0.259 * b - 0.191 * h
    return xyz(x + depth - 11.0, y + b, z + h)


def circle_path(y, z, r, t, depth):
    return barrel(y, z, r * cos(t), r * sin(t), depth)


def hoop(m, material, y, z, profile, k=96):
    a = ls(k, 0, 2 * pi, True)
    r, d = np.asarray(profile, float).T
    p = circle_path(y, z, r[None], a[:, None], d)
    m.grid(material, p, -X, (True, False))
    return p


def fitting(m, y, z, r):
    # Polished lip on the round chrome barrel, a dark reveal around its outer edge.
    hoop(
        m,
        "gunmetal",
        y,
        z,
        [(r + 1.56, 29), (r + 2.2, 15), (r + 1.4, 13.85), (r, 13.6), (r - 0.33, 17)],
    )
    hoop(
        m,
        "chrome",
        y,
        z,
        [
            (r + 1.0, 32.0),
            (r, 13.75),
            (r - 1.0, 11.0),
            (r - 2.55, 10.5),
            (r - 4.3, 11.0),
            (r - 5.2, 13.7),
            (r - 5.68, 18.3),
            (r - 6.3, 20.2),
            (r - 8.0, 26.0),
        ],
    )
    hoop(
        m,
        "reflector",
        y,
        z,
        [(r - 5.46, 17.5), (r - 6.7, 15.5), (r - 7.7, 16.75), (r - 7.8, 18.3), (r - 8.4, 24.5)],
    )


def projector(m):
    # The driver and passenger lamps use the same die with opposite handedness.
    # The outer dish slopes sharply down from a pitched, elliptical barrel
    # to the circular projector. The three spokes can be seen in the real part.
    y, z, r = PROJ
    fitting(m, y, z, r)
    center = xyz(296.25, y, z - 3.37)
    # Annular recess. Vary the curvature on the upper and lower parts of the
    # stamping, keeping the inner seat coaxial with the projector.
    a = ls(152, 0.0, tau, True)
    p = seq(ls(25), ls(9, 0.0, 0.116), ls(8, 0.802, 1.0))
    t, u = params(a, p)
    R = linear(r - 7.25, 34.2, u)
    P = circle_path(y, z, R, t, 17.6)
    q = P.copy()
    h0 = P[:, 0, 0][:, None]
    h1 = center[0] + 30.1
    f = 1.0 - (1.0 - u) ** 1.62
    q[..., 0] = linear(h0, h1, f)
    q[..., 0] += sin(pi * u) * (0.592 * cos(t * 5.0 + 0.45) - 0.75 * sin(t * 3.1) - 0.69 * sin(t))
    q[..., 0] += 0.83 * sin(2 * pi * u) * sin(t - 0.6)
    # Milled ledges at the entrance to the bowl.
    q[..., 0] += 2.04 * gauss((u - 0.064) / 0.029) - 1.1 * gauss((u - 0.089) / 0.029)
    m.grid("outerChamber", q, -X, (True, False))
    m.tube("reflector", q[:, 3, :], 0.762, 7, True, axis=X)
    # Dark backing between the tube and the lower flange is visible as
    # a thin crescent through the clear rim.
    hoop(
        m, "gunmetal", y, z, [(r + 1.4, 17.0), (r + 4.9, 20.0), (r + 8.95, 26.7), (r + 11.75, 35.0)]
    )
    # Return and sealing rings in front of the projector lens.
    hoop(
        m,
        "shadeFoil",
        y,
        z,
        [(r - 6.1, 16.2), (r - 6.16, 18.0), (r - 6.48, 19.0), (r - 6.99, 19.55), (r - 7.81, 20.13)],
    )
    m.spin(
        "chrome",
        center,
        X,
        [
            (39.0, 37.2),
            (40.7, 29.0),
            (40.55, 25.0),
            (39.3, 20.8),
            (38.7, 19.9),
            (38.5, 17.2),
            (38.51, 13.67),
            (38.1, 11.4),
            (37.65, 9.76),
            (36.8, 8.71),
            (35.39, 8.05),
            (33.85, 8.0),
            (32.98, 8.57),
            (32.4, 9.57),
            (31.82, 11.2),
            (31.4, 16.1),
        ],
        112,
        -X,
    )
    m.spin(
        "outerChamber",
        center,
        X,
        [
            (31.85, 21.0),
            (31.9, 14.0),
            (31.23, 11.3),
            (30.73, 10.39),
            (29.5, 10.1),
            (29.28, 12.0),
            (28.36, 15.7),
            (22.0, 22.4),
        ],
        98,
        -X,
    )
    m.spin(
        "reflector",
        center,
        X,
        [(33.1, 8.97), (32.65, 8.27), (32.24, 8.22), (31.77, 8.63), (31.42, 9.31), (31.37, 11.76)],
        97,
        -X,
    )
    # Shade and filament envelope visible through optical glass. A matte shield
    # at the back breaks up the reflected virtual studio image in the center.
    m.spin(
        "projectorShade",
        center,
        X,
        [(29.3, 11.5), (28.9, 21.0), (28.6, 38.4), (24.0, 46.27), (15.0, 52.0), (0.13, 56.0)],
        88,
        -X,
    )
    m.spin(
        "reflector",
        center,
        X,
        [(28.8, 11.62), (28.52, 17.0), (28.37, 21.8), (27.88, 23.1), (27.7, 21.2)],
        88,
        -X,
    )
    # The optical element is a polished plano-convex disk held by a thin
    # spun lip. A second opaque cap here would hide the actual cut-off blade.
    radius = 28.41
    radii = ls(33, 0.073, radius)
    h = 37.1 - np.sqrt(37.1**2 - radii * radii)
    face = list(zip(radii, h))
    edge = [
        (28.58, 13.65),
        (28.62, 13.96),
        (28.62, 14.16),
        (28.62, 15.57),
        (28.55, 15.81),
        (28.29, 15.95),
        (28.0, 15.97),
        (25.94, 15.97),
        (17.0, 15.97),
        (9.0, 15.97),
        (0.073, 15.97),
    ]
    m.spin("xenon", center, X, face + edge, 112)
    m.spin(
        "shadeFoil",
        center,
        X,
        [
            (28.76, 16.52),
            (27.72, 16.52),
            (27.37, 16.63),
            (27.25, 16.74),
            (27.25, 17.3),
            (28.04, 17.63),
            (28.78, 17.63),
        ],
        92,
        -X,
    )
    m.spin(
        "projectorShade",
        center,
        X,
        [(24.0, 47.0), (24.2, 33.2), (23.3, 32.21), (21.12, 33.15), (18.1, 51.0)],
        72,
        -X,
    )
    m.spin(
        "projectorPool",
        center,
        X,
        [(17.0, 50.0), (16.0, 48.0), (12.1, 46.0), (8.0, 44.0), (0.01, 43.0)],
        65,
        -X,
    )
    v = ls(33, -21.0, 21.0)
    p = center + xyz(31.2 + 0.26 * (v / 21.0) ** 2, v, -1.37 + 1.2 * step(3.0, -0.5, v))
    m.grid(
        "projectorShade",
        np.stack([p + Z * 0.89 + X * 2.2, p, p - Z * 1.28, p + X * 2.1 - Z * 2.9], 1),
        -X,
    )
    m.ball("bulbDome", center + X * 42.0 + 2.4 * Z, [3.47, 4.31, 3.14], 25, 13)
    # Cast struts have a vertical edge and a broad, tapered fillet into the bezel.
    for angle in np.radians([90.0, -39.0, 219.0]):
        e = Y * cos(angle) + Z * sin(angle)
        side = np.cross(X, e)
        s = ls(17)
        start = center + e * 35.0 + X * 11.5
        end = circle_path(y, z, r - 4.4, angle, 15.9)
        path = mix(start, end, s) + col(4 * s * (1 - s)) * X * 4.55
        width = 1.95 + 1.77 * step(0.83, 1, s) + 0.87 * step(0.2, 0, s)
        profile = [
            (-1.04, 9.7),
            (-1.0, 1.1),
            (-0.866, -0.33),
            (-0.65, -1.11),
            (0.0, -1.42),
            (0.65, -1.11),
            (0.866, -0.33),
            (1.0, 1.1),
            (1.04, 9.7),
        ]
        joint = np.stack([path + col(width * j) * side + X * h for j, h in profile], 1)
        m.grid("chrome", joint, -X)
        m.tube("reflector", path - X * 1.7, 0.427, 5, axis=X)
        for j in (-1, 1):
            m.tube("shadeFoil", path + col(width * 1.09 * j) * side + X * 0.31, 0.493, 6, axis=X)
    for j in (-1, 1):
        p = center + X * 27.0 + j * Y * 51.0 - Z * 26.0
        m.spin(
            "gunmetal",
            p,
            X,
            [(2.34, 5.0), (2.4, 0.27), (1.9, -0.45), (1.32, 0.03), (1.3, 5.1)],
            18,
            -X,
        )


def divided(m):
    # Upper indicator chamber and the larger high beam share one plated ring.
    y, z, r = MAIN
    fitting(m, y, z, r)
    R = r - 7.52
    top = 16.91
    from harbour import bottom, upper

    upper(m, y, z, R, top)
    bottom(m, y, z, R, top)
    # The lower dish has a flanged rim and a fine groove. A recessed
    # mirror catches a narrow white line under the amber cell.
    hoop(
        m,
        "chrome",
        y,
        z,
        [(r - 0.8, 11.0), (r - 1.1, 8.7), (r - 2.8, 7.9), (r - 4.2, 8.83), (r - 4.34, 11.0)],
    )
    hoop(
        m,
        "reflector",
        y,
        z,
        [(r - 5.4, 13.0), (r - 5.4, 9.2), (r - 6.1, 8.3), (r - 7.1, 9.21), (r - 7.1, 12.82)],
    )
    v = ls(58, -1.0, 1.0)
    p = y + v * np.sqrt(R**2 - top**2)
    q = barrel(y, z, p - y, top, 15.42)
    u = q.copy()
    u[:, 0] += (1 - v * v) * (315.7 - u[:, 0])
    m.grid(
        "chrome",
        np.stack(
            [
                u - Z * 1.61,
                q - Z * 1.55,
                q - X * 1.25 - Z * 1.12,
                q - X * 1.63,
                q - X * 1.2 + 1.02 * Z,
                q + 2.11 * Z,
                u + Z * 2.11,
            ],
            1,
        ),
        -X,
    )
    m.tube("reflector", q - X * 1.79, 0.55, 7, axis=X)
    m.tube("chrome", q - X * 2.61 - 2.2 * Z, 1.02, 9, axis=X)
    # The uncovered flats sit directly behind the shell. The fine
    # spreader flutes are restricted to the slanted bezel, below.
    for k in range(5):
        angle = ls(67, -pi + 0.18, -0.40)
        p = circle_path(y, z, r - 6.24 - k * 0.388, angle, 10.33 + 0.38 * k)
        m.tube("reflector", p, 0.199, 5, axis=X)
    for plane_z, rel, up in [(z + 46.96, 20.0, True), (z - 23.77, 9.0, False)]:
        pos = xyz(292.6 if up else 306.0, y, plane_z)
        m.spin(
            "steel",
            pos,
            X,
            [
                (16.0, 44.16),
                (15.4, 9.0),
                (14.9, 5.2),
                (12.0, 3.6),
                (11.0, 4.5),
                (10.6, 6.1),
                (10.6, 37.0),
            ],
            45,
            -X,
        )
        m.spin("reflector", pos, X, [(14.83, 7.0), (14.7, 4.8), (13.0, 3.83), (12.0, 4.2)], 42, -X)
        m.cylinder("golden" if up else "frost", pos + X * 7.0, -X, 8.0, rel + 5.0, 36, 1.1)
        m.ball("orange" if up else "bulbDome", pos - X * rel, [13.0, 10.0, 10.0], 26, 15)
        if not up:
            m.spin(
                "bulbGlass",
                pos,
                X,
                [
                    (11.1, 9.0),
                    (11.0, -14.0),
                    (10.0, -18.0),
                    (7.1, -20.0),
                    (4.0, -21.5),
                    (0.18, -21.9),
                ],
                36,
                -X,
            )
            m.spin(
                "chrome",
                pos,
                X,
                [
                    (9.69, -16.2),
                    (9.83, -20.0),
                    (8.96, -21.2),
                    (8.27, -21.4),
                    (7.56, -21.33),
                    (7.04, -20.0),
                ],
                40,
                -X,
            )
            m.ball("relay", pos - X * 21.0, [3.45, 6.87, 6.87], 23, 12)
        else:
            target = barrel(y, z, 0.0, plane_z - z, 17.166)
            m.spin(
                "gunmetal",
                target,
                X,
                [
                    (14.9, 22.0),
                    (14.68, 5.2),
                    (14.2, 3.1),
                    (13.56, 2.4),
                    (12.9, 2.35),
                    (10.71, 4.0),
                    (10.6, 16.0),
                ],
                48,
                -X,
            )
            m.tube("reflector", np.stack([target, target + 19.0 * Z]), 3.19, 12, axis=X)
            m.spin(
                "chrome",
                target,
                X,
                [(10.2, 13.0), (10.0, 1.0), (9.0, -2.0), (7.0, -3.0), (4.0, -5.0), (0.03, -6.0)],
                44,
                -X,
            )
            m.spin(
                "reflector", target, X, [(12.0, 19.0), (11.0, 4.0), (10.0, 2.0), (9.0, 4.0)], 44, -X
            )
            m.ball("bulbGlass", pos - 17.83 * X, [17.0, 12.1, 12.93], 32, 14)
            m.tube(
                "orange",
                np.stack([pos - 32.0 * X - 4.0 * Z, pos - 17.0 * X + 4.7 * Z]),
                2.7,
                12,
                axis=Y,
            )


def surround(m):
    from headglass import knots

    u, v = params(*knots())
    p = head(u, v)
    n = -normal(head, u, v)
    if n[73, 33, 0] > 0:
        n = -n
    m.grid("headLens", p, -X, N=n)
    m.grid("headBack", p - 2.18 * n, X, N=-n)
    # Form the lens edge and its small, repeating prismatic flutes from
    # the actual post-stamping aperture, after foreform.adjust has run.
    # Upper and lower slanted sidewalls are one continuous return. Relief
    # ribs terminate at the skirt without crossing the high-beam aperture.
    for j in range(4):
        u = ls(12)
        h = 649.6 + j * 32.8
        pp = wrap(linear(430.8 + j * 2.78, 438.4 + j * 1.91, u), h - 2.4 * u, 27.0 + 19.4 * u)
        m.tube("relay", pp, 0.492, 6, axis=Y)
    # Bevel around recessed perimeter and faceted chrome filler bridge.
    y, z = split(p[..., 1:])
    d = np.minimum(
        np.hypot(y - PROJ[0], z - PROJ[1]) - PROJ[2] - 4.2,
        np.hypot(y - MAIN[0], z - MAIN[1]) - MAIN[2] - 3.4,
    )
    h = linear(146.0, 37.0, step(-6.9, 3.48, d)) + 12.0 * step(3.0, 19.0, d)
    h += 3.2 * step(-3.0, 6.0, d) * sin(0.157 * y - 0.078 * z) + 1.97 * cos(0.118 * z + 0.034 * y)
    m.grid("opticalChassis", p + col(h) * X, -X)
    m.grid("trim", p + X * 162.0, -X)
    # Exposed lens screws
    for y, z, s in [(588.34, 766.15, 11.96)]:
        c = wrap(y, z, 16.4)
        m.spin(
            "reflector",
            c,
            X,
            [
                (s + 2.0, 30.0),
                (s + 2.0, 5.1),
                (s + 1.0, 2.0),
                (s * 0.8, 1.0),
                (s * 0.65, 2.0),
                (s * 0.45, 4.0),
            ],
            30,
            -X,
        )
        m.cylinder("gunmetal", c + X * 10.0, -X, s * 0.747, 7.0, 24, 0.79)
        m.cylinder("steel", c + X * 7.5, -X, s * 0.37, 4.88, 6, 0.21)
    from harbour import bridge

    bridge(m, wrap)


def build(m):
    with m.mirror():
        with m.group("Headlamp"):
            surround(m)
            divided(m)
            projector(m)


if __name__ == "__main__":
    from quick import read_model

    m = read_model("surround")
    build(m)
    m.audit()
    m.save(WORK / "nose.pkl")
    m.glb(WORK / "nose.glb")
