"""Chrome side spears, HEMI plaques, twin door pulls and pivoting mirrors."""

from forge import *
from sheet import *
from sides import crown, side, sn
from strakes import strip, aperture, lower
from emblem import lettering, flat, emboss
from fascia import band
from draft import issue


# Front and rear moldings are separate extrusions. Their mounting lines are
# traced individually on the two real doors in railfit and shield_pose.
def badge_x(s):
    return 1695.35 if s < 0 else 1689.76


def belt(x, s):
    x = np.asarray(x)
    z = strip(x)[..., 2]
    u = step(1740.0, 3270.0, x)
    rise = 7.54 + 1.10 * u if s < 0 else -0.16 + 5.73 * u
    h = z + rise
    return side(x, h, False)


def spear(m, lo, hi, sgn):
    center = badge_x(sgn)
    u = seq(
        ls(110, lo, hi),
        lo + np.array([0.82, 1.5, 2.8, 4.8, 6.2, 8.0, 12.0, 18.0]),
        hi - np.array([0.82, 1.5, 2.8, 4.8, 6.2, 8.0, 12.0, 18.0]),
        center + np.r_[ls(19, -38.0, -28.0), ls(16, -27.0, 27.0), ls(19, 28.0, 38.0)]
        if lo < 1550
        else [],
    )
    p = belt(u, sgn)
    a = np.minimum(u - lo, hi - u)
    cap = step(11.0, 0.0, a)
    lip = step(5.0, 0.0, a)
    pocket = step(33.37, 30.85, abs(u - center))

    def section(K, skin=False):
        k = np.array(K)
        v, w = k[:, 0], k[:, 1]
        dy = w - cap[:, None] * 5.52 - lip[:, None] * 2.35
        h = col(1.0 - 0.080 * cap - 0.419 * lip) * v + col(lip * 1.49)
        x = u[:, None] + np.zeros_like(h)
        if skin:
            dy -= col(11.35 * pocket)
            x += col(step(lo + 42.0, lo, u) - step(hi - 39.0, hi, u)) * step(-6.0, -28.0, v) * 6.15
        return p[:, None] + xyz(x - u[:, None], dy, h)

    # The upper edge faces the sky. A narrow face rolls through the horizon
    # and into the lower side of the plated strip. The second pressing is painted.
    steel = [
        (6.03, -4.5),
        (7.13, 1.14),
        (7.54, 5.3),
        (7.39, 7.18),
        (6.97, 8.64),
        (6.4, 9.51),
        (5.36, 10.35),
        (3.75, 10.99),
        (1.86, 11.37),
        (-0.49, 11.51),
        (-2.90, 11.4),
        (-4.62, 11.04),
        (-5.96, 10.45),
        (-6.65, 9.68),
        (-6.93, 8.78),
        (-7.16, 7.25),
        (-7.26, 5.46),
    ]
    paint = [
        (-7.16, 5.46),
        (-7.49, 9.03),
        (-7.68, 10.1),
        (-7.97, 10.41),
        (-8.46, 10.63),
        (-10.5, 10.73),
        (-14.6, 10.64),
        (-18.42, 10.27),
        (-21.73, 9.36),
        (-24.27, 8.2),
        (-26.19, 6.56),
        (-27.63, 4.55),
        (-28.61, 2.04),
        (-29.65, -0.92),
        (-29.4, -6.0),
    ]
    for mat, K in [("beltChrome", steel), ("red", paint)]:
        q = section(K, mat == "red")
        m.grid(mat, q, Y)
        for i, n in [(0, -X), (-1, X)]:
            m.lid(mat, q[i], n)
    m.tube("return", section([(-7.21, 8.52)])[:, 0], 0.37, 7)


def medal(m, sgn):
    # The HEMI shield is a separate mounting on the painted insert. It sits
    # proud of the body and throws the measured shadow under the pointing end.
    def frame(p, d):
        x = badge_x(sgn) - sgn * p[:, 0]
        q = belt(x, sgn)
        z = q[:, 2] + p[:, 1] + 0.64
        y = q[:, 1] + 8.47 + 0.046 * (p[:, 1] + 8.0) + d
        return xyz(x, sgn * y, z)

    shape = np.array(
        [
            [-30.0, -7.6],
            [-31.68, -7.68],
            [-31.7, -8.8],
            [-31.5, -11.0],
            [-30.3, -35.0],
            [-29.4, -37.5],
            [-27.5, -39.4],
            [-24.1, -41.1],
            [-3.2, -49.6],
            [0.0, -50.1],
            [3.2, -49.6],
            [24.1, -41.1],
            [27.5, -39.4],
            [29.4, -37.5],
            [30.3, -35.0],
            [31.5, -11.0],
            [31.7, -8.8],
            [31.68, -7.68],
            [30.0, -7.6],
        ]
    )
    # Each ring is an inward offset of a rounded convex shield. Use one
    # angular tessellation through all of the rounds, including the top corners.
    base = Polygon(shape).buffer(-3.52).buffer(3.52, quad_segs=12)
    origin = np.array([0.0, -27.0])
    theta = ls(208, -pi, pi, True)
    axis = uv(cos(theta), sin(theta))

    def contour(d):
        q = np.array(base.buffer(-d, quad_segs=9).exterior.coords)[:-1] - origin
        # Exact intersections between a ray and all of the polygon half-planes.
        v = unit(np.roll(q, -1, 0) - q)
        n = v[:, ::-1] * [-1.0, 1.0]
        n *= np.sign(dot(n, q))[:, None]
        dist = np.min(dot(q, n)[None] / np.maximum(0.00001, axis @ n.T), axis=1)
        return origin + axis * col(dist)

    def rim(key, knots):
        lay = np.stack([frame(contour(d), h) for d, h in knots], 1)
        m.grid(key, lay, sgn * Y, (True, False))

    emboss(m, "red", frame, contour(-1.15), -3.48, back=-21.0, sides="red")
    emboss(m, "seal", frame, contour(-0.66), -2.8, back=-4.0, sides="gap")
    emboss(m, "chrome", frame, contour(0), 0.1, back=-3.0, sides="satin")
    emboss(m, "plaque", frame, contour(2.19), 0.319, back=0.06)
    rim(
        "chrome",
        [
            (-0.36, -0.43),
            (-0.33, 0.12),
            (-0.14, 0.49),
            (0.23, 0.88),
            (0.63, 1.1),
            (1.07, 1.13),
            (1.49, 1.01),
            (1.85, 0.84),
            (2.12, 0.55),
        ],
    )
    rim("bright", [(2.12, 0.55), (2.25, 0.6), (2.44, 0.72), (2.66, 0.68), (2.74, 0.59)])
    rim("gunmetal", [(2.74, 0.59), (2.93, 0.59), (3.02, 0.53), (3.17, 0.33), (3.21, 0.11)])
    from hemi import inlay

    inlay(m, frame)


from handles import pull


def build(m):
    import powerwing

    powerwing.build(m)
    with m.mirror():
        with m.group("Rear handle"):
            pull(m, 3531.0)
    for s in [1, -1]:
        label = " RH" if s > 0 else " LH"
        with m.move(np.diag([1.0, s, 1.0])):
            with m.group("Front handle" + label):
                pull(m, 2516.0, s < 0)
            with m.group("Front molding" + label):
                spear(m, 1533.3, 2675.91, s)
            with m.group("Rear molding" + label):
                spear(m, 2686.79, 3393.0, s)
        with m.group("HEMI shield " + ("RH" if s == 1 else "LH")):
            medal(m, s)


if __name__ == "__main__":
    from quick import read_model

    m = read_model("rear")
    build(m)
    m.audit()
    m.save(WORK / "trim.pkl")
    m.glb(WORK / "trim.glb")
