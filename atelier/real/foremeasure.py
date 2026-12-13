"""The sun and garage roof are two of the brightest objects visible at the wheel.
Local normals from the sunlight and the measured kink at the crease give the two
curvature transitions in this pressing."""

from sides import *
from optics import project, position, load_cameras
from marks import side as sign
from scipy.optimize import least_squares

C = load_cameras("fit-cameras")
a = arches[0]
GLINT = {
    0: [(689.4, 668.8)],
    1: [(484.75, 679.5)],
    2: [(301.4, 661.0)],
    3: [(258.3, 670.4), (289.4, 684.5), (302.9, 693.8)],
    4: [(186.4, 651.0), (220.4, 653.0), (230.0, 666.2)],
    5: [(185.4, 629.8), (196.3, 627.3), (223.0, 631.0)],
    12: [(1201.0, 587.0)],
    13: [(1246.8, 610.0)],
}
KNEE = {
    0: [(769.0, 637.5), (878.0, 590.0)],
    1: [(571.0, 659.0), (729.0, 622.0), (753.0, 651.0), (770.0, 676.0)],
    2: [(366.0, 649.5), (561.0, 625.0), (588.0, 660.0), (609.0, 690.0)],
    3: [(303.0, 666.0), (473.0, 648.0), (497.0, 676.0), (520.0, 703.0)],
    12: [(1165.0, 597.0), (1145.0, 630.0)],
    13: [(1147.0, 614.0), (1133.0, 639.0), (1112.0, 672.0)],
    14: [(1235.0, 619.0), (1088.0, 608.0), (1069.0, 636.0), (1045.0, 671.0)],
}


def unroll(i, points, patch=None):
    sign3 = np.array([1.0, float(sign(i)), 1.0])
    points = np.asarray(points)
    # Starting values based on thin sheet at y 884.
    from optics import plane

    guess = plane(C[i], points, 1, 878.0 * sign(i)) * sign3
    U = guess[:, [0, 2]].copy()

    def field(coords):
        x = coords[:, 0]
        z = coords[:, 1]
        if patch is None:
            return side(x, z)
        return xyz(nominal(x, z)[:, 0], patch(coords), z)

    def f(p):
        return project(C[i], field(p.reshape(-1, 2)) * sign3) - points

    for k in range(35):
        er = f(U)
        if abs(er).max() < 1.0e-5:
            break
        g = np.stack([(f(U + d) - er) * 10.0 for d in [[0.1, 0.0], [0.0, 0.1]]], 2)
        U -= np.linalg.solve(g, er[..., None]).squeeze(2).clip(-45, 45)
        U[:, 0] = U[:, 0].clip(269.4, 1490.1)
        U[:, 1] = U[:, 1].clip(410.0, 955.0)
    q = field(U)
    v = unit(position(C[i]) * sign3 - q)
    n = unit(unit(np.array([-2.13, -0.878, 1.0]) * sign3) + v)
    _, t, tan, d = a.nearest(U)
    res = norm(f(U))
    if patch is not None:
        alpha = 0.02
        x, z = U.T
        dz = (nominal(x, z + alpha)[:, 0] - nominal(x, z - alpha)[:, 0]) / (2 * alpha)
        dx = (nominal(x + alpha, z)[:, 0] - nominal(x - alpha, z)[:, 0]) / (2 * alpha)
        n[:, 2] += n[:, 0] * dz
        n[:, 0] *= dx
        q[:, 0] = x
    return q, t, d, n, tan, res


def detail(hits, patch=None):
    for i, row in hits.items():
        q, t, d, n, tan, r = unroll(i, row, patch)
        u = sn(q[:, 0], q[:, 2])
        for j, y in enumerate(q):
            obs = -n[j, [0, 2]] / n[j, 1]
            meas = -u[j, [0, 2]] / u[j, 1]
            sv = tan[j, ::-1] * [-1.0, 1.0]
            print(
                "%2d %4d %3d %3d t%.3f d%4.1f r%.1f" % (i, *np.rint(y), t[j], d[j], r[j]),
                " should",
                obs.round(2),
                "actual",
                meas.round(2),
                "radial= %.2f %+.2f" % (np.dot(obs, sv), np.dot(meas, sv)),
            )


if __name__ == "__main__":
    detail(GLINT)
    detail(KNEE)


# Pixel read-offs of the reflection along the front arch. The lower boundary
# is steep at the flattened lip. The upper boundary is a separate crease.
def observations(surface, patch, oldPatch=None):
    from rake import eave

    lines = [[], [], []]
    for i, pts in GLINT.items():
        q, t, d, n, tan, r = unroll(i, pts, patch)
        for j, (x, y, z) in enumerate(q):
            if r[j] > 3.0:
                continue
            u, g = -n[j, [0, 2]] / n[j, 1]
            w = [213.0, 127.0, 74.0][j] if i < 9 else 123.0
            if i == 0:
                w *= 1.15
            surface.slope(x, z, 1.0, 0.0, u, w, "sun-x")
            surface.slope(x, z, 0.0, 1.0, g, w * 1.26, "sun-z")
            if i <= 5:
                lines[j].append([x, z, u, g])
    # Through each continuous trail as the camera tracks the patch from
    # nose-on to side-on. This spreads the observed tangents into a roll.
    for j, line in enumerate(lines):
        v = np.array(line)
        if len(v) < 3:
            continue
        if j == 1:
            v = v[:2]
        l = np.r_[0, np.cumsum(norm(np.diff(v[:, :2], axis=0)))]
        t = ls(int(round(l[-1] / 6.0)), 0.0, l[-1])
        x, z, u, g = CubicSpline(l, v, bc_type="natural")(t).T
        surface.slope(x, z, 1.0, 0.0, u, [75.0, 9.0, 17.0][j], "trail x")
        surface.slope(x, z, 0.0, 1.0, g, [78.0, 11.0, 22.0][j], "trail z")
    for i, coords in [
        (
            12,
            [
                [0.318, 83],
                [0.344, 92],
                [0.37, 99],
                [0.39, 110],
                [0.618, 137],
                [0.627, 127],
                [0.654, 114],
                [0.682, 106],
                [0.689, 98],
                [0.681, 79],
                [0.662, 56],
                [0.647, 41],
            ],
        ),
        (
            13,
            [
                [0.256, 74],
                [0.268, 89],
                [0.294, 97],
                [0.326, 100],
                [0.353, 102],
                [0.364, 105],
                [0.642, 155],
                [0.638, 140],
                [0.647, 128],
                [0.681, 114],
                [0.694, 105],
                [0.683, 80],
                [0.672, 57],
                [0.663, 43],
            ],
        ),
        (
            14,
            [
                [0.232, 54],
                [0.243, 76],
                [0.26, 90],
                [0.285, 99],
                [0.316, 103],
                [0.343, 107],
                [0.651, 175],
                [0.65, 155],
                [0.644, 139],
                [0.662, 121],
                [0.691, 109],
                [0.698, 99],
                [0.684, 73],
                [0.669, 46],
            ],
        ),
        (
            15,
            [
                [0.3, 107],
                [0.331, 112],
                [0.352, 121],
                [0.335, 162],
                [0.324, 192],
                [0.659, 197],
                [0.648, 158],
                [0.635, 134],
                [0.644, 127],
                [0.674, 116],
                [0.69, 105],
                [0.68, 85],
                [0.656, 50],
            ],
        ),
        (
            16,
            [
                [0.286, 104],
                [0.316, 110],
                [0.338, 121],
                [0.32, 154],
                [0.288, 193],
                [0.65, 203],
                [0.641, 172],
                [0.627, 133],
                [0.64, 125],
                [0.668, 114],
                [0.68, 105],
                [0.658, 71],
                [0.644, 46],
            ],
        ),
    ]:
        tx, dist = np.array(coords).T
        t = np.linspace(0.32, 0.636, 70)
        d = 39.8 - 4.3 * step(0.31, 0.50, t) + 1.8 * step(0.532, 0.638, t)
        if i < 14:
            d += 1.2
        if i > 14:
            d -= 1.28
        t = np.r_[tx, t]
        d = np.r_[dist, d]
        x, z = split(a.at(t, d))
        base = uv(x, z)
        q = xyz(x, patch(base), z)
        N = xyz(-patch(base, nu=(1, 0)), 1.0, -patch(base, nu=(0, 1)))
        u, w, g = eave(i, q, N)
        keep = (
            2.0 * dot(unit(position(C[i]) - q), unit(N)) * unit(N)[:, 1]
            - unit(position(C[i]) - q)[:, 1]
        ) > -0.09
        weight = np.where(d < 40.0, 9.6, 27.4) * keep
        surface.slope(x, z, u, w, g, weight, "garage")
