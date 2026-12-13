"""Door-glass reflection registration. Coordinates on the near side are positive.
Geometric constraints consist of three outlines, two reflected landmarks and
the seal seats. No image samples are needed to evaluate the glass.
"""

from strakes import aperture, lower, upper, pane, SASH
from forge import *
from optics import rays, position, project, load_cameras
from marks import side
from scipy.optimize import least_squares

C = load_cameras("fit-cameras")

# 25-view optical bundle, distances in mm.
lamp = np.array([-46107.0, -9899.0, 9078.5])
post = np.array([-46107.0, -10273.0, 221.2])
eave = np.array([22128.0, 3693.0, 3916.0])


def guide(x, z):
    return pane(x, z, SASH)


def old(x, z):
    return guide(x, z) - 15.1 + 6.1 * step(1030.0, 1304.0, z) + 2.4 * gauss((z - 1192.0) / 110.0)


def face(i, uv, F=old):
    uv = np.asarray(uv, float)
    x = position(C[i]) * [1, side(i), 1]
    d = rays(C[i], uv) * [1, side(i), 1]
    y = 768.0
    for _ in range(9):
        p = x + col((y - x[1]) / d[..., 1]) * d
        y = F(p[..., 0], p[..., 2])
    u, _, v = split(p)
    nx = (F(u - 1, v) - F(u + 1, v)) * 0.5
    nz = (F(u, v - 1) - F(u, v + 1)) * 0.5
    n = unit(xyz(nx, np.ones_like(nx), nz))
    v = unit(d)
    r = v - 2.0 * col(dot(v, n)) * n
    return p, n, r


def wall(q, r):
    def at(s):
        return q + col(s) * r

    x, y, z = split(q)
    a, b, c = split(r)
    # Steel eave straight section, side opposite the front door glass.
    t = (7779.0 - 0.1832458 * x - y) / (0.1832458 * a + b)
    return at(t)


def pole(q, r):
    u = Z
    v = unit(np.cross(r, u))
    d = dot(q - post * [1, -1, 1], v)
    return d


def point(p, r, Q):
    v = Q - p
    return v - r * col(dot(r, v))


def targets():
    # Highlight centers in the rear window on the driver's side, eave edge
    # and power cable on the passenger side.
    return {
        "head": (8, [[450.0, 416.5]]),
        "pole": (
            8,
            [
                [444.1, 421.1],
                [437.0, 425.8],
                [430.5, 430.4],
                [425.0, 434.8],
                [421.0, 438.4],
                [418.0, 441.4],
            ],
        ),
        "corner": (18, [[395.3, 406.09]]),
        "gable": (18, [[394.0, 409.2], [391.2, 414.4], [389.0, 418.0]]),
        "roof": (
            18,
            [[397.0, 407.0], [403.0, 410.2], [412.0, 415.4], [419.7, 419.6], [423.0, 421.6]],
        ),
        "rear": (
            17,
            [
                [307.0, 488.65],
                [316.0, 489.7],
                [328.0, 491.1],
                [341.0, 493.55],
                [352.0, 494.92],
                [362.0, 496.1],
            ],
        ),
    }


def check(F=old):
    for name, (i, uv) in targets().items():
        q, n, r = face(i, uv, F)
        a = wall(q, r)
        if i == 8:
            print(
                name,
                "pole",
                pole(q, r).round(1),
                "head",
                point(q[:1], r[:1], lamp * [1, -1, 1]).round(1),
                "slope",
                np.round(r[[0, -1]], 4),
            )
        if i > 10:
            t = (eave[0] - q[:, 0]) / r[:, 0]
            a0 = q + col(t) * r
            print(
                name,
                "at x",
                a0[:, [1, 2]].round().astype(int).tolist(),
                "on side",
                a[:, [0, 2]].round().astype(int).tolist(),
            )
        diff = guide(q[:, 0], q[:, 2]) - q[:, 1]
        print(" p", q[[0, -1]][:, [0, 2]].round().astype(int).tolist(), "depth", np.round(diff, 2))
    for i in [7, 6]:
        uv = (
            np.array(
                [[358, 471], [414, 466], [505, 476], [548.0, 423.0], [540.0, 437.0], [472.0, 424.0]]
            )
            if i == 7
            else np.array([[410.0, 477.0], [474, 482], [564.0, 481.0]])
        )
        q, n, r = face(i, uv, F)
        print(
            "sun separation",
            i,
            np.degrees(np.arccos(r @ unit(np.array([-2.13, 0.878, 1.0])))).round(2),
        )


# The baked door windows are separate parts divided by the B-post seals.
def recess(x, z, k, part=None):
    u = (x - 2720.0) / 560.0
    h = (z - 1180.0) / 155.0
    v = step(2709.0, 2751.0, x - 69.0 * (z - 1013.0) / 330.0)

    def panel(u, p):
        a, b, c, d, e, f, g, j = p
        return (
            -9.0
            + h * 2.96
            - h * h * 2.22
            + a
            + b * h
            + c * h * h
            + d * u
            + e * u * u
            + f * u * h
            + g * h**3
            + j * u * h * h
        )

    if part is not None:
        v = float(part)
    return (1.0 - v) * panel(u + 0.734, k[:8]) + v * panel(u - 0.817, k[8:])


def test(k):
    def F(x, z):
        return guide(x, z) + recess(x, z, k)

    return F


def fit():
    from threadpoolctl import threadpool_limits

    s = np.r_[1.35, 1.47, 1.16, 2.2, 1.41, 0.952, 0.544, 0.536]
    sd = np.tile(s, 2)
    t = targets()

    def cost(k):
        F = test(k)
        res = [(k / sd) * 0.812]
        q, n, r = face(7, [[568.0, 427.3]], F)
        res.append((r[0] - unit(np.array([-2.13, 0.878, 1.0]))) / 0.0064)
        for name, (i, uv) in t.items():
            q, n, r = face(i, uv, F)
            if name == "head":
                res.append(point(q, r, lamp * [1, -1, 1]).ravel() / 75.0)
            if name == "pole":
                res.append(pole(q, r) / 96.0)
            if name == "corner":
                res.append(point(q, r, eave).ravel() / 43.0)
            if name == "gable":
                a = wall(q, r)
                xmean = 21904.0 - 0.149 * 1000 / np.maximum(r[:, 1] / r[:, 0] + 0.1832458, 0.12)
                res.append((a[:, 0] - xmean) / 503.0)
            if name in ("roof", "rear"):
                a = wall(q, r)
                res.append(
                    (a[:, 2] - (3800.0 + 0.00531 * a[:, 0])) / (46.0 if name == "roof" else 68.0)
                )
        for a, b in [(1788.0, 2732.0), (2816.0, 3600.0)]:
            x = ls(27, a, b)
            for z, std, lo, hi in [
                (lower(x) + 24.0, 2.3, -16.0, -9.0),
                (upper(x) - 25.0, 2.5, -12.69, -6.31),
            ]:
                delta = recess(x, z, k)
                res.append((delta + guide(x, z) - old(x, z)) / (std * 2.7))
                res.append(np.minimum(0.0, delta - lo) / 1.21)
                res.append(np.maximum(0.0, delta - hi) / 1.21)
            # Front and rear door window glasses are each smooth, near-cylindrical.
            z = ls(7, 1052.0, 1311.0)
            delta = recess(x[:, None], z, k)
            res.append(np.maximum(delta + 5.662, 0.0).ravel() / 0.947)
            h = (z - 1180.0) / 155.0
            u = (x[:, None] - 2720.0) / 560.0 + (0.734 if a < 2500.0 else -0.817)
            j = k[:8] if a < 2500.0 else k[8:]
            k2 = 2.0 * j[2] + 6.0 * j[6] * h + 2.0 * j[7] * u - 4.44
            res.append(np.maximum(k2 - 0.279, 0.0).ravel())
        return np.concatenate(res)

    with threadpool_limits(1):
        sol = least_squares(cost, np.zeros(16), max_nfev=50)
    print(round(np.linalg.norm(cost(np.zeros(16))), 2), round(np.linalg.norm(sol.fun), 2))
    print(repr(sol.x.round(6)))
    return sol.x


if __name__ == "__main__":
    import sys

    if "fit" in sys.argv:
        a = fit()
        check(test(a))
    else:
        check()

shape = np.array(
    [
        -0.175363,
        0.049756,
        0.043499,
        -2.322316,
        -1.083337,
        -0.369636,
        0.117151,
        0.077888,
        0.446165,
        0.43349,
        -3.73854,
        -4.316847,
        1.494107,
        -0.675829,
        1.428652,
        0.622873,
    ]
)


def inset(x, z):
    return recess(x, z, shape)


def rollups(m):
    for panel in [0, 1]:
        u = ls(109)[:, None]
        t = ls(54)[None, :]
        splitx = 2729.0 + 68.25 * t
        xmin, xmax = (
            (splitx + 4.23, 3554.0 + 12.0 * t) if panel else (1766.0 + 0.0 * t, splitx - 4.7)
        )
        x = linear(xmin, xmax, u)
        z = linear(lower(x) + 12.35, upper(x) - 8.4, t)
        y = guide(x, z) + recess(x, z, shape, panel)
        m.grid("glass", xyz(x, y, z), Y)
