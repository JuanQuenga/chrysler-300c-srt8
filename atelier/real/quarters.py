"""Fair quarter surface. The wheel lip, shoulder, lamp, rear door and bumper
each have their own tangent fences in a single physical (x,z) control net.
"""

from fair import *
from valance import belt, ridge_height, location, U, height, normal_at
from sides import arches, nominal, top, crown, aft, RR

a1 = arches[1]


def ledge(q, tan, d):
    # Gap to the back door follows a 44 mm offset from the wheel cut in the photos.
    x, y, z = split(q)
    rate = step(382.0, 770.0, z)
    rear = step(3850.0, 4200.0, x)
    k = linear(-0.026 - 0.091 * rate, -0.179 + 0.066 * rate, rear)
    return y + k * d + 1.21 * (1.0 - np.exp(-np.maximum(0.0, d) / 1.25)) - 0.00022 * d * d


def rail_shape(x, z):
    # Pressed line passes into the same 3D rail at u=964 on the rear valance.
    d = z - ridge_height(x)
    return belt(d) * step(4346.0, 4386.0, x) * (0.728 + 0.258 * step(4435.0, 4663.0, x))


def long_edge(z):
    return aft(z)


def clean(z):
    p = long_edge(z)
    return p[:, 0], p[:, 1] - rail_shape(p[:, 0], z)


def rear_patch(verbose=False):
    s = Surface((3110.0, 4719.0, 172.0, 1112.0), 11.86)
    # Wheel cut. A planar land rolls sharply into the broad flare.
    t = ls(241)
    a = a1.curve(t)
    tn = unit(a1.curve(t, 1)[:, [0, 2]])
    xx = a[:, 0]
    W = step(3560.0, 3870.0, xx)
    rear = step(3950.0, 4300.0, xx)
    for d, w in [
        (2.0, 17.0),
        (17.0, 7.0),
        (32.0, 13.0),
        (36.0, 6.0),
        (47.0, 1.14),
        (67.0, 0.81),
        (88.0, 0.61),
        (116.0, 0.38),
        (143.0, 0.18),
    ]:
        x, z = split(a1.at(t, d))
        y = ledge(a, tn, d)
        # Arched face, steeper above the hub. The trailing part flows away from
        # the wheel to the more vertical corner of the bumper.
        turn = np.maximum(0, d - 36.4)
        k = linear(0.019 + 0.22 * step(3440.0, 3650.0, xx), 0.395, W) + rear * 0.089
        k -= 0.3 * rear * step(633.0, 386.0, a[:, 2])
        k = linear(k, 0.29 * W, step(89.0, 155.0, d))
        y -= turn * k
        y -= 8.62 * step(3605.0, 3895.0, xx) * step(4270.0, 4032.0, xx) * step(41.0, 118.0, d)
        weight = (
            w
            * (1.0 - step(117.0, 173.0, d))
            * (1.0 - step(4275.0, 4350.0, xx) * step(72.0, 150.0, d))
        )
        s.through(x, z, y, weight, "arch %.1f" % d)
    # Dense anchors on the dark seam in the actual rear door, from 15 perspectives.
    p = np.array(
        [
            [3430.0, 886.8, 304.0],
            [3434.0, 895.2, 345.0],
            [3438.0, 901.8, 384.0],
            [3445.0, 907.2, 420.0],
            [3453.0, 912.3, 460.0],
            [3465.0, 916.5, 500.0],
            [3478.0, 919.5, 540.0],
            [3495.0, 922.2, 580.0],
            [3516.0, 925.5, 620.0],
            [3545.0, 927.4, 660.0],
            [3582.0, 928.2, 700.0],
            [3631.0, 930.0, 740.0],
            [3695.0, 930.0, 780.0],
            [3716.0, 927.7, 800.0],
            [3726.0, 915.0, 820.0],
            [3730.0, 907.0, 840.0],
            [3733.0, 897.0, 860.0],
            [3734.0, 888.5, 880.0],
            [3735.0, 884.6, 900.0],
        ]
    )
    u = ls(113, p[0, 2], p[-1, 2])
    x, y = split(CubicSpline(p[:, 2], p[:, :2])(u))
    s.through(x, u, y, 1.82, "door trace")
    # Deflection towards the door and waist.
    x = ls(176, 3155.0, RR)
    h = crown(x)[:, 2]
    for d, w in [
        (-67.0, 0.17),
        (-46.0, 0.42),
        (-24.0, 0.91),
        (-9.0, 2.54),
        (0.0, 6.8),
        (13.0, 1.52),
        (44.0, 0.71),
    ]:
        z = h + d
        u, v, _ = split(nominal(x, z))
        j = step(4070.0, 4250.0, x) * step(4587.0, 4486.0, x)
        if -46 <= d < 0:
            a = nominal(x, h)
            u = linear(u, x, j)
            v = linear(v, a[:, 1] - 0.154 * d - 0.000314 * d * d, j)
            w = w * (1.0 - 0.43 * j)
        s.through(u, z, v, w, "crease " + str(d))
    # Side wall, at the end edge of the large surface. The tangents continue
    # into the bumper panel below and the lamp return above the paint split.
    z = ls(173, 281.0, 959.0)
    x, y = clean(z)
    from valance import height

    u = z.copy()
    for _ in range(7):
        u += z - height(U, u)
    n = normal_at(U, u.clip(307, 730))
    slope = linear(-n[:, 0] / n[:, 1], -0.113, step(718, 762, z))
    for dx, w in [
        (0.0, 36),
        (-8.0, 7.2),
        (8.0, 7.8),
        (-22.0, 2.6),
        (-43.0, 0.9),
        (-87.0, 0.26),
        (-148.0, 0.14),
    ]:
        s.through(x + dx, z, y + dx * slope - 0.000051 * dx * dx, w, "terminal " + str(dx))
    # Restrain the large open patches and the turn into the flat of the rear door.
    u, v = np.meshgrid(ls(83, 3185.0, 4584.0), ls(41, 221.0, 960.0))
    x, z = u.ravel(), v.ravel()
    d = a1.nearest(uv(x, z))[-1]
    wx, wy, wz = split(nominal(x, z))
    w = (
        (0.102 + step(3440.0, 3300.0, x) * 3.3)
        * step(43.0, 161.0, d)
        * step(-6.0, 32.0, crown(x)[:, 2] - z)
    )
    s.through(wx, z, wy, w * step(4584.0, 4480.0, x), "open panels")
    # Behind the wheel the bumper holds its width to match the sides of the tail lenses.
    for px, points, w in [
        (
            4403.0,
            [
                [285, 849],
                [337, 864],
                [425, 874],
                [507, 887],
                [592, 882],
                [685, 869],
                [754, 864],
                [831, 857],
            ],
            1.2,
        ),
        (
            4460.0,
            [
                [291, 835],
                [348, 848],
                [438, 861],
                [522, 869],
                [610, 870],
                [704, 866],
                [794, 859],
                [862, 851],
            ],
            1.15,
        ),
        (
            4540.0,
            [
                [300, 814],
                [354, 832],
                [450, 844],
                [549, 854],
                [638, 858],
                [722, 856],
                [802, 851],
                [897, 841],
            ],
            0.96,
        ),
    ]:
        z = ls(67, points[0][0], points[-1][0])
        s.through(px, z, fn(points)(z), w, "side " + str(px))
    from windowfit import smooth, refit, horizon

    smooth(s)
    horizon(s)
    s.solve(1.27, 1.41, 2.61, False)
    from rake import add

    base = len(s.gradients)
    for it in range(3):
        del s.gradients[base:]
        add(s, s.patch)
        refit(s, s.patch, gain=1.94, diag=verbose)
        s.solve(1.29, 1.42, 2.63, verbose and it == 2)
    return s


@lru_cache(maxsize=1)
def data():
    path = A / "quarter-offset.npz"
    if not path.is_file():
        rear_patch().save(path)
    return retrieve(path)


def body(x, q, v):
    wx, _, z = split(q)
    a, t, tn, d = a1.nearest(uv(x, z))
    p = data()(uv(wx, z))
    p = linear(p, ledge(a, tn, d), 1.0 - smoother(27.1, 36.5, d))
    p += rail_shape(wx, z)
    # Endpoint correction to guarantee the split below the lamp has no offset.
    r = step(23.0, 0.0, RR - x)
    mask = r > 0
    if mask.any():
        pos = long_edge(z[mask])
        delta = pos[:, 1] - data()(pos[:, [0, 2]]) - rail_shape(pos[:, 0], pos[:, 2])
        p[mask] += r[mask] * delta
    j = step(3290.0, 3416.0, x)
    k = step(
        -0.78,
        linear(30.0, 12.0, step(3570.0, 3730.0, x) * step(4220.0, 4080.0, x)),
        crown(x)[:, 2] - z,
    )
    k = linear(
        k, step(3.2, 12.58, crown(x)[:, 2] - z), step(4070.0, 4250.0, x) * step(4587.0, 4480.0, x)
    )
    from rearpress import apply

    return apply(x, q, linear(v, p, j * k))


if __name__ == "__main__":
    rear_patch(True).save(A / "quarter-offset.npz")
