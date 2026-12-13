"""Visible front cooling stack. All dimensions are in survey mm.
The two spacings on the condenser were measured through the open diamonds.
Mounts and obscured ends are estimates from the three-pass Mopar assembly.
"""

from forge import *


def fins(m, mat, q, depth, roll):
    # Preserve the folds. Sharing normals across a concertina would shade a
    # deep core like a flat sheet. Each fin has a return and a radiused lip.
    a = q[:-1]
    b = q[1:]
    v = unit(np.column_stack([np.zeros(len(a)), b[:, 1] - a[:, 1], b[:, 2] - a[:, 2]]))
    forward = np.where((b[:, 2] - a[:, 2])[:, None] > 0, 1.0, -1.0)
    e = unit(cross(X, v)) * forward
    n = len(a)
    k = roll
    s = np.array(
        [
            [-1.0, depth],
            [-1.0, 0.0],
            [-0.72, -0.73],
            [0.0, -1.0],
            [0.72, -0.73],
            [1.0, 0.0],
            [1.0, depth],
        ]
    )
    dn = np.array(
        [
            [-1.0, 0.0],
            [-1.0, 0.0],
            [-0.71, -0.71],
            [0.0, -1.0],
            [0.71, -0.71],
            [1.0, 0.0],
            [1.0, 0.0],
        ]
    )
    w = s[:, 1].copy()
    w[1:-1] *= k
    off = X * w[:, None] + k * e[:, None] * s[None, :, 0, None]
    normals = unit(X * dn[:, 1, None] + e[:, None] * dn[None, :, 0, None])
    nodes = np.stack([a, b], 1)[:, :, None, :] + off[:, None]
    normals = np.broadcast_to(normals[:, None], nodes.shape)
    cells = topo(2, len(s), False, False)[None] + (np.arange(n) * 2 * len(s))[:, None, None]
    p = nodes.reshape(-1, 3)
    f = cells.reshape(-1, 4)
    N = normals.reshape(-1, 3)
    t = dot(cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 3]] - p[f[:, 0]]), N[f[:, 0]])
    f[t < 0] = f[t < 0, ::-1]
    m.raw(mat, p, N, f)


def radiator(m):
    # Vertical tanks and the two stacks of flattened aluminium tubes.
    for side in (-1.0, 1.0):
        m.cylinder("oxide", [263.0, side * 371.0, 330.0], Z, 14.71, 382.0, 24, 1.78)
        m.block("seal", [266.0, side * 397.0, 545.0], [31.0, 38.0, 394.0], 5.0)
    m.block("coolBlack", [277.8, 0.0, 525.0], [21.3, 739.0, 396.0], 4.0)
    rows = np.r_[np.arange(-16, 6) * 9.32 + 543.26, np.arange(0, 5) * 11.74 + 599.37]
    for j, z in enumerate(rows):
        x = 246.16 + 0.041 * (z - 579.0)
        r = np.array(
            [
                [20.0, -1.07],
                [1.74, -1.1],
                [0.27, -0.74],
                [0.0, -0.35],
                [0.0, 0.284],
                [0.45, 0.93],
                [1.31, 1.09],
                [19.84, 1.138],
            ]
        )
        a = xyz(x + r[:, 0], 0.0, z + r[:, 1])
        m.grid("cooler", a[None] + Y * ls(3, -367.0, 367.0)[:, None, None], -X)
        if not j:
            continue
        # Thin concertina fins. The alternating front edges break up the direct light.
        o = rows[j - 1]
        y = np.arange(-368.0, 368.0, 2.34) + 0.58 * (j % 3)
        k = np.where(np.arange(len(y)) % 2 == 0, 1.0, 0.0)
        q = xyz(x + 1.88 + 0.36 * k, y, linear(z - 0.63, o + 0.69, k))
        fins(m, "condenser", q, 16.74, 0.164)
    m.block("coolBlack", [261.0, 0.0, 696.0], [45.0, 759.0, 77.0], 4.2)
    m.block("matte", [255.0, 0.0, 348.0], [52.0, 774.0, 46.0], 7.2)


def loop(m):
    # Fluid hoses and the return bends sit on opposite ends of the cooler.
    # The black corrugated sleeve covers three horizontal tube runs.
    x = 199.21
    z = 454.62
    w = 167.0
    d = 28.2
    r = 6.84
    for k in (-1.0, 0.0, 1.0):
        m.cylinder("oxide", [x, -w - 26.0, z + d * k], Y, r, 2.0 * (w + 26.0), 20, 1.08)
    for s in [-1.0, 1.0]:
        h = ls(34, -pi * 0.5, pi * 0.5)
        turn = xyz(x, s * (w + 24.5 + d * 0.5 * cos(h)), z + s * d * (sin(h) - 1.0) * 0.5)
        m.tube("oxide", turn, r, 16, axis=X)
        center = np.array([x, w * s, z + d * s])
        m.cylinder("black", center, Y * s, 8.66, 51.0, 24, 0.66)
        m.cylinder("steel", center + 32.0 * Y * s, Y * s, 9.46, 5.7, 21, 0.36)
        pts = np.array(
            [
                [x, w + 38.0, z + d * s],
                [x - 7.0, 248.0, z + s * d * 0.91],
                [188.0, 298.0, z + s * 53.0],
                [206.0, 329.0, z + s * 63.0],
                [251.0, 346.0, z + s * 72.0],
                [301.0, 392.0, z + s * 71.0],
            ]
        )
        m.tube("seal", cubic(pts)(ls(80)) * [1.0, s, 1.0], 8.9, 15, axis=Z)
        m.block("oxide", [x + 0.54, s * (w + 0.94), z], [23.0, 2.86, 83.3], 1.37)
        m.block("oxide", [x + 22.0, s * (w + 22.0), z], [21.0, 47.0, 16.6], 1.31)
        m.cylinder("iron", [x + 1.0, s * (w + 31.0), z], X, 7.35, 8.0, 6, 0.76)
    # Narrow folded flanges on both sides of the black fin pack.
    for h in [-39.79, 39.79]:
        m.block("oxide", [x, 0.0, z + h], [25.0, 2 * w, 1.77], 0.61)
    # Profile repeats along Y in 2.43 mm increments.
    a = np.arange(-w, w, 1.23)
    top = np.where(np.arange(len(a)) % 2, 1, -1)
    q = xyz(x - 12.0 + 0.37 * top, a, z + 38.3 * top)
    fins(m, "radiant", q, 21.6, 0.218)
    for k in [-1.0, 0.0, 1.0]:
        m.block("radiant", [x - 11.5, 0.0, z + k * d], [2.3, w * 2, 4.2], 0.7)


def install(m, border, inner):
    # The side baffles flare out as they approach the core to let air pass
    # around the narrower coil at the base of the aperture.
    y = border[:, 1]
    z = border[:, 2]
    tail = xyz(261.0, 1.119 * y, 566.0 + (z - 566.0) * 1.249)
    inward = unit(np.mean(inner, 0) - inner)
    m.grid("shroud", np.stack([inner, mix(inner, tail, 0.51), tail], 1), inward, (True, False))
    # Horizontal top surface of the lower air guide in the three-quarter view.
    a = np.array([[110.0, 438.0], [144.0, 445.0], [177.0, 448.0], [210.0, 448.0], [221.0, 442.0]])
    m.grid("airGuide", xyz(a[None, :, 0], ls(5, -332.0, 332.0)[:, None], a[None, :, 1]), Z)
    with m.group("Condenser and transmission cooler"):
        radiator(m)
    with m.group("Power steering cooler"):
        loop(m)
