"""245/45ZR20 RS-A. Profile, siped blocks and sidewall markings in millimetres."""

from forge import *
from forging import ring, polar, rad, turn
from emblem import emboss, lettering
from sheet import *
from scipy.interpolate import PchipInterpolator

RADI = 364.25
tread = fn(
    [
        [0, 364.25],
        [8, 364.2],
        [26, 363.92],
        [45, 363.19],
        [68, 361.8],
        [82, 360.6],
        [91, 359.1],
        [97, 357.5],
        [101, 355.8],
        [104, 353.6],
        [107, 352.1],
        [110, 349.87],
        [112.4, 347.14],
        [114.3, 343.68],
        [115.87, 339.42],
        [116.58, 335.27],
    ]
)
# Bead seat and sidewall profile. Y here is local wheel Z, measured from the
# centerline of the nominal 9 inch barrel.
outer = np.array(
    [
        [254.05, 106.85],
        [260.0, 111.24],
        [268.6, 114.5],
        [272.7, 116.7],
        [275.0, 122.2],
        [279.4, 124.23],
        [282.0, 123.81],
        [284.0, 122.06],
        [286.1, 122.19],
        [288.4, 122.77],
        [295.0, 123.14],
        [303.5, 123.12],
        [306.0, 122.67],
        [307.5, 122.04],
        [315.0, 121.26],
        [322.0, 120.31],
        [329.0, 118.65],
        [334.0, 116.9],
        [335.0, 116.12],
        [337.0, 115.19],
        [340.0, 113.1],
        [344.0, 110.15],
        [348.0, 106.7],
        [350.0, 103.7],
        [350.2, 99.45],
    ]
)
sidewall = PchipInterpolator(outer[:, 0], outer[:, 1])


def wall(m, lod):
    t = ls(18, 100.0, -100.0)
    bed = np.c_[tread(abs(t)) - 8.15, t]
    q = np.vstack([outer, bed, outer[::-1] * [1, -1], outer[:1]])
    m.spin("tire", np.zeros(3), Z, q, 132 if lod else 96, -1)
    if not lod:
        return
    # raised mold seams and the fine serrations between the tire legends
    for rad0, d, w in [
        (281.3, 122.37, 0.72),
        (284.3, 122.35, 0.62),
        (303.6, 123.1, 0.64),
        (305.5, 122.72, 0.52),
        (329.0, 118.78, 0.57),
        (334.0, 117.1, 0.71),
        (335.08, 116.32, 0.51),
    ]:
        u = ls(121, 0, 2 * pi, True)
        m.tube("tireletter", ring(rad0, d, u), w, 5, True, Z)
    if lod != 2:
        return
    a = ls(1408, 0, 2 * pi, True)
    r = ls(4, 305.9, 328.8)
    b, k = params(a, r)

    def strip(d, off):
        return ring(k, sidewall(k) + off, b + (k - 320) * 0.00019 + d)

    parts = np.stack([strip(-0.00205, -0.012), strip(0.0, 0.266), strip(0.00205, -0.012)], 2)
    # One patch per rib, grouped into a single buffer.
    outward = unit(parts * [1, 1, 0])
    n = unit(Z + 0.158 * outward + cross(Z, outward) * np.array([[[-0.56], [0.0], [0.56]]]))
    F = topo(len(r), 3, False, False)[None] + np.arange(len(a))[:, None, None] * (3 * len(r))
    p = m.raw("flutes", parts, n, F.reshape(-1, 4), Z)
    if dot(cross(p.v[p.f[:, 1]] - p.v[p.f[:, 0]], p.v[p.f[:, 2]] - p.v[p.f[:, 0]]), Z).mean() < 0:
        p.f = p.f[:, ::-1]


def lettering_at(m, phase, lod):
    def atlas(theta, r0, italic=0.0):
        def wrap(p, d):
            r = p[:, 1] + r0
            a = theta - (p[:, 0] + p[:, 1] * italic) / r0
            return ring(r, sidewall(r) + d, a)

        return wrap

    from moldings import legends

    legends(m, atlas, phase, lod)


def pads(m, lod, phase=0.0):
    # Four continuous longitudinal rain channels and five differently staggered
    # ranks of blocks. Each block rolls around the outer shoulder. No tire texture.
    if not lod:
        d = np.array(
            [
                -108,
                -104,
                -100,
                -68,
                -55,
                -53,
                -48,
                -46,
                -20,
                -18,
                -11,
                -9,
                9,
                11,
                18,
                20,
                46,
                48,
                53,
                55,
                68,
                100,
                104,
                108,
            ]
        )
        r = tread(abs(d))
        r[np.isin(abs(d), [11, 18, 48, 53])] -= 7.0
        m.spin("tread", np.zeros(3), Z, np.c_[r, d], 113, 1)
        return

    def rank(s, pattern, n, shift):
        d = np.array(s, float)
        val = np.asarray(pattern, float)
        # Alternate a shoulder block and a narrower partial cut. The sequence
        # is derived from the two rectified shoulders in tire_survey.py.
        pitch = np.deg2rad(
            np.asarray(json.loads((A / "shoulder-degrees.json").read_text())) - 117.1
        )
        shoulder = np.ptp(d) > 32.0
        t0 = (pitch if shoulder else pitch[::2]) + phase + shift
        n = len(t0)
        starts = t0[:, None] + val[None, :] / RADI
        ends = np.r_[t0[1:], t0[0] + 2 * pi][:, None] + val[None, :] / RADI
        if shoulder:
            wide = np.arange(n) % 2 == 0
            width = np.where(wide[:, None], 3.56, 1.68) * linear(
                0.82, 1.31, step(71.0, 106.0, abs(d))
            )
        else:
            width = np.broadcast_to(2.07, starts.shape)
        w0 = width / RADI
        w1 = np.roll(w0, -1, axis=0)
        a = np.stack(
            [
                starts + 0.25 * w0,
                starts + 0.50 * w0,
                starts + 0.73 * w0,
                ends - 0.73 * w1,
                ends - 0.5 * w1,
                ends - 0.25 * w1,
            ],
            -1,
        )
        z = d[:, None]
        depth = np.array([8.66, 0.81, 0.0, 0.0, 0.81, 8.66])
        r = tread(abs(z)) - depth
        q = ring(r, z, a)

        def combine(q, hint, mat):
            n, u, v, _ = q.shape
            f = topo(u, v, False, False)[None] + np.arange(n)[:, None, None] * u * v
            # centered finite differences on each individual pad.
            nrm = unit(cross(np.gradient(q, axis=1), np.gradient(q, axis=2)))
            if dot(nrm, hint).sum() < 0:
                f = f[:, :, ::-1]
                nrm *= -1.0
            m.raw(mat, q, nrm, f.reshape(-1, 4))

        hint = q * [1, 1, 0]
        combine(q, hint, "tread")
        for i in [0, -1]:
            outer = q[:, i, :, :]
            inner = ring(tread(abs(d[i])) - 8.88, d[i] + (0.36 if i == 0 else -0.36), a[:, i, :])
            side = np.stack([outer, inner], 1)
            combine(side, -Z if i == 0 else Z, "tire")

    # The angled center cuts and the stepped shoulders are phased relative to each other.
    rank(
        [-116.41, -115.1, -113.0, -110.0, -105, -98, -86, -78, -76.6, -64, -56],
        [2.2, 2.0, 1.87, 1.6, 1.1, 0.2, -0.21, -0.62, 3.83, 3.5, 3.41],
        146,
        0.082,
    )
    rank([-47, -40, -35, -33, -32, -26, -20], [0.0, -1.4, -2.1, -1.63, 3.1, 1.2, 0.12], 95, 0.06)
    rank([-12, -7, -0.7, 0.7, 7, 12], [4.1, 1.9, -1.62, 2.42, -0.21, -3.8], 84, 0.17)
    rank([20, 24, 31.0, 32.1, 33.4, 40.0, 47.0], [-3.1, -2.85, 0.51, 4.2, 4.4, 6.6, 8.2], 95, 0.097)
    rank(
        [56, 63, 72, 77.0, 78.7, 89, 99, 104, 109, 112.4, 114.4, 115.99, 116.5],
        [2.4, 1.6, 0.99, 1.3, -2.98, -3.2, -1.8, -0.1, 1.5, 2.54, 2.95, 3.27, 3.5],
        146,
        -0.0091,
    )


def imprint(p, height, up):
    # Build the envelope before cutting the channels. A slip, groove or sipe
    # under load should keep its depth and wall thickness in the footprint.
    x, y, z = split(p)
    r = np.hypot(x, y)
    direction = p[:, :2] / np.maximum(1.0, r[:, None])
    contact = tread(np.minimum(116.58, abs(z)))
    gap = height + contact * (direction @ up[:2]) + z * up[2]
    # A twice differentiable approach to the road, followed by a flat patch.
    w = 1.87
    rise = np.where(gap < -w, -gap, np.maximum(0.0, w - gap) ** 2 / (4.0 * w))
    radial = smoother(278.0, 339.0, r)
    pressure = step(10.0, -8.0, height + RADI * (direction @ up[:2]) + z * up[2])
    expand = (
        3.27 * step(72.0, 106.0, abs(z)) * gauss((r - 313.0) / 23.0) * smoother(276.0, 302.0, r)
    )
    bulge = pressure * expand * np.sign(z)
    return p + col((rise * radial - bulge * up[2])) * up + col(bulge) * Z


def load(m, start, height, up, redcar=False):
    # Transform normals by the inverse transpose of the local displacement.
    # In particular the walls of each channel stay upright near the ground.
    up = np.asarray(up, float)
    method = imprint
    if redcar and not os.getenv("CATALOG_TYRE"):
        from footprint import fitted, adjust

        method = lambda v, h, n: adjust(v, h, n, fitted)
    for p in m.items[start:]:
        v = p.v
        idx = (np.sum(v[:, :2] ** 2, axis=1) > 274.99**2) if redcar else (v @ up) < -height + 89.0
        if not idx.any():
            continue
        q = v[idx].astype(float)
        delta = 0.026
        J = np.stack(
            [
                (method(q + e * delta, height, up) - method(q - e * delta, height, up))
                / (2 * delta)
                for e in np.eye(3)
            ],
            axis=1,
        )
        p.n[idx] = unit(np.linalg.solve(J, p.n[idx, :, None])[..., 0])
        v[idx] = method(q, height, up)


def build(m, angle, height=None, lod=2, up=Y, redcar=False):
    start = len(m.items)
    with m.group("Eagle sidewall"):
        wall(m, lod)
        if lod:
            lettering_at(m, angle, lod)
    with m.group("Stepped tread"):
        pads(m, lod, angle)
    if height is not None:
        load(m, start, height, up, redcar)
