"""Surrounding vehicles used only by the measured daylight set.
These shapes are secondary reflectors several metres behind the subject.
No object in this file is part of the vehicle export.
"""

from forge import Model, cos, sin, pi, ls, X, Y, Z, col, xyz, step, clip, unit, as_tri, gauss
from scipy.interpolate import PchipInterpolator
import numpy as np, os
from functools import lru_cache
from math import atan2


@lru_cache(None)
def auto(style="saloon", near=True):
    m = Model()
    stepside = style == "stepside"
    pickup = style in ("pickup", "stepside")
    tall = style != "saloon"
    cross = style == "cross"
    L, W, H, R, wb = (
        (2870, 1014, 1915, 394, 1810)
        if pickup
        else (2348, 934, 1714, 367, 1382)
        if cross
        else (2292, 876, 1433, 327, 1282)
    )
    if stepside:
        L, W, H, R, wb = (2421.0, 932.0, 1760.0, 349.0, 1557.0)

    def bump(s):
        return step(0.67, 1.0, abs(s))

    def width(s):
        return W - 14.0 * s * s - 22.0 * bump(s) - 127.0 * step(0.881, 1.0, abs(s)) ** 3

    def belt(s):
        if stepside:
            return 1212.0 - 101.0 * s - 97.0 * step(0.016, 0.24, s)
        return (
            (1221.0 + 52 * s - 89 * gauss((s + 0.927) / 0.18))
            if pickup
            else (1024 + 84 * s - 134 * gauss((s + 0.937) / 0.18))
            if cross
            else (957.0 + 96.0 * s - 54.0 * gauss((s + 0.961) / 0.202))
        )

    def cabin(s):
        return W - 60.0 - 8.0 * s * s - 123.0 * bump(s)

    def arch(s):
        return np.maximum(
            236.0 if pickup else 171.0,
            R
            + np.sqrt(np.maximum(0.0, (R + 53.0) ** 2 - (abs(L * s) - wb) ** 2))
            - 351 * step(R + 19.0, R + 77.0, abs(abs(L * s) - wb)),
        )

    def xf(s, t):
        return s * L * (1.0 - (0.042 if tall else 0.092) * (t / W) ** 2 * abs(s) ** 4)

    def side(s, t, w=0.0):
        h = arch(s) + t * (belt(s) - arch(s))
        y = width(s) - (26.0 + 42.0 * (not tall)) * (1.0 - t) ** 2 - 13.0 * step(0.862, 1.0, t) + w
        edge = (58.0 * step(370.0, 156.0, h) + 38.0 * step(620.0, 890.0, h)) * np.sign(s) * bump(s)
        return xyz(xf(s, y) - edge, y, h)

    def upper(s, v):
        a = side(s, 1.0)
        y = a[..., 1] + v * (cabin(s) - a[..., 1])
        return xyz(xf(s, y), y, a[..., 2] + (37.0 + 13.0 * bump(s)) * (1.0 - (1.0 - v) ** 2))

    def deck(s, t):
        z = belt(s) + 37.0 + 13.0 * bump(s)
        y = t * cabin(s)
        return xyz(xf(s, y), y, z + 52.0 * (1.0 - t * t))

    a = np.linspace(-1, 1, 53 if near else 24)
    b = wb / L + (R + 54.0) / L * cos(ls(21 if near else 9, 0.0, pi))
    c = np.r_[
        b.max() + 2.0 / L,
        b.min() - 2.0 / L,
        b.max() + 21.0 / L,
        b.min() - 21.0 / L,
        b.min() - 34.0 / L,
        b.max() + 34.0 / L,
    ]
    t = np.unique(np.round(np.r_[a, b, -b, c, -c], 6))
    t = np.unique(np.r_[t, np.linspace(0.864, 1.0, 13), -np.linspace(0.864, 1.0, 13)])
    s = t[:, None]
    with m.mirror(False):
        q = side(s, np.array([0.0, 0.081, 0.286, 0.613, 0.881, 0.948, 1.0]))
        p = upper(s, np.array([0.18, 0.431, 0.758, 1.0]))
        k = deck(s, np.array([0.812, 0.552, 0.32, 0.0]))
        m.grid("color", np.concatenate([q, p, k], 1), Y + Z)
        m.bridge("tyre", q[:, 0], q[:, 0] - Y * 223.0, -Z)
        for w in [-wb, wb]:
            pos = xyz(w, W - 12.0, R)
            n = 32 if near else 13
            m.spin(
                "tyre",
                pos,
                Y,
                [
                    (R * 0.59, -211.0),
                    (R * 0.91, -207.0),
                    (R, -183.0),
                    (R, -24.0),
                    (0.965 * R, -1.0),
                    (0.88 * R, 3.0),
                    (0.68 * R, 3.0),
                    (0.62 * R, -4.0),
                ],
                n,
            )
            m.cylinder("rim", pos - Y * 24.0, Y, 0.696 * R, 25.0, n, 5.0)
            m.cylinder("ink", pos - Y * 2.0, Y, 0.613 * R, 7.0, n)
            m.cylinder("rim", pos + 3.0 * Y, Y, (0.286 if pickup else 0.174) * R, 12.0, n)
            v = ls(9 if near else 6, 0, 2 * pi, True)
            for r in v:
                d = cos(r) * X + sin(r) * Z
                o = cos(r) * Z - sin(r) * X
                a0 = pos + Y * 11.0 + 0.11 * R * d
                b0 = pos + Y * 7.0 + R * (0.704 * d + 0.09 * o)
                q0 = np.array([[a0 - 19.0 * o, a0 + 19.0 * o], [b0 - 17.0 * o, b0 + 32.0 * o]])
                m.grid("rim", q0, Y)
                if near:
                    m.bridge("metal", q0[:, 0], q0[:, 0] - Y * 18.0)
    for sign in [-1.0, 1.0]:
        w = side(sign, 1.0)[1]
        q = ls(17, -1.0, 1.0)
        z = belt(sign)
        shape = []
        for t0, r, g in [
            (197.0, 0.91, -72.0),
            (266.0, 0.961, -39.0),
            (334.0, 1.0, 6.0),
            (406.0, 1.0, 17.0),
            (548.0, 1.0, 14.0),
            (z - 87.0, 1.0, 6.0),
            (z, 1.0, 0.0),
            (z + 25.0, 0.958, -2.0),
            (z + 50.0, cabin(sign) / w, 0.0),
        ]:
            y = q * r * w
            a = step(z - 65.0, z + 50.0, t0)
            dz = t0 + 52.0 * (1.0 - q * q) * a
            edge = step(0.42, 1.0, abs(q))
            xx = xf(sign, y) + sign * (g - 48.0 * step(646.0, 943.0, t0) + 8.0 * bump(q))
            xx -= sign * edge * (30.0 * step(631.0, 254.0, t0))
            shape.append(xyz(xx, y, dz))
        m.grid("color", np.stack(shape, 1), sign * X)

        def patch(key, y0, y1, z0, z1, offset):
            y = ls(10, y0, y1)
            x = xf(sign, y) + sign * offset
            p = xyz(x, y, z0)
            q = xyz(x, y, z1)
            m.bridge(key, p, q, sign * X)

        if sign < 0:
            patch("black", -0.65 * w, 0.65 * w, 302.0, z - 67.0, 43.0)
            for h in np.linspace(511.0, z - 82.0, 4):
                patch("rim" if tall else "metal", -0.57 * w, 0.57 * w, h, h + 14.0, 54.0)
            patch("rim", -0.94 * w, 0.94 * w, z * 0.717, z * 0.717 + 53.0, 64.0)
            if pickup:
                patch("metal", -0.95 * w, 0.95 * w, 334.0, 489.0, 54.0)
        if sign > 0:
            patch("cold", -205.0, 205.0, 0.578 * z, 0.78 * z, 16.0)
            patch("rim", -0.63 * w, 0.63 * w, z - 94.0, z - 61.0, 25.0)
            patch("ink", -0.873 * w, 0.873 * w, 273.0, 345.0, 34.0)
        with m.mirror(False):
            if sign > 0:
                y = ls(12, 0.445, 0.998)
                pos = y * w
                X0 = xf(sign, pos) + 25.0 - 20.0 * step(0.88, 1.0, y)
                bottom = z - 142.0 - 115.0 * step(0.56, 0.947, y) + 32.0 * step(0.9, 1.0, y)
                edge = xyz(X0 - 18.0, pos, z - 27.0 + 15.0 * y)
                low = xyz(X0 + 21.0, pos, bottom)
                m.bridge("stop", edge, low, X)
                m.bridge("pearl", low + X * 6.0, low + X * 6.0 + 41.0 * Z, X)
                q1 = ls(16, 0.79, 1.0)
                a = side(q1, 0.903, 11.0)
                bb = a - col(18.0 + 166.0 * step(0.762, 0.989, q1)) * Z
                b1 = a + (57.0 + 12.0 * col(q1)) * Z
                b1[-1] = edge[-1]
                bb[-1] = low[-1]
                m.bridge("stop", b1, bb, Y)
                m.bridge(
                    "pearl",
                    bb + Y * 6.0,
                    bb + Y * 6.0 + col(42.0 * step(0.868, 0.927, q1) + 1.0) * Z,
                    Y,
                )
            else:
                patch("pearl", 0.616 * w, 0.969 * w, z - 273.0, z - 91.0, 52.0)
                patch("signal", 0.927 * w, 0.971 * w, z - 272.0, z - 91.0, 57.0)
                patch("black", 0.61 * w, 0.983 * w, z - 253.0, z - 226.0, 58.0)
                patch("rim", 0.619 * w, 0.965 * w, z - 217.0, z - 182.0, 59.0)
    m.block("tyre", [0.0, 0.0, 212.0], [L * 1.861, W * 1.499, 121.0], 21.0)
    # Roof and real angled glass in the canopy.
    if stepside:
        stations = [
            (-0.476, 0.0, 0.958),
            (-0.418, 0.478, 0.895),
            (-0.356, 0.997, 0.837),
            (-0.274, 1.0, 0.83),
            (0.045, 1.0, 0.851),
            (0.098, 0.96, 0.843),
            (0.112, 0.778, 0.857),
            (0.125, 0.0, 0.956),
        ]
        seams = [-0.345, 0.08, 0.099]
    elif pickup:
        stations = [
            (-0.411, 0.0, 0.962),
            (-0.361, 0.28, 0.942),
            (-0.199, 0.916, 0.858),
            (-0.148, 0.997, 0.832),
            (-0.036, 1.0, 0.812),
            (0.142, 1.0, 0.832),
            (0.378, 1.0, 0.84),
            (0.431, 0.955, 0.828),
            (0.45, 0.81, 0.858),
            (0.468, 0.0, 0.957),
        ]
        seams = [-0.125, 0.193, 0.398]
    elif cross:
        stations = [
            (-0.565, 0.0, 0.942),
            (-0.285, 0.847, 0.759),
            (-0.151, 0.981, 0.721),
            (0.114, 1.0, 0.727),
            (0.406, 0.982, 0.716),
            (0.686, 0.928, 0.701),
            (0.771, 0.843, 0.703),
            (0.86, 0.34, 0.797),
            (0.88, 0.0, 0.877),
        ]
        seams = [-0.16, 0.214, 0.592, 0.704]
    else:
        stations = [
            (-0.571, 0.0, 0.935),
            (-0.431, 0.327, 0.864),
            (-0.222, 0.802, 0.772),
            (-0.068, 0.949, 0.723),
            (0.117, 0.999, 0.728),
            (0.32, 0.97, 0.722),
            (0.474, 0.831, 0.743),
            (0.624, 0.566, 0.769),
            (0.81, 0.0, 0.804),
        ]
        seams = [-0.124, 0.243, 0.566]
    s0, z0, w0 = np.array(stations).T
    fit = PchipInterpolator(s0, np.stack([z0, w0], 1))

    def roof(s, t):
        q = fit(s)
        z0 = belt(s) + 67.0
        w = W * (q[..., 1] - 0.081 * bump(s))
        return xyz(s * L, w * t, z0 + (H - z0) * q[..., 0] - (17.0 + 44.0 * q[..., 0]) * t * t)

    s = ls(48 if near else 23, min(s0), max(s0))
    s = np.unique(np.r_[s, seams])
    with m.mirror(False):
        for a, b, colr in [
            (s[0], seams[0], "glass"),
            (seams[0], seams[-1], "color"),
            (seams[-1], s[-1], "glass"),
        ]:
            m.grid(
                colr,
                roof(s[(s >= a) & (s <= b)][:, None], np.array([0.0, 0.4, 0.829, 0.961, 1.0])),
                Z,
            )
        lo = upper(s, 1.0)
        hi = roof(s, 1.0)
        window = (s > min(s0) + 0.073) & (s < max(s0) - 0.13)
        if pickup:
            window = (s > min(s0) + 0.029) & (s < max(s0) - 0.079)
        rim = hi - 27.0 * Z + Y * 17.0
        floor = lo + Z * 4.0
        q = lo[:, None] + (hi - lo)[:, None] * np.array([0.0, 0.14, 0.68, 1.0])[None, :, None]
        q[..., 1] += np.array([0.0, 11.0, 16.0, 0.0])
        m.grid("color", q[: np.where(window)[0][0] + 1], Y)
        m.grid("glass", q[window], Y)
        m.grid("color", q[np.where(window)[0][-1] :], Y)
        m.tube("color", hi, 39.0, 8, axis=Y)
        m.tube(
            "color", np.stack([lo[0], floor[2], hi[3], hi[min(5, len(hi) - 1)]]), 22.0, 6, axis=Y
        )
        m.tube("ink", lo, 11.0, 5, axis=Y)
        if near:
            m.tube("metal", lo + Y * 9.0, 6.0, 5, axis=Y)
        for div in seams[1:-1]:
            i = np.argmin(abs(s - div))
            a = q[i] + Y * 8.0
            m.bridge("ink", a + X * 31.0, a - X * 49.0, Y)
        for a in seams[1:]:
            b = side(a, np.array([0.221, 0.496, 1.0]), 11.0)
            m.tube("trim", b, 3.4, 5, axis=Y)
            if near:
                m.block("color", b[-1] - X * 122.0 - Z * 48.0, [159.0, 44.0, 29.0], 9.0)
        if near:
            p0 = lo[np.where(window)[0][2]] + Y * 89.0 + Z * 81.0
            m.ball("ink" if pickup else "color", p0, [87.0, 128.0, 68.0], 14, 7)
            m.ball("glass", p0 + X * 37.0, [58.0, 107.0, 55.0], 10, 6)
    if pickup and not stepside:
        m.block("ink", [1977.0, 0.0, 1210.0], [1778.0, 1776.0, 66.0], 23.0)
        m.block("ink", [2019.0, 0.0, 1513.0], [1694.0, 1802.0, 635.0], 121.0)
        m.block("slate", [1992.0, 0.0, 1880.0], [1721.0, 1829.0, 81.0], 36.0)
        for d in [-1, 1]:
            m.block("slate", [1410.0, d * 888.0, 1566.0], [125.0, 97.0, 589.0], 31.0)
            m.block("slate", [2730.0, d * 888.0, 1541.0], [157.0, 98.0, 648.0], 36.0)
            m.block("trim", [693.0, d * W, 321.0], [2592.0, 131.0, 134.0], 41.0)
    if cross:
        m.block("glass", [1842.0, 0.0, 1332.0], [493.0, 1520.0, 462.0], 88.0)
        m.block("stop", [2103.0, 0.0, 1195.0], [146.0, 1116.0, 29.0], 10.0)
        m.block("color", [1732.0, 0.0, 1576.0], [347.0, 1502.0, 43.0], 17.0)
    return m


def fleet(rig, mats, layout=None):
    from tarmac import height
    from daylight import mesh, shader
    from collections import defaultdict

    families = {
        "pale": ("a4acb7", 0.268, 0.369),
        "slate": ("27363e", 0.213, 0.421),
        "black": ("191925", 0.253, 0.177),
        "white": ("f5f7fa", 0.224, 0.026),
        "tyre": ("212129", 0.493, 0.032),
        "rim": ("b7b7bd", 0.158, 0.579),
        "metal": ("e7e7ef", 0.103, 0.962),
        "stop": ("b50a38", 0.221, 0.511),
        "signal": ("ee8409", 0.323, 0.187),
        "ink": ("171b1f", 0.307, 0.278),
        "pearl": ("c9cbd2", 0.124, 0.563),
        "cold": ("8a8b91", 0.336, 0.031),
        "trim": ("282a30", 0.392, 0.331),
        "glass": ("09122a", 0.039, 0.12),
    }
    families.update(
        teal=("11696c", 0.22, 0.31),
        marine=("173444", 0.19, 0.35),
        oxide=("935131", 0.264, 0.274),
        chili=("a92715", 0.282, 0.23),
    )
    bag = defaultdict(list)
    faces = defaultdict(list)
    counts = defaultdict(int)

    def place(style, color, x, y, a, z=None, pitch=0.0, scale=1.0, near=False):
        if z is None:
            z = height(np.array(x), np.array(y)) - 0.035
        u = unit(np.array([cos(a), sin(a), pitch]))
        v = np.array([-sin(a), cos(a), 0.0])
        basis = np.stack([u, v, np.cross(u, v)]) * scale * 0.001
        for p in auto(style, near).items:
            key = p.mat if p.mat != "color" else color
            bag[key].append(p.v @ basis + [x, y, z])
            faces[key].append(as_tri(p.f) + counts[key])
            counts[key] += len(p.v)

    def parked():
        if layout is not None:
            for model, tint, x, y, a, size in layout:
                place(model, tint, x, y, a, -0.018, scale=size, near=True)
            return
        # Surveyed from the wheel hubs, outboard lamps and window corners in
        # views 10 to 14. The truck faces down the grade, opposite the saloon.
        place("saloon", "pale", -5.971, -13.336, 1.833, 0.428, -0.071, 1.0, True)
        place("pickup", "slate", -9.123, -12.713, -1.389, 0.392, 0.083, 0.983, True)
        place("cross", "black", -11.741, -13.21, 1.777, 0.394, -0.072, 1.021, True)
        # More distant traffic gives the glass and brightwork real reflections.
        place("pickup", "slate", 31.128, -7.254, 1.624, scale=1.032)
        place("pickup", "pale", 34.25, -6.578, 1.77)
        for j in [0, 1, 2, 3, 4, 5, 6, 7, 9, 12, 13, 14]:
            place(
                ["pickup", "cross", "saloon"][j % 3],
                ["black", "pale", "slate", "black", "white"][j % 5],
                -48.0 + 1.69 * sin(1.3 * j),
                -24.0 + j * 3.6,
                pi * 1.121,
            )
        for j in [2, 4, 5]:
            place(
                "cross" if j == 2 else "saloon",
                ["black", "white", "slate"][j % 3],
                -59.477,
                -7.84 + 4.21 * j,
                pi - 0.08,
            )
        place("saloon", "pale", -39.75, -1.94, -1.27)
        place("cross", "white", -38.29, -6.96, -1.355)

    parked()
    for k in bag:
        hexc, r, metal = families[k]
        a, tree, link, s = shader("Distant reflector · " + k)
        s.inputs["Base Color"].default_value = (
            *(np.frombuffer(bytes.fromhex(hexc), dtype="uint8") / 255.0) ** 2.2,
            1.0,
        )
        s.inputs["Roughness"].default_value = r
        s.inputs["Metallic"].default_value = metal
        if k in ("black", "pale", "slate", "stop", "white", "glass"):
            s.inputs["Coat Weight"].default_value = 0.41
            s.inputs["Coat Roughness"].default_value = 0.036
        if k in ("glass", "ink"):
            s.inputs["Specular IOR Level"].default_value = 0.316
        o = mesh(
            "Forecourt reflections · " + k,
            np.vstack(bag[k]).tolist(),
            np.vstack(faces[k]).tolist(),
            rig,
        )
        o.data.materials.append(a)
        o.visible_camera = mats["siding"].get("show", True)
        o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), "?"))
        mats["parked_" + k] = a
