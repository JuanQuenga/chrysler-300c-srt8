"""World-space reflection test rig for the 25 outdoor cameras.

The two long elevations have different slopes, rib pitches and roof levels.
Solve them in metres from the 2010 walkaround. Their geometry is outside the
vehicle collections and is never written to the portable model.
"""

from yard import Facade, materials
from daylight import *
from math import pi, sin, cos
import os


def colors(mats):
    from workshop import paint

    samples = {
        "ivory": ("e5ddc6", 0.74),
        "pearl": ("e9e0cb", 0.754),
        "tan": ("d7c7a5", 0.588),
        "rake": ("70605b", 0.59),
        "brown": ("746259", 0.813),
        "coffee": ("634f4b", 0.65),
        "bracket": ("aba39a", 0.475),
        "lampbase": ("c6bba1", 0.637),
        "offwhite": ("eeece6", 0.698),
        "grain": ("d2d0c7", 0.742),
        "slateGrey": ("555565", 0.463),
        "honey": ("f9d04c", 0.458),
        "pipe": ("594841", 0.523),
        "brushed": ("b4afa0", 0.33),
        "grey": ("b9b9b8", 0.593),
        "tar": ("342f32", 0.823),
        "iron": ("5b5551", 0.36),
        "eave": ("ede7dc", 0.62),
        "line": ("34292a", 0.62),
        "shadowbox": ("272426", 0.92),
        "darkgap": ("11171f", 0.83),
        "umberGlass": ("221a1e", 0.23),
        "washed": ("dad6c7", 0.71),
        "corrugation": ("e3dbca", 0.756),
        "edgefold": ("dbd4be", 0.807),
        "storm": ("342b24", 0.454),
        "sandstone": ("a2968b", 0.895),
        "recess": ("111823", 0.23),
        "sash": ("161a24", 0.23),
        "glint": ("ced3d6", 0.216),
        "plank": ("a9a59a", 0.711),
        "weeping": ("928981", 0.815),
        "soot": ("66574a", 0.749),
        "moss": ("5b5345", 0.852),
        "undereave": ("cccac0", 0.754),
        "mild": ("ede7da", 0.613),
        "deckplate": ("847268", 0.83),
        "orangeRust": ("835537", 0.734),
        "porcelain": ("f8f5f0", 0.52),
        "bay8": ("dbd6c8", 0.72),
        "lightsteel": ("e0ded7", 0.635),
        "ribback": ("d9d4c8", 0.713),
    }
    for name, (rgb, rough) in samples.items():
        mats[name] = paint(
            "Yard • " + name,
            rgb,
            0.772 if name in ("brushed", "glint", "bracket") else 0.038,
            rough,
        )
    return mats


class Elevation(Facade):
    def __init__(self, rig, mats, side):
        k, b = (-0.1832458, 7.9648) if side == 1 else (0.20783, -15.221)
        super().__init__(rig, mats, k, b, side)
        self.pitch = 0.29675 if side == 1 else 0.22292
        self.apertures = []

    def level(self, x):
        return 0.00531 * x if self.side == 1 else -0.00403 * x

    def facet(self, key, *p):
        super().facet(key, *[(x, d, z + self.level(x)) for x, d, z in p])

    def label(self, text, color, x, d, z, w, h, bold=True):
        from emblem import glyphs
        from sheet import tri

        for c, g in glyphs(text, bold, False, "Liberation Sans", reduce=0.005):
            v, f = tri(c, g)
            for q in f:
                self.facet(color, *[(x + u * w * self.side, d, z + t * h) for u, t in v[q]])

    def tube(self, key, A, B, r, n=9, end=True):
        a = np.asarray(A)
        b = np.asarray(B)
        e = b - a
        e = e / np.linalg.norm(e)
        u = np.cross(e, [0.0, 0.0, 1.0] if abs(e[2]) < 0.94 else [0.0, 1.0, 0.0])
        u *= r / np.linalg.norm(u)
        v = np.cross(e, u)
        q = np.arange(n) * 2 * pi / n
        sec = np.cos(q)[:, None] * u + np.sin(q)[:, None] * v
        for j, t in enumerate(sec):
            self.facet(key, a + t, a + sec[j - 1], b + sec[j - 1], b + t)
        if end:
            self.facet(key, *(b + sec))

    def framing(self, x, r, z, t, d, w, color):
        for a, c in [(x - w, x), (r, r + w)]:
            self.box(a, c, z - w, t + w, d, 0.017, color)
        for a, c in [(z - w, z), (t, t + w)]:
            self.box(x, r, a, c, d, 0.017, color)

    def sheets(self, left, right, z, t):
        s = self.side
        k = self.pitch
        # The broad fold takes the screws. Small pairs of stiffening ribs sit
        # between the major ones only on the sunlit building.
        if s == 1:
            rib = [
                (-0.072, 0.0),
                (-0.051, 0.003),
                (-0.029, 0.031),
                (-0.024, 0.034),
                (0.006, 0.034),
                (0.011, 0.032),
                (0.036, 0.001),
                (0.087, 0.001),
                (0.098, 0.0041),
                (0.108, 0.0041),
                (0.119, 0.001),
                (0.157, 0.001),
                (0.168, 0.0044),
                (0.178, 0.0044),
                (0.189, 0.001),
                (0.22475, 0.0),
            ]
            phase = -0.053
            panel = [
                "ivory",
                "pearl",
                "ivory",
                "ivory",
                "ivory",
                "ivory",
                "pearl",
                "ivory",
                "ivory",
                "ivory",
                "ivory",
                "pearl",
                "ivory",
                "ivory",
                "pearl",
            ]
            bottom = 0.067
        else:
            rib = [
                (-0.064, 0.0),
                (-0.027, 0.0),
                (-0.011, 0.009),
                (-0.005, 0.011),
                (0.005, 0.011),
                (0.018, 0.0),
                (0.092, 0.0),
                (0.15892, 0.0),
            ]
            phase = 0.178
            panel = ["bay8", "bay8", "ribback", "bay8", "bay8", "ribback", "bay8"]
            bottom = 0.033
        start = int(np.floor((left - phase) / k)) - 1
        for j in range(start, int(np.ceil((right - phase) / k)) + 2):
            u = phase + j * k
            for ((a, c), (b, d)), key in zip(zip(rib, rib[1:]), panel):
                r0, r1 = u + a, u + b
                L = max(left, r0)
                R = min(right, r1)
                if R - L < 0.00001:
                    continue
                out = [(L, R, z, t)]
                for xx, yy, zz, tt in self.apertures:
                    if L >= yy or R <= xx:
                        continue
                    next = []
                    for x1, x2, k1, k2 in out:
                        if x2 <= xx or x1 >= yy or k2 <= zz or k1 >= tt:
                            next.append((x1, x2, k1, k2))
                            continue
                        if x1 < xx:
                            next.append((x1, xx, k1, k2))
                        if x2 > yy:
                            next.append((yy, x2, k1, k2))
                        if k2 > tt:
                            next.append((max(x1, xx), min(x2, yy), tt, k2))
                        if k1 < zz:
                            next.append((max(x1, xx), min(x2, yy), k1, zz))
                    out = next
                for xa, xb, za, zb in out:
                    da = c + (d - c) * (xa - r0) / (r1 - r0)
                    db = c + (d - c) * (xb - r0) / (r1 - r0)
                    self.facet(key, (xa, da, za), (xb, db, za), (xb, db, zb), (xa, da, zb))
            if s == 1 and left + 0.04 < u < right:
                for h in [z + 0.24, 1.29, 2.486, 3.503]:
                    if any(x < u < y and a < h < b for x, y, a, b in self.apertures):
                        continue
                    self.tube("bracket", (u - 0.013, 0.032, h), (u - 0.013, 0.043, h), 0.009, 6)
        self.box(left - 0.04, right + 0.038, t - 0.017, t + 0.081, 0.096, -0.72, "undereave")
        self.box(
            left - 0.132,
            right + 0.11,
            t - 0.027,
            t + 0.091,
            0.137,
            -0.216,
            "rake" if s == 1 else "brown",
        )
        self.box(left - 0.148, right + 0.127, t + 0.066, t + 0.103, 0.186, -0.204, "pipe")
        self.box(
            left - 0.133,
            right + 0.118,
            t - 0.037,
            t - 0.012,
            0.149,
            0.072,
            "bracket" if s > 0 else "storm",
        )
        self.box(
            left - 0.194,
            right + 0.227,
            t + 0.097,
            t + 0.131,
            0.213,
            -0.68,
            "rimmetal" if "rimmetal" in self.mats else "rake",
        )
        for x in [left, right - 0.115]:
            self.box(x, x + 0.117, z - 0.1, t + 0.098, 0.053, -0.22, "rake")
        if s == 1:
            for j in np.arange(left - 0.086, right + 0.119, 0.5933):
                self.facet(
                    "coffee",
                    (j, 0.193, t + 0.135),
                    (j + 0.028, 0.192, t + 0.171),
                    (j + 0.07, 0.192, t + 0.171),
                    (j + 0.09, 0.193, t + 0.135),
                )
                self.facet(
                    "rake",
                    (j + 0.028, 0.192, t + 0.171),
                    (j + 0.07, 0.192, t + 0.171),
                    (j + 0.07, -1.0, t + 0.322),
                    (j + 0.028, -1.0, t + 0.322),
                )

    def service(self, x, r, h, z=0.072, amount=0.336, color="brown"):
        self.apertures.append((x, r, z - 0.27, h))
        # The opening is recessed, so the sunlit corner casts its own shadow
        # across the door and the corrugated side reveals.
        a = 0.048 if self.side == 1 else 0.069
        self.box(x - a, x, z - 0.09, h + 0.046, 0.055, -amount - 0.04, "rake")
        self.box(r, r + a, z - 0.09, h + 0.046, 0.055, -amount - 0.04, "rake")
        self.box(x, r, h, h + 0.047, 0.055, -amount - 0.017, "rake")
        self.box(x - 0.076, r + 0.081, h + 0.034, h + 0.058, 0.101, -0.01, "bracket")
        self.flat(x, r, z - 0.133, h, -amount, "shadowbox")
        self.flat(x + 0.014, r - 0.014, z - 0.04, h - 0.037, -amount + 0.009, color)
        pitch = 0.418 if color == "brown" else 0.445
        for v in np.arange(z + 0.015, h - 0.024, pitch):
            self.box(
                x + 0.016,
                r - 0.016,
                v,
                v + 0.009,
                -amount + 0.011,
                -amount + 0.005,
                "coffee" if color == "brown" else "grey",
            )
            self.box(
                x + 0.016,
                r - 0.016,
                v + 0.009,
                v + 0.018,
                -amount + 0.012,
                -amount + 0.005,
                "bracket" if color == "brown" else "lightsteel",
            )
            for z0 in np.arange(v + 0.072, v + pitch - 0.006, 0.089):
                if z0 + 0.005 > h:
                    continue
                self.flat(
                    x + 0.017,
                    r - 0.017,
                    z0,
                    z0 + 0.005,
                    -amount + 0.012,
                    "rake" if color == "brown" else "grain",
                )
        self.flat(x + 0.018, r - 0.019, z - 0.068, z + 0.053, -amount + 0.016, "tar")
        self.box(x - 0.13, r + 0.13, z - 0.362, z + 0.009, 0.207, -amount - 0.053, "sandstone")

    def pane(self, x, r, z, t, shade="sash"):
        self.apertures.append((x, r, z, t))
        self.framing(x, r, z, t, 0.065, 0.052, "coffee")
        self.box(x, r, z, t, 0.018, -0.091, "shadowbox")
        self.flat(x + 0.037, r - 0.037, z + 0.053, t - 0.038, 0.023, "offwhite")
        self.flat(x + 0.092, r - 0.093, z + 0.117, t - 0.097, 0.026, shade)
        self.box(x - 0.056, r + 0.054, z - 0.043, z + 0.003, 0.119, -0.016, "eave")
        self.box(x - 0.086, r + 0.078, t + 0.019, t + 0.049, 0.099, -0.021, "bracket")
        self.box(x - 0.015, r + 0.009, z + 0.027, z + 0.058, 0.046, -0.004, "seal")
        if r - x > 0.65:
            self.box(r - 0.418, r - 0.376, z + 0.071, t - 0.04, 0.079, 0.021, "brushed")

    def entrydoor(self, x, r, z, t, caption=False):
        self.apertures.append((x, r, z - 0.133, t))
        self.box(x - 0.008, r + 0.008, z - 0.17, t + 0.04, -0.017, -0.082, "shadowbox")
        self.framing(
            x + 0.063,
            r - 0.065,
            z - 0.026,
            t - 0.062,
            0.061,
            0.072,
            "mild" if caption else "coffee",
        )
        self.flat(x + 0.073, r - 0.074, z, t - 0.077, 0.023, "ivory" if caption else "offwhite")
        self.box(x + 0.228, x + 0.401, z + 0.392, t - 0.209, 0.049, 0.024, "porcelain")
        self.flat(x + 0.245, x + 0.383, z + 0.415, t - 0.225, 0.051, "sash")
        if caption:
            self.label("ENTRANCE", "line", x + 0.707, 0.027, z + 1.627, 0.282, 0.058)
        for h in [z + 0.22, z + 1.094, t - 0.242]:
            self.tube("brushed", (r - 0.065, 0.06, h), (r - 0.065, 0.06, h + 0.104), 0.011)
        self.tube("brushed", (x + 0.128, 0.056, z + 0.946), (x + 0.128, 0.146, z + 0.946), 0.022)
        self.tube("glint", (x + 0.128, 0.139, z + 0.946), (x + 0.256, 0.141, z + 0.89), 0.014)
        self.box(x + 0.097, x + 0.138, z + 0.849, z + 1.06, 0.083, 0.044, "brushed")
        self.box(x - 0.106, r + 0.086, z - 0.344, z + 0.014, 0.236, -0.123, "sandstone")

    def gutter(self, x, z, t, d=0.146):
        for a, b, h, k in [
            (z, t - 0.32, d, d),
            (t - 0.32, t - 0.23, d, d + 0.117),
            (t - 0.23, t - 0.136, d + 0.117, d + 0.151),
            (t - 0.136, t, d + 0.151, d + 0.218),
        ]:
            w = 0.104
            for v in [-0.5, 0.5]:
                self.facet(
                    "pipe",
                    (x + v * w, h, a),
                    (x + v * w, h - 0.079, a),
                    (x + v * w, k - 0.079, b),
                    (x + v * w, k, b),
                )
            self.facet(
                "coffee", (x - w / 2, h, a), (x + w / 2, h, a), (x + w / 2, k, b), (x - w / 2, k, b)
            )
            self.facet(
                "rake",
                (x - w / 2, h - 0.079, a),
                (x + w / 2, h - 0.079, a),
                (x + w / 2, k - 0.079, b),
                (x - w / 2, k - 0.079, b),
            )
        for v in [z + 0.2, t - 0.476]:
            self.box(x - 0.064, x + 0.063, v, v + 0.058, d + 0.011, d - 0.104, "bracket")
        self.box(x - 0.058, x + 0.051, z - 0.026, z + 0.035, d + 0.186, 0.024, "pipe")

    def canopy(self):
        # Folded aluminium canopy above the pedestrian door. The side pieces and
        # little rolled valance cast a recognizable scalloped shadow.
        x0, x1 = 6.818, 8.57
        a = 0.047
        b = 0.958
        self.box(x0, x1, 3.069, 3.144, 0.139, 0.01, "tan")
        n = 18

        def p(s, t, z=0.0):
            return (x0 + (x1 - x0) * s - 0.162 * t, a + (b - a) * t, 3.077 - 0.611 * t + z)

        for j in range(n):
            key = "pipe" if j in (1, 16) else "tan"
            for l, r, h, h1 in [
                (0.0, 0.13, 0.0, 0.032),
                (0.13, 0.89, 0.032, 0.032),
                (0.89, 0.99, 0.032, 0.0),
                (0.99, 1.0, 0.0, 0.0),
            ]:
                u, v = (j + l) / n, (j + r) / n
                self.facet(
                    "sandstone" if l == 0.89 else key,
                    p(u, 0, h),
                    p(v, 0, h1),
                    p(v, 1, h1),
                    p(u, 1, h),
                )
                self.facet(key, p(u, 1, h), p(v, 1, h1), p(v, 1, -0.127), p(u, 1, -0.127))
            poly = [
                p((j + t) / n, 1, -0.126 - 0.028 * sin(t * pi)) for t in np.linspace(0.0, 1.0, 7)
            ]
            self.facet(key, *poly)
        for i in [0.0, 1.0]:
            for j in range(7):
                w = j / 7.0
                v = (j + 1) / 7.0
                self.facet(
                    "tan", p(i, w), p(i, v), p(i, v, -0.76 + 0.611 * v), p(i, w, -0.76 + 0.611 * w)
                )
                self.tube("ivory", p(i, w, -0.751 + 0.611 * w), p(i, w), 0.012)
        self.tube("bracket", p(0.008, 1, -0.052), p(0.992, 1, -0.052), 0.019)

    def lighting(self, x, z):
        w = 0.146
        self.box(x - w, x + w, z, z + 0.168, 0.252, 0.013, "lampbase")
        self.box(x - w, x + w, z + 0.116, z + 0.174, 0.261, 0.041, "washed")
        self.box(x - w, x + w, z - 0.083, z, 0.257, 0.055, "shadowbox")
        self.flat(x - 0.138, x + 0.136, z - 0.01, z + 0.047, 0.259, "grain")
        self.box(x - 0.115, x + 0.118, z - 0.083, z - 0.065, 0.254, 0.112, "glint")

    def front(self):
        self.service(-4.876, -2.386, 2.182, 0.088, 0.336)
        self.service(10.194, 12.446, 2.177, 0.136, 0.306)
        self.service(16.877, 19.771, 2.953, 0.128, 0.256)
        self.entrydoor(7.124, 8.241, 0.092, 2.247, True)
        self.pane(-0.226, 0.255, 1.063, 2.25)
        self.pane(3.991, 4.471, 1.061, 2.253)
        self.pane(13.062, 14.706, 1.445, 2.179, "umberGlass")
        self.gutter(-7.766, 0.106, 3.648)
        self.gutter(4.922, 0.169, 3.701)
        self.gutter(15.334, 0.104, 3.651)
        self.gutter(21.598, 0.166, 3.67)
        self.lighting(4.089, 2.972)
        self.box(5.218, 5.459, 3.224, 3.576, 0.096, -0.014, "rake")
        self.box(5.224, 5.385, 3.256, 3.492, 0.223, 0.101, "tar")
        self.flat(5.242, 5.378, 3.282, 3.469, 0.225, "lightsteel")
        self.canopy()
        self.sheets(-8.009, 21.905, 0.067, 3.669)
        self.box(-8.0, 21.89, -0.24, 0.073, 0.045, -0.011, "sandstone")
        self.box(-8.0, 21.89, 0.072, 0.087, 0.058, 0.013, "brushed")
        for x, z in [(4.787, 3.84), (-7.183, 4.13)]:
            self.tube("brushed", (x, -0.47, 3.52), (x, -0.47, z), 0.052)
            self.tube("bracket", (x, -0.47, z), (x, -0.47, z + 0.108), 0.082)
            self.tube("glint", (x, -0.47, z + 0.109), (x, -0.47, z + 0.134), 0.085)
        self.tube("brushed", (5.876, -1.0, 3.634), (5.876, -1.0, 5.64), 0.021)
        for h in np.arange(4.66, 5.53, 0.247):
            self.tube("iron", (5.412, -1.0, h), (6.19, -1.0, h - 0.05), 0.009)
        self.facet(
            "rake",
            (-8.187, 0.043, 3.776),
            (22.21, 0.043, 3.776),
            (23.524, -7.66, 5.124),
            (-6.93, -7.66, 5.124),
        )
        self.make("Sunlit wall, 297 mm ribs")

    def back(self):
        self.service(-3.72, 0.288, 4.831, 0.638, 0.28, "lightsteel")
        self.service(1.779, 5.292, 3.643, 0.495, 0.138, "lightsteel")
        self.service(14.977, 19.6, 3.241, 0.19, 0.158, "lightsteel")
        self.service(20.754, 24.874, 4.853, 0.169, 0.253, "lightsteel")
        self.entrydoor(-7.946, -6.915, 0.632, 2.763)
        self.entrydoor(12.105, 13.073, 0.311, 2.45)
        self.pane(-5.877, -5.092, 1.864, 2.674)
        self.flat(-5.852, -5.11, 1.883, 2.65, 0.086, "slateGrey")
        self.flat(-5.771, -5.533, 1.955, 2.51, 0.087, "end")
        self.pane(13.528, 14.272, 1.516, 2.281)
        self.pane(-9.702, -9.264, 3.474, 4.707)
        for x in [-11.47, -9.96]:
            self.pane(x, x + 0.407, 1.6, 2.673)
        self.gutter(-3.803, 0.713, 4.886)
        self.gutter(7.168, 0.402, 4.907)
        self.lighting(17.05, 3.94)
        self.sheets(-12.741, 26.219, 0.059, 4.899)
        for x, r, z in [
            (-12.795, -3.773, 0.771),
            (0.35, 1.702, 0.715),
            (5.334, 8.616, 0.705),
            (8.61, 12.08, 0.428),
            (13.109, 14.917, 0.334),
            (19.654, 20.65, 0.344),
            (24.982, 26.23, 0.312),
        ]:
            self.box(x, r, -0.34, z, 0.062, -0.041, "rake")
        # Gabled roof above the shaded elevation.
        self.facet(
            "roofTile",
            (-12.913, 0.127, 5.046),
            (26.44, 0.127, 5.046),
            (27.65, -5.838, 7.443),
            (-11.21, -5.838, 7.443),
        )
        self.facet(
            "rake",
            (7.846, -5.835, 7.431),
            (27.632, -5.844, 7.438),
            (27.632, -5.849, 7.62),
            (7.846, -5.836, 7.62),
        )
        self.facet(
            "roofTile",
            (7.846, -5.836, 7.62),
            (27.632, -5.849, 7.62),
            (27.71, -6.284, 7.632),
            (7.92, -6.317, 7.631),
        )
        self.tube("brushed", (8.43, -7.313, 7.01), (8.43, -7.313, 8.749), 0.017)
        for x0 in [-0.42, 0.464]:
            self.tube("brushed", (8.43 + x0, -6.994, 7.564), (8.43, -7.313, 8.288), 0.01)
        for k in range(3):
            self.tube(
                "iron",
                (8.43 - 0.81, -7.313 - 0.085 * k, 8.773),
                (8.43 + 0.74, -7.313 - 0.085 * k, 8.764),
                0.009,
            )
        self.facet("storm", (-12.88, 0.123, 5.0), (-11.21, -5.838, 7.445), (-11.2, -5.857, 4.81))
        self.box(-12.883, -12.671, 0.51, 4.84, 0.119, -0.055, "storm")
        self.tube("iron", (-12.775, 0.8, 4.82), (-12.38, 0.01, 4.49), 0.041)
        # Weathering interrupts the overhead door seams.
        gen = np.random.default_rng(517)
        for _ in range(25):
            x = gen.uniform(-3.35, 0.149)
            z = gen.uniform(3.65, 4.511)
            w, h = gen.uniform(0.011, 0.059, 2)
            self.flat(x - w, x + w, z - h * 0.38, z, -0.26, "weeping")
        for j in range(4):
            z = 3.265 - j * 0.49
            self.flat(2.933, 2.976, z - 0.08, z + 0.086, -0.121, "weeping")
            self.flat(2.943, 2.966, z - 0.114, z + 0.009, -0.119, "soot")
        for k, let in enumerate("CUSTOMER"):
            self.label(let, "line", -7.224, 0.036, 2.593 - 0.106 * k, 0.073, 0.081)
        self.make("North bays, 223 mm ribs")


def buildings(rig, visible=True):
    mats = colors(materials(visible))
    mats["roofTile"] = tiles()
    Elevation(rig, mats, 1).front()
    Elevation(rig, mats, -1).back()
    from environs import surround

    surround(rig, mats, Facade)
    return mats


def tiles():
    # Asphalt shingle courses seen just over the roof in the profile shot.
    m, n, l, p = shader("Cedar brown roof deck")
    t = n.new("ShaderNodeTexCoord")
    v = n.new("ShaderNodeVectorMath")
    v.operation = "MULTIPLY"
    v.inputs[1].default_value = (2.6, 5.5, 6.0)
    l(t.outputs["Object"], v.inputs[0])
    u = n.new("ShaderNodeTexNoise")
    u.inputs["Scale"].default_value = 1.8
    u.inputs["Detail"].default_value = 3.9
    l(v.outputs[0], u.inputs[0])
    a = n.new("ShaderNodeValToRGB")
    for h, d, c in zip(
        a.color_ramp.elements,
        [0.314, 0.686],
        [(0.034, 0.026, 0.023, 1.0), (0.137, 0.086, 0.063, 1.0)],
    ):
        h.position = d
        h.color = c
    l(u.outputs[0], a.inputs[0])
    l(a.outputs[0], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.853
    return m
