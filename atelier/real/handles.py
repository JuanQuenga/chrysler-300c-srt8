"""MNC bright door pulls. Dimensions and radii from pullmap, gripfit and loose parts.
The plated fixed end curves into the well. Only the driver's pull takes a key.
"""

from forge import *
from sheet import sheet, surface_normal
from sides import side, crown
from scipy.interpolate import PchipInterpolator

# Station along the door, inner and outer standoff, half height, rise.
free = [
    [-123.65, -7.1, 1.65, 6.3, 6.3],
    [-122.7, -7.1, 3.27, 9.46, 6.3],
    [-120.35, -7.1, 5.46, 11.84, 6.1],
    [-116.31, -6.5, 8.38, 12.8, 6.1],
    [-109.4, -5.8, 12.47, 13.19, 6.61],
    [-101.0, -4.6, 16.21, 13.39, 7.46],
    [-92.0, -2.94, 18.86, 13.49, 8.18],
    [-85.0, 0.38, 19.99, 13.65, 8.79],
    [-79.0, 5.57, 20.92, 13.72, 9.32],
    [-72.0, 8.29, 21.73, 13.82, 9.9],
    [-62.0, 9.61, 22.72, 14.0, 10.31],
    [-44.0, 10.46, 24.05, 14.14, 10.92],
    [-16.0, 10.5, 24.79, 14.32, 11.2],
    [5.0, 10.14, 24.88, 14.43, 11.18],
    [26.0, 8.4, 24.53, 14.62, 10.96],
    [38.0, 4.6, 24.03, 14.75, 10.8],
    [47.0, -2.9, 23.7, 14.89, 10.57],
    [53.0, -8.07, 23.49, 14.93, 10.39],
    [61.42, -10.2, 23.0, 15.03, 10.02],
    [62.97, -10.2, 22.97, 15.035, 9.96],
    [63.85, -10.0, 22.74, 14.85, 9.95],
    [64.2, -9.9, 21.91, 14.18, 9.92],
]
fixed = [
    [66.49, -10.0, 21.18, 14.27, 9.89],
    [66.81, -10.15, 22.51, 14.91, 9.83],
    [67.72, -10.28, 22.69, 15.19, 9.77],
    [69.21, -10.28, 22.67, 15.26, 9.67],
    [75.42, -9.6, 22.26, 15.3, 9.39],
    [85.47, -8.36, 21.1, 15.23, 8.67],
    [95.46, -7.89, 19.6, 15.19, 7.6],
    [102.54, -7.66, 18.27, 15.0, 6.83],
    [108.8, -7.5, 16.61, 14.3, 6.41],
    [114.0, -7.45, 14.51, 13.11, 6.32],
    [117.61, -7.44, 12.03, 11.95, 6.28],
    [119.38, -7.42, 9.24, 10.1, 6.27],
    [120.31, -7.4, 6.3, 7.95, 6.26],
    [120.73, -6.7, 2.41, 5.93, 6.24],
]


# Convex presentation face and small lower turnover into the hollow grip.
def outer(t):
    h = t * t
    return 1.0 - 0.085 * h - 0.025 * h * h - 0.06 * h**5 - 0.124 * h**12


def shape():
    t = ls(33, -1, 1)
    visible = uv(outer(t), t)
    inside = [
        [0.682, 1.023],
        [0.623, 1.031],
        [0.563, 1.034],
        [0.415, 1.031],
        [0.259, 1.011],
        [0.162, 0.983],
        [0.087, 0.92],
        [0.034, 0.802],
        [0.008, 0.65],
        [0.0, 0.392],
        [0.0, 0.0],
        [0.004, -0.44],
        [0.023, -0.693],
        [0.06, -0.824],
        [0.116, -0.917],
        [0.22, -0.986],
        [0.42, -1.02],
        [0.58, -1.026],
        [0.674, -1.019],
    ]
    return np.vstack([visible, inside])


class Casting:
    def __init__(self, cx, control):
        d = np.asarray(control)
        self.cx = cx
        self.heel = 0.835 if control is free else -0.835
        self.cross = PchipInterpolator(d[:, 0], d[:, 1:])
        station = ls(37, -130.0, 130.0)
        c = crown(cx + station)
        self.rail = CubicSpline(station, side(c[:, 0], c[:, 2], False))
        self.x = seq(*(ls(max(3, int((e - a) * 0.51)), a, e) for a, e in zip(d[:-1, 0], d[1:, 0])))

    def locate(self, x, frac, t):
        a, b, h, z = split(self.cross(x))
        v = self.rail(x)
        z = z + 0.64 - 0.63 * (x / 122.0) ** 2
        # Diagonal parting line that curls inward toward the skin on the reference.
        curve = step(43.0, 63.0, x) * step(86.0, 68.0, x)
        heel = curve * (-12.87 * step(0.946, 0.277, frac) + self.heel - 1.18 * t)
        end = step(-38.0, -119.0, x) + step(8.0, 92.0, x)
        shoulder = step(-0.29, 0.97, t)
        fold = step(0.918, 0.222, frac) * end * step(6.8, 16.0, b - a)
        rise = 1.57 * step(10.0, -4.0, x) * end
        z = z + rise + 0.37 + 2.72 * end * shoulder - 0.28 * t
        z -= fold * (3.59 + 0.62 * step(-35.0, 30.0, x) - 3.53 * shoulder)
        u = t * h
        depth = b - a
        fac = step(0.52, 0.8, frac)
        width = depth + (np.clip(depth, 12.0, 17.4) - depth) * fac
        fore = step(-66.0, -109.0, x)
        face = (1.0 - frac) * width - 0.011 * fore * t * t * width * fac
        dy = (
            b
            - face
            - (0.213 + 0.131 * fore) * u
            - 0.41 * t * t
            + 0.44 * end * step(109.0, 122.0, abs(x))
        )
        return v + xyz(heel, dy, z + u)

    def field(self, vec):
        x, z = split(vec)
        return self.locate(x, outer(z / 15.0), z / 15.0)

    def mount(self, m, key=False):
        f, t = split(shape())
        q = self.locate(col(self.x), f, t)
        guide = q - np.mean(q, 1, keepdims=True)
        N = gridnorm(q, (False, True))
        # The outer sheet can be cut independently of the underside of the casting.
        L, R = 3, 29
        if key:
            start = np.where(self.x >= 69.21)[0][0]
            end = np.where(self.x <= 106.0)[0][-1]
            for sub in [slice(0, start + 1), slice(end, None)]:
                m.grid("chrome", q[sub], guide[sub], (False, True), N[sub])
            sl = slice(start, end + 1)
            a = self.x[sl]
            xz = uv(a[:, None], (15 * t[L : R + 1])[None, :])
            border = np.vstack((xz[:-1, 0], xz[-1, :-1], xz[:0:-1, -1], xz[0, :0:-1]))
            outside = np.r_[R : len(f), 0 : L + 1]
            m.grid("chrome", q[sl, :][:, outside], guide[sl, :][:, outside], N=N[sl, :][:, outside])
            p = np.array([87.64, 0.0])
            c = ls(96, 0.0, pi * 2, True)
            v = uv(cos(c), sin(c))
            ring = p + 11.87 * v
            sheet(m, "chrome", self.field, border, [ring], density=1.83, hint=Y, exclusion=0.13)
            origin = self.field(p[None])[0]
            # The rolled bore edge blends the face slope into a cylindrical lock seat.
            pt = self.field(ring)
            axis = unit(np.array([0.153, 1.0, 0.219]))
            u = unit(X - axis * axis[0])
            k = cross(u, axis)
            rad = cos(c)[:, None] * u + sin(c)[:, None] * k

            def circle(r, h):
                return origin + r * rad + axis * h

            m.grid(
                "chrome",
                np.stack(
                    [
                        pt,
                        self.field(p + 11.48 * v) - 0.06 * Y,
                        circle(11.125, -0.29),
                        circle(10.845, -0.711),
                        circle(10.773, -1.281),
                        circle(10.773, -8.3),
                    ]
                ),
                np.broadcast_to(-rad, (6, len(rad), 3)) + 0.3 * Y,
            )
            m.cylinder("gunmetal", origin - 6.2 * axis, axis, 10.62, 4.38, 56, 0.48)
            m.cylinder("satin", origin - 3.47 * axis, axis, 9.58, 2.09, 72, 0.62)
            m.spin(
                "chrome",
                origin,
                axis,
                [(9.52, -2.49), (9.711, -1.61), (9.365, -1.238), (8.94, -1.158), (8.46, -1.477)],
                68,
            )
            m.block("darksteel", origin - 1.29 * axis, [3.2, 12.36, 0.61], 0.29, axis, k)
            m.block("black", origin - 1.014 * axis, [2.57, 11.9, 0.205], 0.1, axis, k)
            m.block("satin", origin - 0.92 * axis + 0.78 * u, [0.54, 9.96, 0.168], 0.08, axis, k)
        else:
            m.grid("chrome", q, guide, (False, True), N)
        for a, s in [(0, -1), (-1, 1)]:
            m.disk("chrome", q[a], s * X)
        return q


def pull(m, cx, lock=False):
    a = Casting(cx, free).mount(m)
    b = Casting(cx, fixed).mount(m, lock)
    centers = np.mean(np.stack([a[-1], b[0]]), axis=1)
    inner = np.stack([a[-1], b[0]]) - centers[:, None, :]
    m.grid("black", centers[:, None, :] + 0.942 * inner, inner, (False, True))
    # Thin rubber insulators at both pedestals.
    from pockets import center
    from sheet import splitline

    for x, w, h, bevel in [(-103.0, 39.0, 29.71, 7.12), (87.44, 65.2, 34.73, 8.49)]:
        base = crown(cx)
        path = rounds(w, h, bevel, 14)
        path = splitline(path, 2.68, True)

        def lip(a, b):
            u = x + path[:, 0] * (1 - 2 * a / w)
            z = (
                path[:, 1] * (1 - 2 * a / h)
                + center(u)
                + base[2]
                + u * (0.036 if cx < 3e3 else 0.022)
            )
            return side(u + cx, z) + Y * b

        layers = [
            lip(d, y)
            for d, y in [
                (0.0, -0.82),
                (0.01, 0.225),
                (0.14, 0.612),
                (0.376, 0.798),
                (0.731, 0.826),
                (1.24, 0.771),
                (1.62, 0.38),
                (1.71, -1.12),
            ]
        ]
        m.grid("seal", np.stack(layers), Y, (False, True))
