"""Lower leg of the grille ring and the first 17 cm of the bumper below it.
The independent screw-hole and chrome-boundary fits are in basketedge.py.
The center of the molded bump is proud of the old return. Its tangents meet
the outer wings behind the 3 and 9 o'clock points on the grille.
"""

from forge import *

knots = np.array([0.5724082294424379, 0.613, 0.662, 0.706, 0.745, 0.807, 0.886, 1.0])
# Stations run around the grille from the side to the bottom center.
# x moves along the car, n runs across the chrome, dw alters the roll width.
offset = CubicSpline(
    knots,
    np.array(
        [
            [0.0, -2.18, -4.42, -5.76, -6.51, -10.03, -15.85, -17.21],
            [0.0, -1.11, -2.37, -2.62, -0.58, 0.68, 0.84, 0.89],
            [0.0, 1.39, 2.95, 3.87, 4.85, 5.44, 5.62, 5.66],
            [0.0, 1.03, 0.88, 0.05, -0.08, -2.18, -6.72, -8.93],
        ]
    ).T,
    bc_type="clamped",
)


def shifts(v, du=0):
    v = np.asarray(v)
    return offset(v.clip(knots[0], 1.0), du) * col(v >= knots[0])


def apply(fn, v, nu, base):
    if np.asarray(v).max() < knots[0]:
        return base
    a, b, _, _ = split(shifts(v))
    t = fn(v, 1)
    n = unit(xyz(0.0, t[..., 2], -t[..., 1]))
    if nu == 0:
        return base + col(a) * X + col(b) * n
    if nu == 1:
        dx, dn, _, _ = split(shifts(v, 1))
        d = fn(v, 2)
        h = xyz(0.0, d[..., 2], -d[..., 1]) / col(norm(t[..., 1:]))
        return base + col(dx) * X + col(dn) * n + col(b) * (h - col(dot(h, n)) * n)
    return base


def fold(v, delta, d0):
    # A short return to the inside of the frame, below the lattice.
    fade = step(0.605, 0.77, v)
    a, b, w, c = split(shifts(v))
    return linear(delta, d0 + c - a, fade)


# Position changes relative to the grille seat. The parameter runs
# down the fascia. The channel face and blade are separate surfaces.
core = CubicSpline(
    [0.0, 15.0, 32.0, 58.0, 86.0, 119.0, 152.0, 166.0, 211.0],
    [0.0, -2.08, -3.4, -2.48, 0.38, 4.91, 10.77, 12.14, 13.26],
    bc_type="natural",
)


def lower(w, z, xx, xg, dz):
    # Shared upper edge and a shallow transverse crown. The registration
    # points are 177 mm apart and are *not* used as model attachment pads.
    d = dz.clip(0.0, 204.0)
    dose = step(136.0, 335.0, w)
    a = (
        xg
        + core(d)
        + step(121.0, 253.0, w) * (0.93 + step(0.0, 73.0, d) * 2.1) * step(0.0, 48.0, d)
    )
    return linear(a, xx, dose)
