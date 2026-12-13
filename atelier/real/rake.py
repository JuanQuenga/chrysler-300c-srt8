"""Tangent observations for the rear wheel opening.

The horizontal eave of the real garage is a measured 3D line, so we know
a plane containing each observed specular ray. Fit the derivatives of the
quarter panel so the reflected ray lies in this plane. Positions remain
constrained by the arch lip, body crease, door and light intersections.
"""

from forge import *
from sides import arches, nominal, crown
from optics import position, load_cameras
from scipy.interpolate import UnivariateSpline

F = np.arange(33, 78, 2) / 100.0
UP = {
    12: [
        0,
        0,
        114,
        117,
        121,
        125,
        127,
        128,
        128,
        128,
        128,
        127,
        126,
        126,
        125,
        124,
        122,
        119,
        115,
        110,
        106,
        98,
        93,
    ],
    13: [
        0,
        0,
        99,
        105,
        111,
        122,
        124,
        126,
        128,
        128,
        126,
        126,
        126,
        124,
        125,
        125,
        123,
        119,
        117,
        111,
        104,
        102,
        0,
    ],
    14: [
        0,
        106,
        112,
        115,
        120,
        124,
        127,
        129,
        129,
        129,
        128,
        127,
        126,
        125,
        124,
        123,
        120,
        119,
        115,
        110,
        107,
        103,
        97,
    ],
    15: [
        0,
        0,
        102,
        108,
        113,
        0,
        121,
        123,
        125,
        125,
        125,
        0,
        124,
        123,
        121,
        119,
        116,
        114,
        111,
        0,
        0,
        0,
        0,
    ],
}
LOW = {
    12: [0, 0, 42, 43, 47, 46, 45, 43, 42, 41, 40, 40, 39, 39, 39, 39, 39, 39, 38, 0, 0, 0, 0],
    13: [0, 0, 39, 41, 44, 45, 44, 43, 42, 42, 41, 41, 41, 42, 42, 42, 42, 43, 43, 44, 52, 0, 0],
    14: [0, 39, 39, 40, 43, 43, 0, 41, 40, 37, 39, 38, 38, 39, 39, 39, 39, 39, 39, 40, 42, 0, 0],
    15: [0, 0, 38, 39, 43, 44, 43, 42, 41, 40, 40, 40, 39, 40, 41, 41, 42, 42, 45, 0, 0, 0, 0],
}


def eave(i, q, n):
    slope = (3837.0 - q[:, 2]) / (7964.8 - q[:, 1] - 0.1832458 * q[:, 0])
    h = xyz(-0.1832458 * slope, -slope, 1.0)
    e = unit(position(load_cameras("fit-cameras")[i]) - q)
    c = dot(e, h)
    # normal proportional to [-dy/dx,1,-dy/dz]
    f = 2.0 * dot(h, n) * dot(e, n) - c * dot(n, n)
    grad = 2.0 * (h * col(dot(e, n)) + e * col(dot(h, n)) - n * col(c))
    d = -grad[:, [0, 2]]
    rhs = dot(d, -n[:, [0, 2]]) - f
    return d[:, 0] / norm(d), d[:, 1] / norm(d), rhs / norm(d)


def add(surface, patch, h=25.18):
    a = arches[1]
    for hi, data in enumerate([LOW, UP]):
        for i, row in data.items():
            v = np.array(row)
            ok = v > 0
            r = F[ok]
            t = ls(93, r[0], r[-1])
            d = UnivariateSpline(r, v[ok], s=len(r) * 1.37)(t)
            x, z = split(a.at(t, d))
            base = uv(x, z)
            q = xyz(x, patch(base), z)
            N = xyz(-patch(base, nu=(1, 0)), 1.0, -patch(base, nu=(0, 1)))
            u, w, g = eave(i, q, N)
            s = step(0.338, 0.41, t) * step(0.793, 0.704, t)
            surface.slope(x, z, u, w, g, h * (1.07 if not hi else 1.62) * s, "eave")
    # Shape restraint over the horizontal strip of reflected wall between the
    # sculpted arch and the handle crease. The reflection stays below the eave.
    x = ls(116, 3530.0, 4290.0)
    yy, z = split(crown(x)[:, 1:])
    for d, w, j in [(12.0, 18.0, -0.141), (22.0, 18.8, -0.128), (32.0, 14.1, -0.136)]:
        surface.slope(
            x,
            z - d,
            0.0,
            1.0,
            j + 0.029 * step(3890.0, 4280.0, x),
            step(3530.0, 3820.0, x) * step(4290.0, 4053.0, x) * w,
            "horizon",
        )
