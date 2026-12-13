"""Two articulated 550 mm hook-mount blades following the windscreen."""

from forge import *
from canopy import wind
from forming import cowl
from scipy.optimize import brentq


def blade_field(u0, k, sign):
    def path(a):
        u = u0 + k * a
        h = (-0.033 if sign > 0 else -0.026) + 0.012 * a * a + 0.007 * a * sign
        return u, h

    def field(a):
        u, v = path(a)
        q = wind(u, v)
        n = -normal(wind, u, v)
        t = unit(wind(*path(a + 0.0003)) - wind(*path(a - 0.0003)))
        return q, n, t, unit(cross(t, n))

    return field


def blank(m, mat, q, up, n, section):
    face = (
        q[:, None, :]
        + up[:, None, :] * section[None, :, 0:1]
        + n[:, None, :] * section[None, :, 1:]
    )
    rad = face - np.mean(face, axis=1, keepdims=True)
    m.grid(mat, face, rad, loop=(False, True))
    m.disk(mat, face[0], q[0] - q[1])
    m.disk(mat, face[-1], q[-1] - q[-2])


def wiper(m, sign):
    mid = 0.53 if sign > 0 else -0.262
    a = ls(115, -1, 1)

    def total(s):
        return np.sum(norm(np.diff(blade_field(mid, s, sign)(a)[0], axis=0)))

    k = brentq(lambda v: total(v) - 550.0, 0.18, 0.41)
    blade = blade_field(mid, k, sign)
    q, n, t, up = blade(a)
    blank(
        m,
        "seal",
        q,
        up,
        n,
        np.array(
            [
                [-0.62, -0.18],
                [0.62, -0.18],
                [1.0, 3.35],
                [4.2, 5.5],
                [4.1, 7.1],
                [-4.0, 7.1],
                [-4.0, 5.5],
                [-1.0, 3.35],
            ]
        ),
    )
    blank(m, "trim", q + 7.8 * n, up, n, rounds(12.4, 3.71, 1.0, 4))
    for c, r in [(-0.69, 0.274), (-0.186, 0.217), (0.25, 0.225), (0.729, 0.229)]:
        h = ls(18, -1, 1)
        p, v, l, d = blade(c + h * r)
        blank(m, "seal", p + v * col(11.0 + 6.0 * (1.0 - h * h)), d, v, rounds(8.44, 3.0, 0.97, 4))
        m.cylinder("gunmetal", p[9] - d[9] * 5.0 + 16.0 * v[9], d[9], 2.8, 10.0, 13, 0.63)
    h = ls(41, -1, 1)
    p, v, l, d = blade(0.696 * h)
    blank(m, "trim", p + v * col(15.8 + 7.3 * (1 - h * h)), d, v, rounds(9.64, 6.23, 1.24, 4))
    p, v, l, d = blade(0.0)
    hub = p + 23.2 * v
    m.block("matte", hub, [51.0, 14.0, 13.2], 3.1, v, -d)
    m.cylinder("darksteel", hub - d * 8.0, d, 3.2, 16.0, 16, 0.69)
    # Pivot is sheltered by the crown of the closed hood.
    uy = 0.049 if sign > 0 else -0.802
    origin = mix(cowl(uy), wind(uy, 0.0), 0.60) - Z * 22.0
    m.cylinder("seal", origin, Z, 23.0, 14.0, 23, 1.5)
    m.cylinder("darksteel", origin + 13.0 * Z, Z, 12.0, 12.0, 23, 1.3)
    m.cylinder("trim", origin + 21.0 * Z, Z, 17.0, 8.0, 24, 1.9)
    m.cylinder("gunmetal", origin + 28.0 * Z, Z, 7.0, 4.0, 12, 0.5)
    arm = origin + 22.0 * Z
    u = ls(74)
    path = cubic(
        [
            arm,
            mix(arm, hub, 0.13) + [6.0, -11.0, 6.0],
            mix(arm, hub, 0.29) + [16.0, -5.0, 7.0],
            mix(arm, hub, 0.52) + [9.0, 0.0, 4.0],
            hub - 82.0 * l + 4 * v,
            hub,
            hub + 25.0 * l - v,
        ]
    )(u)
    tangent = unit(np.gradient(path, axis=0))
    m0 = unit(cross(tangent, X - 0.47 * Z))
    m1 = unit(cross(m0, tangent))
    sz = linear(1.0, 0.624, step(0.06, 0.36, u))
    blank(m, "trim", path, m1 * col(sz), m0 * col(sz), rounds(21.0, 10.2, 2.0, 4))
    x0 = 17
    m.cylinder("gunmetal", path[x0] - m0[x0] * 7.0, m0[x0], 4.87, 14.0, 17, 0.3)


def build(m):
    with m.group("Lower windscreen seal"):
        m.panel("frit", wind, ls(107, -0.932, 0.932), ls(9, -0.058, 0.0), Z - 0.5 * X)
    for sign, tag in [(-1, "Driver"), (1, "Passenger")]:
        with m.group(tag + " wiper"):
            wiper(m, sign)


if __name__ == "__main__":
    m = Model()
    build(m)
    m.audit()
