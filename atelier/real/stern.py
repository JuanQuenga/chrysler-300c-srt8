"""LX deck lid, end panel and rear quarters. Stations constrained by the tail lamps."""

from forge import *
from draft import issue
from canopy import back, sill
from lamps import lamp
from sides import aft

BREAK = 825.0
HEM = 724.13


def hinge(u):
    # At the base of the backlight the lid begins inside the rear pillars.
    return back(u * 0.93, 0)


from blade import height as elevation


def base_lip(u):
    a = u * u
    return xyz(4810.7 - 101.7 * a, 665.5 * u, 1105.6 - 39.3 * a)


def lip(u):
    return base_lip(u) + Z * col(elevation(u, 1.0))


def deck(u, v):
    # v follows the metal in the direction of the car, from glass to blade
    u, v = np.broadcast_arrays(u, v)
    p = mix(hinge(u), base_lip(u), v) + Z * col(elevation(u, v))
    # draw in after the gutter, then rise at the integral lip
    return p + xyz(
        -0.048 * (1 - u * u) * v * (1.0 - v),
        -3.35 * u * sin(pi * v),
        -(4.5 - 0.1 * u * u) * sin(pi * v)
        + 2.6 * (1.0 - u * u) * sin(pi * v) ** 2
        + 1.53 * u * u * sin(pi * v),
    )


REVEAL = 0.834


def lens_shoulder(u):
    # Forward edge of the triangular return on top of each pod. The joint
    # shares the deck gutter at one side and the crease of the wing at the other.
    a = deck(1.0, REVEAL)
    b = lamp(1.0, 1.0)
    return mix(a, b, u) + col(u * (1.0 - u)) * (3.7 * Z - 2.4 * X)


def quarter(u, v):
    # raked deck-to-wing joint beside the sloping trunk
    u, v = np.broadcast_arrays(u, v)
    d = deck(1, REVEAL * v)
    q = sill(linear(4205.0, 4586.0, v))
    a = mix(d, q, u)
    b = back(0.93 + 0.07 * u, 0) - mix(hinge(1.0), back(1.0, 0), u)
    c = lens_shoulder(u) - mix(deck(1.0, REVEAL), lamp(1.0, 1.0), u)
    return a + mix(b, c, v) + Z * col((u - u * u) * sin(pi * v) * 2.0)


def inside(z):
    v = clip((z - 733) / 330.0)
    for _ in range(3):
        v = clip((z - 733 - 3.3 * v**3) / 330.0)
    p = lamp(0.0, v)
    # The metal turns away below the crease and ends *in front* of the lens.
    # Treating the whole vertical side as one curve projects the deck hem
    # about 50 pixels too far down in the 25 close-up.
    t = clip((BREAK - z) / (BREAK - HEM))
    x = 4807.78 - 9.46 * t - 1.62 * t**6
    y = 635.12 - 12.97 * t
    return mix(p, xyz(x, y, z + 2.01 * t), step(828.1, 821.35, z))


# The lower deck face changes tangent where the upper clear strip terminates.
# Station value keeps that break level across the trunk.
ZTOP = 1105.6
spine = fn(
    [
        [711.0, 4847.0],
        [722.0, 4852.6],
        [724.13, 4854.56],
        [727.28, 4856.4],
        [737.0, 4859.84],
        [779.0, 4872.1],
        [809.0, 4880.6],
        [819.0, 4883.11],
        [822.5, 4883.79],
        [825.0, 4883.52],
        [829.0, 4882.9],
        [863.0, 4875.0],
        [920.0, 4858.3],
        [970.0, 4841.5],
        [1024.0, 4822.79],
        [1037.0, 4818.06],
        [1040.0, 4816.98],
        [1041.5, 4816.51],
        [1043.0, 4816.28],
        [1052.0, 4815.53],
        [1074.0, 4813.61],
        [1094.0, 4811.78],
        [1102.0, 4811.06],
        [1105.6, 4810.7],
    ]
)


def outerZ(z):
    return z - 39.3 * step(BREAK, ZTOP, z) * (0.60 + 0.4 * step(BREAK, ZTOP, z))


def trunk(u, z):
    u, z = np.broadcast_arrays(u, z)
    if (
        os.getenv("TRUNK_PRESS") == "1"
        or os.getenv("BOOT")
        or (A / "rear-crown.npy").is_file()
        and os.getenv("TRUNK_PRESS") != "0"
    ):
        from bootpress import press

        return press(u, z)
    outer = inside(outerZ(z))
    x = spine(z)
    y = outer[..., 1]
    # Upper stop lamp sits on the flatter strip of the lid. Its tangent
    # turns down toward the lamp recesses where both stampings meet.
    k = u * u
    crest = step(1038.0, 1045.0, z) * (z - 1041.5) * step(0.0, 1.0, (ZTOP - z) / 14.0)
    x += 0.187 * crest * k * step(0.87, 0.44, abs(u))
    return xyz(linear(x, outer[..., 0], u * u), u * y, linear(z, outer[..., 2], u * u))


def tx(y, h):
    y, h = np.broadcast_arrays(y, h)
    s = h * 1.0
    if (
        os.getenv("TRUNK_PRESS") == "1"
        or os.getenv("BOOT")
        or (A / "rear-crown.npy").is_file()
        and os.getenv("TRUNK_PRESS") != "0"
    ):
        u = y / 651.0
        for _ in range(13):
            q = trunk(u, s)
            u += (y - q[..., 1]) / 655.0
            s += h - q[..., 2]
        return trunk(u, s)
    for _ in range(4):
        q = inside(outerZ(s))
        u = y / q[..., 1]
        s += h - linear(s, q[..., 2], u * u)
    return trunk(u, s)


def deckjoint(u):
    return trunk(u, HEM)


def inspect():
    t = ls(121)
    curves = {
        (46, 242, 249): [
            lip(t),
            hinge(t),
            deck(1.0, t),
            trunk(1.0, ls(105, HEM, ZTOP)),
            trunk(t, HEM),
            lamp(1.0, t),
            lamp(t, 0.0),
            lamp(t, 1.0),
        ],
        (240, 218, 55): [trunk(t, BREAK), tx(ls(34, -108, 108), 1074), tx(ls(34, -238, 238), 987)],
    }
    issue(curves, [9, 7, 23, 22, 6, 4], dst="boot", maxsize=(519, 285), cols=2, zoom=1.8)


def edge(m, rim):
    m.tube("gap", rim, 2.15, 9, axis=Z)


def build(m):
    # The trailing radius is tangent to both surfaces. Join the normals as well
    # as the positions so a reflected straight line stays continuous in a pan.
    us = seq(ls(141), [0.984, 0.99, 0.996, 0.998])
    radius = float(os.getenv("LIP_RADIUS", "8.65"))

    def upper(a, b):
        rim = 2.0 * step(0.989, 1.0, a)
        return deck(a, b) - col(rim) * Z

    def face(u, v):
        # Begin the raked side return before reaching the inner wall of the lens.
        r = 2.04 * step(0.989, 1.0, u) + 1.45 * step(727.0, HEM, v)
        return trunk(u, v) - col(r) * X

    end = 1.0 - radius / 457.0
    v1 = ZTOP - radius
    a, b = params(us, seq(ls(84, 0.0, end), [0.003, 0.008, 0.017, 0.028, end - 0.007, end - 0.002]))
    q = upper(a, b)
    z = seq(
        ls(45, HEM, v1),
        [
            724.68,
            725.23,
            726.05,
            728.65,
            731.0,
            741.0,
            818.0,
            821.0,
            823.0,
            825.0,
            828.0,
            830.0,
            1033.0,
            1037.0,
            1039.5,
            1040.75,
            1041.6,
            1042.3,
            1044.0,
            1047.0,
            1057.0,
            1086.0,
            v1 - 1.2,
            v1 - 2.4,
        ],
    )
    z = seq(z, ls(63, 825.0, 1041.5), [822.5, 824.3, 825.5, 826.1, 827.5, 829.3, 1060.0, 1076.0])
    u, v = params(us, z)
    back0 = face(u, v)
    start = q[:, -1]
    endface = back0[:, -1]
    dp = (upper(us, end + 0.0004) - upper(us, end - 0.0004)) / 0.0008 * radius / 457.0
    dq = (face(us, v1 - 0.04) - face(us, v1 + 0.04)) / 0.08 * radius
    t = ls(20)
    factor = float(os.getenv("ARC_SHAPE", "1.641"))
    turn = herm(start[:, None], endface[:, None], dp[:, None] * factor, dq[:, None] * factor, t)
    # Normal on the arc computed on the analytic cubic at each station.
    r = col(t)
    along = 6 * r * (1.0 - r) * (endface - start)[:, None] + factor * (
        (1.0 - r) * (1.0 - 3 * r) * dp[:, None] + r * (3 * r - 2.0) * dq[:, None]
    )
    nt = unit(cross(along, tangents(turn, 0, False)))
    nu = -gridnorm(q)
    nb = gridnorm(back0)
    nu[:, -1] = nt[:, 0]
    nb[:, -1] = nt[:, -1]
    nu[0, :, 1] = 0
    nt[0, :, 1] = 0
    nb[0, :, 1] = 0
    with m.group("Deck lid"):
        with m.mirror(False):
            m.grid("red", q, Z, N=nu)
            m.grid("red", back0, X, N=nb)
            m.grid("red", turn, X + Z, N=nt)
            # One recessed, continuous gasket follows the trunk gutter over the
            # radius. A pair of separate sweep endpoints would leave a hole here.
            joint = np.concatenate([q[-1], turn[-1, 1:-1], back0[-1, ::-1]])
            tan = tangents(joint, 0, False)
            axis = unit(cross(tan, Y))
            m.bridge("return", joint, joint - 5.35 * axis, Y)
            relief = step(830.0, 925.0, joint[:, 2])
            # Rubber section flattened along its contact with the aluminium door skin.
            a = ls(13, 0.0, 2.0 * pi, True)
            center = joint + col(0.48 + 0.24 * relief) * axis + 0.28 * Y
            seal = center[:, None] + col(1.01 * cos(a)) * axis[:, None] + col(2.49 * sin(a)) * Y
            m.grid("gap", seal, hint=seal - center[:, None], loop=(False, True))
            # Painted jamb between the lower folded edge and the acrylic pod.
            t = seq(ls(75), [0.267, 0.273, 0.278, 0.282, 0.97, 0.99])
            a = lamp(0.0, t)
            b = trunk(1.0, a[:, 2]) - 4.61 * X
            q = xyz(np.minimum(b[:, 0] - 3.1, a[:, 0] - 6.0), a[:, 1] - 1.27, a[:, 2])
            m.bridge("return", a - 1.59 * X + 0.32 * Y, q, -Y)
            m.bridge("gap", q, b - 1.61 * X, X - Y)
            m.band("return", back0[:, 0], -18.0 * X - 1.5 * Z)
            m.tube("gap", back0[:, 0] - 0.38 * X, 1.6, 8, axis=X)
            v = seq(ls(53), [0.973, 0.99, 0.996])
            U, V = params(seq(ls(21), [0.022, 0.044, 0.972, 0.986]), v)
            h = quarter(U, V)
            h -= col(1.55 * step(0.12, 0, U) + 1.7 * step(0.981, 1, V) * step(1.0, 0.88, U)) * Z
            m.grid("red", h, Z)
            m.tube("gap", h[:, -1] - 0.16 * Z, 1.72, 8)
            m.band("return", h[:, -1], -Z * 4)


if __name__ == "__main__":
    inspect()
