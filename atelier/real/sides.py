"""Side skin evaluation, named stations and full three-dimensional panel cuts.
Each return, flare and adjacent door is evaluated on the same master sections.
"""

from forge import *
from strakes import shoulder, aperture, lower, upper, strip, lamp, WG, BG
from scipy.interpolate import CubicHermiteSpline
import triangle


def rail(P):
    return CubicSpline(np.asarray(P)[:, 0], np.asarray(P)[:, 1:], bc_type="natural")


def rspline(P):
    return CubicSpline(np.asarray(P)[:, 0], np.asarray(P)[:, 1:], bc_type="natural")


FR = 269.0
RR = 4586.0
# Inner boundary of the front wing. It meets the hood gap, A-pillar then the door frame.
# Continuous wing section under the folded hood corners. The shut line peels
# away from this reference toward the windshield, leaving a small painted wedge.
HEDGE = np.array(
    [
        [269, 706, 780],
        [282, 710.9, 795.5],
        [306, 716.2, 815.6],
        [366, 724, 845.7],
        [451, 731.24, 869.65],
        [560, 739.25, 890.16],
        [683, 747.25, 909.73],
        [841, 756.05, 929.02],
        [949, 761.25, 940.26],
        [1125, 768.85, 956.55],
        [1255, 773.4, 966.98],
        [1390, 777.1, 978.17],
        [1428, 778.5, 981.2],
    ],
    float,
)
hedge = rail(HEDGE)
bridge = rail(
    [
        [1428, 778.5, 981.2],
        [1479, 781.4, 984.16],
        [1528, 785.3, 984.91],
        [1566, 791, 984],
        [1610, 813.3, 979],
        [1646, 826.52, 973.23],
        [1667, 830.41, 970.08],
        [1677, 831.121, 969.216],
        [1680, float(aperture(1680.0, lower(1680.0))[1]), 969],
    ]
)
qedge = rail(
    [
        [3675, float(aperture(3675.0, lower(3675.0))[1]), 1044],
        [3780, 796, 1051],
        [3930, 762, 1064],
        [4070, 718, 1079],
        [4205, 674, 1091],
        [4340, 685, 1088],
        [4455, 693, 1078],
        [4540, 717, 1069],
        [4586, 739, 1061],
    ]
)


def top(x):
    x = np.asarray(x)
    belt = lower(x)
    a = aperture(x, belt)
    p = np.where(
        col(x < 1428),
        hedge(x),
        np.where(col(x < 1680), bridge(x), np.where(col(x < 3675), a[..., 1:3], qedge(x))),
    )
    return xyz(x, p[..., 0], p[..., 1])


def crown(x):
    c = shoulder(x)
    return xyz(x, c[..., 1], c[..., 2])


# Floor, runout and sills
frontFloor = fn([[269, 183], [322, 180], [391, 177.5], [439.546, 174.825]])
floor = fn(
    [
        [1306.528, 175.02],
        [1470, 183.5],
        [1720, 186.8],
        [2350, 192.4],
        [3010, 199.7],
        [3350, 200.4],
        [3471.739, 191],
    ]
)
aftFloor = fn([[4352.82, 268.26], [4420, 274.5], [4540, 291.5], [4586, 296.89]])
sillZ = fn(
    [
        [1180, 253],
        [1305, 256],
        [1550, 260],
        [2200, 267.5],
        [2691, 272],
        [3200, 276.8],
        [3477, 279],
        [3560, 279.4],
    ]
)
# Depth from sill top, through the apex under the chrome strip to the handle crease.
midZ = fn(
    [
        [269, 460],
        [405, 496],
        [875, 549],
        [1430, 628],
        [1990, 650],
        [2670, 671],
        [3260, 679],
        [3860, 681],
        [4586, 695],
    ]
)
yBroad = fn(
    [
        [269, 795],
        [301, 818],
        [347, 840],
        [405, 856],
        [510, 868],
        [680, 879],
        [1030, 901],
        [1307, 913.8],
        [1550, 918.9],
        [2020, 924.8],
        [2460, 926.6],
        [2750, 926.1],
        [3030, 922.7],
        [3400, 913.2],
        [3790, 898],
        [4130, 884],
        [4315, 869.3],
        [4480, 853],
        [4586, 840],
    ]
)
# At the base of the doors, the tangent is already rolling back under the body.
yLoss = fn(
    [
        [269, 38],
        [379, 59],
        [575, 52],
        [1080, 45],
        [1400, 44.5],
        [1590, 44.3],
        [2090, 44.7],
        [2640, 45.8],
        [3380, 44.6],
        [3660, 42],
        [4160, 48],
        [4353, 48],
        [4586, 34],
    ]
)


def lower_y(x, z, c, sy):
    mid = midZ(x)
    b = yBroad(x)
    t = (z - mid) / (c - mid).clip(95)
    u = np.maximum(0.0, mid - z) / (mid - sillZ(x)).clip(95)
    k = step(930, 1480, x) * step(4150, 3370, x)
    a = linear(0.63 * t * t + 0.37 * t * t * t, t * t * (0.75 + 0.25 * t * t), k)
    v = b - (b - sy) * a
    q = linear(0.61 + 0.39 * u, 0.737 + 0.263 * u**4, k)
    return np.where(t > 0, v, b - yLoss(x) * u * u * q)


# Terminal sections from the front lamps to the air dam and the rear wrap to the valance.
frontTerminal = rspline(
    [
        [140, 281, 674],
        [172, 269, 719],
        [183, 269, 735],
        [193, 269, 744],
        [215, 269, 751],
        [248, 269, 759],
        [310, 269, 776],
        [393, 269, 786.2],
        [458, 269, 789.4],
        [497, 269, 789.8],
        [554, 269, 788.6],
        [605, 271, 782.3],
        [645, 274, 775],
        [681, 277, 764],
        [724, 275.3, 754],
        [752, 273, 741],
        [772, 270.5, 723.8],
        [780, 269, 706],
    ]
)
from valance import end as rearTerminal


def aft(z):
    p = rearTerminal(np.minimum(z, 735))
    v = (z.clip(733.0, 1061.2) - 733) / 330.0
    for _ in range(3):
        v = (z.clip(733.0, 1061.2) - 733 + 2 * v**3) / 330.0
    l = lamp(1, v)
    return np.where(col(z < 733), xyz(p[..., 0], p[..., 1], z), xyz(l[..., 0], l[..., 1], z))


def corner(z):
    p = frontTerminal(z)
    return xyz(p[..., 0], p[..., 1], z)


cheekSlope = fn(
    [
        [172, 0.494],
        [200, 0.50],
        [240, 0.47],
        [318, 0.445],
        [423, 0.429],
        [517, 0.439],
        [580, 0.462],
        [645, 0.50],
        [681, 0.57],
        [744, 0.55],
        [780, 0.36],
    ]
)


def cheek(x, z):
    p = corner(z)
    d = x - p[..., 0]
    return p[..., 1] + cheekSlope(z) * d - (0.00105 + 0.00038 * step(348.0, 477.0, z)) * d * d


def lip_line(x):
    return 250.75 + 1.05 * gauss((x - 364.0) / 58.0) - 2.05 * step(374.0, 444.0, x)


def sill_edge(d):
    return (
        2.52 * gauss((d + 2.76) / 3.27)
        - 1.53 * gauss((d - 1.19) / 1.85)
        + 1.03 * gauss((d + 8.0) / 11.0)
    )


def nominal(x, z):
    x, z = np.broadcast_arrays(x, z)
    _, ys, c = split(crown(x))
    _, yw, h = split(top(x))
    t = ((z - c) / (h - c).clip(5)).clip(-0.1, 1.15)
    # Controlled arris radius along the door line. The sheet changes slope over 10 mm.
    r = step(1340, 1620, x) * (1 - step(3680, 4140, x))
    w = step(327, 570, x) * (1 - step(1320, 1575, x))
    aftw = step(3675, 4160, x)
    # A rounded horizontal return precedes the belt molding. The last 8 mm
    # roll into the chrome strip and the main face retains a much shallower slope.
    s = 0.514 + 0.041 * step(1620.0, 2200.0, x)
    ramp = step(1495.0, 1750.0, x) * step(3960.0, 3640.0, x)
    q = linear(0.198, 0.315, ramp)
    fracDoor = t * (s + (1.0 - s - q) * t + q * t**9)
    fracBonnet = t * (0.355 + t * (0.16 + t**3 * 0.485))
    fracBoot = t * (0.48 + 0.52 * t**2)
    frac = linear(linear(fracBonnet, fracDoor, step(1300, 1670, x)), fracBoot, aftw)
    a = ys + (yw - ys) * frac
    b = lower_y(x, z, c, ys)
    radius = 7.0 + 15.0 * w
    delta = z - c
    y0 = linear(b, a, step(-radius, radius, delta))
    # The lips either side of the nose and tail are the same points the bumper skins use.
    fz = z - (h - 780.0) * step(640, h, z)
    az = z - (h - 1061.0) * step(951, h.clip(994.0), z)
    fc = corner(fz.clip(max=780.4))
    ac = aft(az)
    k = step(390, 269, x)
    l = step(4400, 4586, x)
    xx = x + (fc[..., 0] - 269) * k + (ac[..., 0] - 4586) * l
    # blend to measured terminal profile without flattening the runout in plan
    ya = corner_y_base(fz, False)
    yb = corner_y_base(az, True)
    y0 += (fc[..., 1] - ya) * k + (ac[..., 1] - yb) * l
    return xyz(xx, y0, z)


def corner_y_base(z, at_rear):
    xx = 4586.0 if at_rear else 269.0
    ys, c = _terminal[at_rear][:2]
    yw, h = _terminal[at_rear][2:]
    t = clip((z - c) / (h - c))
    a = ys + (yw - ys) * (
        t * (0.48 + 0.52 * t**2) if at_rear else t * (0.355 + 0.16 * t + 0.485 * t**4)
    )
    b = lower_y(xx, z, c, ys)
    # Match the rounded break in the base section at both terminal curves.
    dt = np.clip((z - c) / (h - c), -0.1, 1.15)
    u = dt * (0.48 + 0.52 * dt**2) if at_rear else dt * (0.355 + 0.16 * dt + 0.485 * dt**4)
    return linear(b, ys + (yw - ys) * u, step(-7, 7, z - c))


_terminal = {r: np.r_[crown(x)[1:], top(x)[1:]] for r, x in [(True, RR), (False, FR)]}


class Arch:
    def __init__(self, control, num):
        p = np.array(control, float)
        self.p = p
        self.num = num
        t = arc(p[:, [0, 2]])
        self.curve = CubicSpline(t, p, bc_type="natural")
        self.k = ls(1025)
        self.full = self.curve(self.k)
        self.tree = cKDTree(self.full[:, [0, 2]])
        self.length = float(norm(np.diff(self.full[:, [0, 2]], axis=0)).sum())

    def at(self, t, d=0):
        p = self.curve(t)
        a = unit(self.curve(t, 1)[..., [0, 2]])
        return p[..., [0, 2]] + a[..., ::-1] * [-1.0, 1.0] * col(d)

    def nearest(self, query):
        t = self.k[self.tree.query(query)[1]]
        for _ in range(3):
            p = self.curve(t)[..., [0, 2]]
            tangent = self.curve(t, 1)[..., [0, 2]]
            curve = self.curve(t, 2)[..., [0, 2]]
            t = clip(
                t
                + dot(query - p, tangent)
                / (dot(tangent, tangent) - dot(curve, query - p)).clip(1e5)
            )
        p = self.curve(t)
        a = unit(self.curve(t, 1)[..., [0, 2]])
        d = dot(query - p[..., [0, 2]], a[..., ::-1] * [-1, 1])
        return p, t, a, d

    def flare(self, x, z, y):
        q, t, tan, d = self.nearest(uv(x, z))
        a = tan[..., 0].clip(0, 1)
        front = self.num == 0
        w = step(400, 700, z)
        f = step(350, 740, z)
        base = 26.0 + 8.0 * f
        # The rolled lip includes its own thickness, then a planar land and wide blend.
        dz = tan[..., 0]
        dx = -tan[..., 1]
        slope = (0.062 + 0.104 * step(530, 225, z)) * dz + dx * (0.045 if front else -0.031)
        slope -= 0.185 * step(546, 735, z)
        land = q[..., 1] + slope * d + 1.65 * (1.0 - np.exp(-d.clip(0) / 1.7))
        k = step(216.0, 865.0, x) * (1.0 - step(4200.0, 4510.0, x))
        depth = (128 + 38 * w) * (1 - 0.21 * step(610, 351, x))
        if front:
            depth = depth * (1 - 0.26 * step(1050, 750, x) * a)
        # Keep the hood, deck edge and longitudinal corners exact.
        factor = 1.0 - smoother(base * 0.70, depth, d)
        factor *= step(269, 400, x) * (1 - step(4400, 4586, x))
        factor *= 1 - step(38, 0, top(x)[..., 2] - z)
        return linear(y, land, factor)

    def tAtZ(self, z, end=False):
        from scipy.optimize import brentq

        return brentq(lambda t: self.curve(t)[2] - z, *((0.55, 1) if end else (0, 0.45)))


arches = [Arch(p, i) for i, p in enumerate(json.load(open(A / "fender.json")))]
_lower_lips = []
for _a, _subset in zip(arches, [slice(0, 406), slice(-1, -407, -1)]):
    _p = _a.full[_subset]
    _lower_lips.append(CubicSpline(_p[:, 2], _p[:, :2], bc_type="natural"))


def fair_wall(x, z, y):
    for j, mask in enumerate([(x < 555) & (z < 608), (x > 4270) & (z < 638)]):
        if not mask.any():
            continue
        v = z[mask]
        u = x[mask]
        x0, y0 = split(_lower_lips[j](v))
        w = (u - x0) / ((RR if j else FR) - x0)
        k = step(0.005, 0.055, w) * step(638 if j else 608, 386 if j else 437, v)
        v1 = (aft(v) if j else corner(v))[:, 1]
        if j:
            a = w * (0.28 + w * (1.54 - 0.82 * w))
            a = linear(a, w, 0.21)
        else:
            a = w * (0.18 + 0.82 * w)
        y[mask] = linear(y[mask], linear(y0, v1, a), k)
    return y


def side(x, z, dimples=True, soften=True, form=True):
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    q = nominal(x, z)
    y = q[..., 1].copy()
    for a, X0, X1 in [(arches[0], 268, 1501), (arches[1], 3277, 4587)]:
        sel = (x > X0) & (x < X1)
        if np.any(sel):
            y[sel] = a.flare(x[sel], z[sel], y[sel])
    y = fair_wall(x, z, y)
    pick = (x >= 269) & (x < 1468.0)
    if pick.any():
        from wings import wing

        u = x[pick]
        d = z[pick] - lip_line(u)
        # The bumper skin above the crease is plain at the joint. Ease into the groove.
        joint = linear(1.0, step(269.0, 283.0, u), step(-1.4, -0.2, d))
        y[pick] = wing(u, z[pick], y[pick]) + sill_edge(d) * step(443.0, 419.0, u) * joint
    pick = x >= 3284.0
    if pick.any():
        from quarters import body

        y[pick] = body(x[pick], q[pick], y[pick])
    if not os.environ.get("BASE_DOORS"):
        from doorfield import delta, roll

        y += delta(x, z) + roll(x, z)
    if pick.any():
        from shoulder import correction

        y += correction(x, z, y)
        if soften and not os.environ.get("BASE_SHOULDER"):
            from shoulder import round_waist

            round_waist(x, z, y)
        import flared

        flared.apply(x, z, y)
        import cove

        cove.apply(x, z, y)
    if form and (x < 1612.0).any():
        import fenderform

        fenderform.apply(x, z, y, q[..., 0])
    if dimples:
        from pockets import press

        press(x, z, y)
    q[..., 1] = y
    q[..., 2] += (
        3.88
        * gauss((q[..., 0] - 4661.0) / 96.0)
        * step(355.0, 303.0, q[..., 2])
        * step(4361.0, 4471.0, q[..., 0])
    )
    return q


def sn(x, z, eps=0.038):
    return unit(cross(side(x, z + eps) - side(x, z - eps), side(x + eps, z) - side(x - eps, z)))


def sp(p):
    return side(p[..., 0], p[..., 1])


def width_check():
    for x in [
        269,
        300,
        385,
        425,
        570,
        865,
        1180,
        1420,
        1800,
        2460,
        2540,
        2960,
        3315,
        3580,
        3911,
        4200,
        4450,
        4586,
    ]:
        z = np.array(
            [
                180,
                250,
                300,
                400,
                500,
                590,
                670,
                740,
                770,
                810,
                840,
                860,
                885,
                910,
                935,
                960,
                985,
                1020,
                1060.0,
            ]
        )
        q = side(x, z)
        print("%4d" % x, *["%4.0f" % w if b <= top(x)[2] else "   -" for b, w in zip(z, q[:, 1])])


if __name__ == "__main__":
    width_check()
