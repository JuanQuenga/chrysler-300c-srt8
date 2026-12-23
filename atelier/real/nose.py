"""Projected trim lines and lens cut lines for the production 2010 US nose."""

from forge import *
from sides import corner, HEDGE, FR, cheek
from draft import issue
import grilleshoe
from scipy.interpolate import CubicHermiteSpline

# Inner to outer lamp joints. The top is also the forward hood edge.
HITOP = np.array(
    [
        [197.0, 435.0, 782.5],
        [208.0, 488.0, 783.6],
        [225.0, 551.0, 784.4],
        [245.0, 624.0, 784.7],
        [261.0, 678.0, 782.7],
        [269.0, 706.0, 780.0],
    ]
)
HILOW = np.array(
    [
        [168.0, 416.0, 630.2],
        [172.8, 431.0, 629.6],
        [189.5, 503.0, 630.1],
        [210.2, 578.0, 630.5],
        [215.3, 590.5, 628.4],
        [222.7, 612.0, 615.7],
        [244.5, 660.0, 603.8],
        [257.0, 698.0, 608.8],
        [269.3, 736.0, 633.1],
        [275.0, 756.0, 657.8],
        [277.0, 764.0, 681.0],
    ]
)
hi = cubic(HITOP)
lo = cubic(HILOW)


def inside(v):
    return xyz(
        168.0 + 29 * v - 6.2 * 4 * v * (1.0 - v),
        416 + 19 * v - 2.2 * 4 * v * (1 - v),
        630.2 + (782.5 - 630.2) * v,
    )


def outside(v):
    return corner(linear(681.0, 780.0, v))


def head(u, v):
    u, v = np.broadcast_arrays(u, v)
    l = lo(u)
    h = hi(u)
    base = mix(l, h, v)
    s0 = inside(v) - mix(lo(0), hi(0), v)
    s1 = outside(v) - mix(lo(1), hi(1), v)
    # Curved polycarbonate skin held to all four adjacent panels.
    return base + mix(s0, s1, u) - X * col(4 * v * (1 - v) * 4 * u * (1 - u) * 8.0)


def lampsight():
    u = ls(100)
    return [hi(u), lo(u), inside(u), outside(u)]


if __name__ == "__main__":
    issue(
        lampsight(), [0, 19, 20, 1, 17, 24], dst="frontlamps", maxsize=(345, 248), cols=3, zoom=2.3
    )
G0 = np.array(
    [
        [81.5, 0, 800],
        [85.2, 154.0, 797.4],
        [98.1, 295.8, 790.2],
        [106.2, 346.8, 782.6],
        [107.1, 361.6, 775.9],
        [105.3, 370.0, 763.4],
        [99.3, 373.9, 740.9],
        [85.3, 371.1, 688.1],
        [70.9, 361.6, 625.6],
        [59.8, 347.6, 576],
        [48.6, 328.9, 511.1],
        [42.7, 313.9, 483.5],
        [39.3, 291.0, 459.5],
        [36.4, 257.8, 441.8],
        [33.2, 197.9, 432.4],
        [30.7, 107.6, 426.5],
        [29.6, 0.0, 424.6],
    ]
)
G0k = arc(G0)
_grille = cubic(
    G0, bc=((1, Y * norm(np.diff(G0, axis=0)).sum()), (1, -Y * norm(np.diff(G0, axis=0)).sum()))
)


def grille(v, nu=0):
    p = _grille(v, nu)
    v = np.asarray(v)
    a = np.exp(-(np.minimum(12.0, v / 0.040) ** 2))
    if nu == 0:
        return grilleshoe.apply(_grille, v, 0, p + Z * col(8.1 * a))
    if nu == 1:
        return grilleshoe.apply(_grille, v, 1, p - Z * col(16.2 * v / (0.040**2) * a))
    return p


# Original coarse rail, retained to reproduce the first pass of bonnetseam.py.
initial_top = np.array(
    [
        [147.5, 0, 861.8],
        [147.8, 4.0, 861.05],
        [148.4, 14.0, 858.13],
        [148.6, 22.0, 857.44],
        [148.9, 44.0, 857.33],
        [149.75, 143.0, 856.0],
        [153.0, 244.0, 851.73],
        [158.5, 297.0, 847.67],
        [165.2, 353.0, 840.55],
        [171.3, 382.0, 834.25],
        [177.9, 397.0, 824.71],
        [186.9, 413.0, 805.68],
        [193.2, 424.0, 790.75],
        [197, 435, 782.5],
    ]
)
nose_top = np.array(
    [
        [159.63, 0.0, 859.91],
        [159.84, 4.0, 859.18],
        [160.45, 14.0, 856.16],
        [160.57, 22.0, 855.39],
        [160.96, 44.0, 855.04],
        [162.97, 142.95, 853.27],
        [168.58, 243.85, 848.77],
        [172.84, 296.7, 844.76],
        [178.94, 352.64, 837.25],
        [183.76, 380.42, 831.21],
        [187.05, 394.76, 822.13],
        [189.93, 411.8, 805.96],
        [192.17, 424.46, 791.67],
        [197.0, 435.0, 782.5],
    ]
)
seam = cubic(nose_top, bc=((1, Y * norm(np.diff(nose_top, axis=0)).sum()), (2, np.zeros(3))))
B_WIDTH = 880.0
Gs = G0k[9]
FZ = 576.0
# Bumper transverse sections along a distance-like coordinate. The leading part of
# the patch is indexed by Y. At the outboard end it turns aft by almost 90 degrees.
UL = np.array([0, 130, 245, 300, 351, 435, 515, 578, 640, 695, 747, 789, 827, 855, 880], float)
ZL = np.array([210, 245, 276, 333, 386, 430, 495, 545, 576], float)
XF = np.array(
    [
        [
            8.0,
            15.0,
            32.0,
            42.0,
            52.0,
            73.0,
            95.0,
            115.0,
            134.0,
            155.0,
            169.0,
            193.0,
            223.0,
            248.0,
            269,
        ],
        [
            29.0,
            37.0,
            51.0,
            59.0,
            64.0,
            80.0,
            97.0,
            118.0,
            136.0,
            155.0,
            175.0,
            201.0,
            226.0,
            249.0,
            269,
        ],
        [
            34.2,
            39.0,
            49.3,
            55.4,
            60.6,
            75.0,
            95.0,
            118.5,
            140.0,
            158.0,
            178.0,
            201.0,
            225.0,
            248.0,
            269,
        ],
        [
            30.0,
            32.6,
            39.1,
            45.6,
            53.0,
            71.0,
            94.0,
            116.0,
            137.6,
            158.0,
            179.0,
            203.0,
            230.0,
            251.0,
            269,
        ],
        [28, 30, 37, 42, 51, 66.2, 85, 105, 130, 154, 179, 205, 233, 253, 269],
        [29.8, 31.1, 35.4, 40.5, 49, 65, 84, 105, 129, 154, 180, 206, 234, 253, 269],
        [28, 30.3, 35.7, 41.2, 49, 65.3, 84, 105, 130, 155, 181, 207, 234, 253, 269],
        [33, 36, 43, 48.1, 54.6, 71.5, 90.6, 110.5, 134, 158, 184, 209, 235, 254, 269],
        [38, 41.5, 48.8, 54, 60.5, 76.9, 97, 117, 139, 163, 188, 213, 237, 254, 269],
    ]
)
YF = np.array([0, 130, 245, 300, 351, 435, 515, 578, 640, 694, 741, 770, 784, 791, 796.0])
YL = np.array([YF + (corner(z)[1] - 796.0) * step(485, 880, UL) for z in ZL])
YL[:, 9:14] += np.outer(step(393, 183, ZL), [-2.5, -8.0, -12.0, -13.0, -9.0])
YL[:, 11:14] += np.outer(step(648, 435, ZL), [-4.0, -4.5, -3.0])
# Taper under the side marker. The long front corner turns most sharply
# just outside of the brake inlet, then leads into the fender.
YL[:, 9:15] -= np.outer(step(249, 442, ZL), [1.8, 6.8, 10.9, 11.0, 7.9, 0.0])
# Continue symmetry through the center. Otherwise the center of the painted
# surface under the grille behaves like two separate mirrors.
fullU = np.r_[-UL[:0:-1], UL]
tx = RectBivariateSpline(ZL, fullU, np.c_[XF[:, :0:-1], XF])
ty = RectBivariateSpline(ZL, fullU, np.c_[-YL[:, :0:-1], YL])
bigrille = grille(ls(425, Gs, 1))[::-1]
gx = fn(bigrille[:, [1, 0]])
gz = PchipInterpolator(bigrille[:, 1], bigrille[:, 2])


@lru_cache(maxsize=1)
def _tuck():
    """How far the top of the lower skin stands in front of the lamp face."""
    from foreform import corr
    from lampshelf import BASE, face

    w = ls(91, 700.0, 880.0)
    p = bumper(w, np.full(91, FZ), seat=False)
    release = smoother(347.6, 406.0, w) * smoother(855.0, 701.0, w)
    p[:, 0] += 26.77 * release
    p = corr(p)
    d = face(p[:, 1], np.full(91, BASE)) + 2.5 - p[:, 0]
    return PchipInterpolator(w, np.maximum(d, 0.0) * smoother(880.0, 866.0, w))


def bumper(u, z, seat=True):
    u, z = np.broadcast_arrays(u, z)
    w = abs(u)
    xx = tx.ev(z, w)
    yy = ty.ev(z, w)
    fc = corner(z)
    xx += step(817, 880, w) * (fc[..., 0] - tx.ev(z, 880 + z * 0))
    yy += step(817, 880, w) * (fc[..., 1] - ty.ev(z, 880 + z * 0))
    dy = w.clip(0, 347.6)
    zg = gz(dy)
    xg = gx(dy)
    off = xg - tx.ev(zg, dy)
    xx += step(412, 345, w) * step(101, 0, zg - z) * off
    dz = zg - z
    plain = (
        xg
        - (0.023 - 0.04 * (dy / 305.0) ** 2) * dz
        + (0.00036 - 0.00005 * (dy / 305.0) ** 2) * dz**2
    )
    xx = linear(xx, plain, step(268.0, 323.0, z) * step(344.0, 222.0, w))
    xx = grilleshoe.lower(w, z, xx, xg, dz)
    # The painted surface swings rearward into the outer ends of the brake ducts.
    xx += 9.7 * gauss((w - 578.0) / 91.0) * step(247.0, 310.0, z) * step(528.0, 390.0, z)
    yy = linear(yy, cheek(xx, z), smoother(751.0, 847.0, w))
    # The molding sits proud of the stepped ledge. Roll the underlying
    # skin away from it before the shelf, leaving the outer wing intact.
    if seat:
        release = smoother(539.0, 572.0, z) * smoother(347.6, 406.0, w) * smoother(855.0, 701.0, w)
        xx += 26.77 * release
        # Around the corner the skin also has to clear the face under the lamp.
        tuck = smoother(539.0, 570.0, z) * smoother(700.0, 780.0, w)
        xx += tuck * _tuck()(w.clip(700.0, 880.0))
        z = z - 7.64 * np.maximum(release, tuck * smoother(880.0, 862.0, w))
    return xyz(xx, yy * np.sign(u), z)


def crownrun(u):
    # Along the front of the hood from the central ridge to the outer headlight joint.
    u = np.asarray(u)
    return np.where(col(u <= 1.0), seam(u.clip(0, 1)), hi((u - 1.0).clip(0, 1)))


def shelf(u, v):
    from lampshelf import shelf as ledge

    return ledge(u, v)


def bumper_border():
    u = ls(93)
    return [shelf(u, 0), shelf(u, 0.42), shelf(0, u), shelf(1, u), grille(ls(163)), seam(u)]


# The two brake inlets and the central air slot have separate bevels and depth.
from sheet import splitline


def duct_path():
    p = np.array(
        [
            [346.3, 271.64],
            [571.0, 267.57],
            [579.8, 268.61],
            [583.14, 272.67],
            [582.1, 276.89],
            [573.5, 300.8],
            [571.9, 326.6],
            [575.62, 350.0],
            [583.4, 370.28],
            [592.14, 381.62],
            [592.21, 386.55],
            [582.12, 388.18],
            [397.0, 385.23],
            [384.3, 383.84],
            [374.0, 380.18],
            [365.2, 372.8],
            [360.5, 362.68],
            [338.9, 282.41],
            [337.2, 276.4],
            [339.5, 273.1],
        ]
    )
    return splitline(subdiv(p, True, 2), 6.5, True)


def slot_path():
    p = np.array(
        [
            [0.0, 273.43],
            [255.0, 273.4],
            [273, 273.7],
            [283, 276.9],
            [289.4, 284.37],
            [300.9, 319.36],
            [302.6, 326.9],
            [301.7, 333.38],
            [296.5, 336.6],
            [281, 337.75],
            [0.0, 337.26],
        ]
    )
    P = np.vstack([p, p[-2:0:-1] * [-1, 1]])
    return splitline(subdiv(P, True, 2), 7.0, True)


def fog_path():
    t = oval(74.27, 70.07, 112)
    t[:, 0] += 3.53 * step(7.0, 65.0, t[:, 0])
    return t + [654.48, 319.13]


def path(P):
    return bumper(*split(P))


def beadline(u, v):
    # Pencil-thin rolled edge along the top, nearly planar apron, rearward
    # cant of the amber window fitted to 11 side, corner and front cameras.
    u, v = np.broadcast_arrays(u, v)
    a = linear(351.5, 378.8, v)
    L = linear(a, 936.0, u)
    k = step(0.154, 0.842, u)
    h = linear(498.32, 559.74, v) + k * (linear(492.28, 558.2, v) - linear(498.32, 559.74, v))
    v0 = bumper(np.minimum(L, 880), h, seat=False)
    t = (u - 0.803) / 0.179
    # Between the points of the window, that portion of the trim is planar in plan.
    lip = step(0.12, 0.0, v) + step(0.86, 1.0, v)
    bulge = 1.14 * 4 * v * (1 - v)
    f = xyz(-1.0 + step(0.52, 0.87, u), step(0.51, 0.83, u), 0.0)
    p = v0 + unit(f) * col(
        17.92 + 1.83 * bulge + 1.79 * step(0.68, 1.0, v) - 1.03 * step(0.19, 0.0, v)
    )
    z = 488.7 + 71.0 * v + t * 4.25
    x = 217.20 + 90.88 * t + 11.54 * v
    y = 783.58 + 36.44 * t + 5.35 * v + bulge + 1.38 * 4 * t * (1 - t)
    wall = xyz(x, y, z)
    return mix(p, wall, smoother(0.665, 0.815, u))


def study():
    u = ls(87)
    issue(
        {
            (56, 234, 248): lampsight() + bumper_border(),
            (254, 211, 42): [
                path(duct_path()),
                path(fog_path()),
                path(slot_path())[: len(slot_path()) // 2],
                beadline(u, 0),
                beadline(u, 1),
                beadline(1, u),
            ],
        },
        [0, 19, 20, 1, 17, 24],
        dst="chin",
        maxsize=(570, 344),
        cols=2,
        pad=15,
    )


if __name__ == "__main__":
    study()
