"""Deck sheet between the bumper step and the raised lip.
A flat shoulder at the stop lamp terminates the very shallow vertical crown.
The two reflected eaves and the fluorescent row constrain its local tangent.
"""

from forge import *
from functools import lru_cache
from scipy.interpolate import BSpline
from stern import ZTOP, BREAK, inside, spine, lip
import os

SPUR = 1041.5
UZ = np.array([0.0, 127.0, 245.0, 336.0, 424.0, 511.0, 572.0, 621.0, 638.0])
SZ = np.array(
    [
        720.0,
        773.0,
        814.0,
        824.0,
        851.0,
        877.0,
        905.0,
        932.0,
        964.0,
        1007.0,
        1031.0,
        1041.5,
        1057.0,
        1086.0,
        1105.6,
    ]
)


def spline(q):
    return BSpline(np.r_[np.repeat(q[0], 3), q, np.repeat(q[-1], 3)], np.eye(len(q) + 2), 3)


U = spline(UZ)
V = spline(SZ)
dims = (len(UZ) + 1, len(SZ) + 2)
degrees = tuple(map(int, os.getenv("POLY_TRUNK", "3 4").split()))
if degrees:
    dims = tuple(coeff + 1 for coeff in degrees)


def terms(u, z):
    if degrees:
        a = (2.0 * u * u - 1.0)[..., None] ** np.arange(dims[0])
        b = ((z - 932.0) / 113.0)[..., None] ** np.arange(dims[1])
        return a, b, step(730.0, 813.0, z) * step(1093.0, 1028.0, z)
    a = U(np.clip(abs(u) * 638.0, 0.0, 638.0))
    a[..., 1] += a[..., 0]
    rim = 1.0 - u**8
    if os.getenv("EDGE_FLOW"):
        rim = 1.0 - u**8 * (1.0 - step(820.0, 868.0, z) * step(1082.0, 1043.0, z))
    return (
        a[..., 1:],
        V(z.clip(720.0, ZTOP)),
        rim * (1.0 - step(1022.0, ZTOP, z)) * step(724.13, 787.0, z),
    )


def design(p):
    u, z = split(p)
    a, b, r = terms(u / 638.0, z)
    return (a[:, :, None] * b[:, None, :] * col(col(r))).reshape(len(z), -1)


@lru_cache(None)
def read():
    if "BOOT" in os.environ:
        if not os.getenv("BOOT"):
            return None
        return np.load(WORK / (os.environ["BOOT"] + ".npy"))
    if (A / "rear-crown.npy").is_file():
        return np.load(A / "rear-crown.npy")


def delta(u, z, c=None):
    a, b, r = terms(u, z)
    return r * np.sum((a @ c) * b, axis=-1)


def xyz0(u, z):
    k = u * u
    # The lower crease stays almost level. The upper one sweeps up towards
    # the lamp tips relative to the edge of the blade.
    crest = 1048.24 - 17.42 * k - 1.24 * k * k
    t0 = np.clip((z - BREAK) / (SPUR - BREAK), 0.0, 1.0)
    t1 = np.clip((z - SPUR) / (ZTOP - SPUR), 0.0, 1.0)
    upper = ZTOP - 39.3 * k
    h = z + (crest - SPUR) * t0 + ((upper - ZTOP) - (crest - SPUR)) * t1
    dz = h - BREAK
    edge = inside(h)
    # The cutline at the top of each lamp is fitted independently from its lower return.
    y = edge[..., 1]
    x = edge[..., 0]

    def base(d, y):
        return 4883.79 - d * (0.2406 + 0.0002694 * d) - (0.0001894 + 1.17e-7 * d) * y * y

    # Constant curvature of the central pressing. Take up small variances between
    # this stamp and the raked inner side of the reflector at the panel extremities.
    stem = base(dz, y * u)
    w = step(816.0, 863.0, z) * step(1094.0, 1040.0, z) * float(os.getenv("TOTAL_FAIR", "1"))
    stem += (x - base(dz, y)) * k * k * k * (1.0 - w)
    yc = inside(crest)[..., 1] * u
    e = base(crest - BREAK, yc)
    up = 4810.7 - k * 101.7
    # Intersect the two surfaces along the full-width ridge, then roll
    # through about 4 mm of sheet to remove a zero-radius transition.
    f = z - SPUR
    transition = np.maximum(0.0, f) + np.maximum(2.1 - abs(f), 0.0) ** 2 / 8.4
    ratio = (up - e) / (ZTOP - SPUR)
    slope = (base(dz, y * u) - e) / np.where(abs(f) > 1.0e-4, f, 1.0)
    slope = np.where(abs(f) > 1.0e-4, slope, -0.36)
    face = stem + (1.0 - k**3) * (ratio - slope) * transition
    # At the top of the lid the rolled edge shares the deck profile.
    top = inside(upper)
    a = base(upper - BREAK, top[..., 1] * u)
    b = top[..., 0] - base(upper - BREAK, top[..., 1])
    face += t1 * k**3 * (up - a - b)
    # The factory return is only a few degrees off vertical. A parking
    # stripe at the rear of the lane constrains its tangent, while the hem
    # is fixed by the shadow in the seven long shots.
    if os.getenv("REVEAL_FIT", "1") != "0":

        def lower(w):
            d = h - BREAK
            t = (w / 635.0) ** 2
            m = float(os.getenv("RETURN_A", ".0582828"))
            curvature = float(os.getenv("RETURN_B", ".00029739"))
            az, bz, cz = np.fromstring(
                os.getenv("RETURN_TANGENT", ".00495018 -.00261659 .00011812"), sep=" "
            )
            return (
                4883.79
                - 0.00018971 * w * w
                + (m + az * t + bz * t * t) * d
                - (curvature + cz * t) * d * d
            )

        blend = k**3 * step(806.0, 824.2, z)
        bottom = lower(y * u) + blend * (x - lower(y))
        bottom -= step(727.1, 723.35, z) * (1.0 - k) * 1.24
    else:
        bottom = linear(spine(z), x, k)
    under = linear(bottom, face, step(823.36, 826.54, z))
    return xyz(under, y * u, linear(h, edge[..., 2], k))


def press(u, z):
    q = xyz0(u, z)
    c = read()
    if c is not None:
        station = np.maximum(z, BREAK) if os.getenv("REVEAL_FIT", "1") != "0" else z
        d = delta(u, station, c)
        if os.getenv("REVEAL_FIT", "1") != "0":
            d *= step(726.0, 767.0, z)
        q = q + X * col(d)
    from blade import height

    return q + Z * col(height(u, 1.0) * step(1043.0, ZTOP, z))
