"""Continuous tooling surface for the two-bar LX rear lens.
Upper shoulder and outer edge have a tight radius between two tangent fields.
Measured from original lenses in and out of the car. Length coordinates in mm.
"""

from optics import *
from scipy.interpolate import CubicSpline, RectBivariateSpline
from forge import step, xyz, col, unit, clip
from functools import lru_cache

V = np.array([733.0, 771.0, 821.0, 867.0, 905.0, 951.0, 993.0, 1030.0, 1063.0])
U = np.array([0.0, 0.07, 0.215, 0.385, 0.546, 0.699, 0.77, 0.883, 1.0])
base = np.array(
    [
        [
            [4826, 626],
            [4823, 646],
            [4816, 686],
            [4802, 732],
            [4783, 774],
            [4757, 811],
            [4741, 825],
            [4703, 833],
            [4663, 840.5],
        ],
        [
            [4818.5, 630],
            [4815, 650],
            [4807, 689],
            [4792, 733],
            [4774, 773],
            [4747, 811],
            [4729, 825],
            [4691, 833],
            [4649, 840],
        ],
        [
            [4808.3, 635],
            [4805, 653],
            [4794, 693],
            [4776, 737],
            [4758, 775],
            [4730, 808],
            [4711, 823],
            [4671, 831],
            [4631, 838],
        ],
        [
            [4792.0, 641],
            [4789, 658],
            [4777, 696],
            [4759, 740],
            [4741, 774],
            [4710, 806],
            [4688, 820],
            [4653, 829],
            [4616, 835],
        ],
        [
            [4777, 646],
            [4774, 663],
            [4763, 699],
            [4744, 739],
            [4723, 774],
            [4690, 807],
            [4667, 820],
            [4632, 827],
            [4602, 832],
        ],
        [
            [4760, 650],
            [4757, 667],
            [4745, 702],
            [4726, 740],
            [4703, 771],
            [4671, 801],
            [4651, 814],
            [4618, 821],
            [4586, 827],
        ],
        [
            [4744, 656],
            [4741, 670],
            [4730, 701],
            [4713, 733],
            [4694, 756],
            [4668, 776],
            [4652, 786],
            [4624, 797],
            [4599, 800],
        ],
        [
            [4727, 661],
            [4725, 670],
            [4716, 690],
            [4701, 710],
            [4688, 728],
            [4667, 745],
            [4653, 754],
            [4634, 765],
            [4615, 773],
        ],
        [
            [4709, 665.5],
            [4706, 670],
            [4699, 680],
            [4689, 689],
            [4682, 697],
            [4672, 709],
            [4664, 717],
            [4648, 730],
            [4635, 739],
        ],
    ],
    float,
)
DEF = A / "lens-jig.npy"


def jig():
    return np.load(DEF) if DEF.exists() else base.copy()


@lru_cache(maxsize=2)
def segments(vert):
    axis, k = (V, 5) if vert else (U, 6)

    def basis(t):
        return CubicSpline(axis[t], np.eye(9)[t], bc_type="natural")

    return basis(slice(None)), basis(slice(None, k + 1)), basis(slice(k, None))


def interpolant(t, f, is_v):
    k, w = (951.0, 5.5) if is_v else (0.77, 0.016)
    a, b, c = segments(is_v)
    dt = t - k
    # Integrate a linear tangent change through a finite tool radius.
    blend = np.clip(0.5 + 0.5 * dt / w, 0, 1)
    h = np.where(np.abs(dt) < w, blend * blend * w, np.maximum(dt, 0))
    hard = b(np.minimum(t, k)) + c(np.maximum(t, k)) - c(k)
    hard += (h - np.maximum(dt, 0))[..., None] * (c(k, 1) - b(k, 1))
    return (1.0 - f[..., None]) * a(t) + f[..., None] * hard


def weights(u, v):
    u, v = np.broadcast_arrays(u, v)
    z = 733 + 330 * v
    a = interpolant(u, step(966.0, 884.0, z), False)
    b = interpolant(z, step(0.593, 0.848, u), True)
    return (a[..., None, :] * b[..., None]).reshape(u.shape + (81,))


def field(u, v, control):
    u, v = np.broadcast_arrays(u, v)
    w = weights(u, v)
    p = w @ control.reshape(81, 2)
    return xyz(p[..., 0], p[..., 1], 733 + 330 * v + (3.3 - 5.3 * u) * v**3)


def specialize(control, formed=True):
    # Lookup both coordinates once. Denser sampling at the two narrow breaks.
    zr = np.unique(np.r_[np.linspace(733, 1063, 81), np.linspace(941, 961, 41), V])
    ur = np.unique(np.r_[np.linspace(0, 1, 87), np.linspace(0.742, 0.798, 43), U])
    a, b = np.meshgrid(ur, zr)
    q = field(a, (b - 733) / 330.0, control)
    path = A / "lens-relief.npy"
    if formed and path.is_file():
        layer = np.load(path)
        if layer.shape != q.shape:
            raise ValueError("invalid lens surface")
        q += layer
    xx, yy = (RectBivariateSpline(zr, ur, q[..., axis]) for axis in [0, 1])

    def fitted(u, v):
        u, v = np.broadcast_arrays(u, v)
        z = 733 + 330 * v
        return xyz(xx.ev(z, u), yy.ev(z, u), z + (3.3 - 5.3 * u) * v**3)

    return fitted
