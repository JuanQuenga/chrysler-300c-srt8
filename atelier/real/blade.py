"""Height field on the steel upper panel of the deck lid.
The coordinates run from the centre to the gutter and from the foot of
the backlight to the tangent intersection at the trailing edge.
"""

from forge import *
from scipy.interpolate import BSpline

U = 665.5
V = 457.0


def space(t):
    return BSpline(np.r_[[t[0]] * 3, t, [t[-1]] * 3], np.eye(len(t) + 2), 3)


a = space(
    [0.0, 155.0, 292.0, 365.0, 408.0, 439.0, 466.0, 488.0, 516.0, 546.0, 575.0, 608.0, 640.0, U]
)
b = space([0.0, 24.0, 58.0, 96.0, 147.0, 209.0, 269.0, 330.0, 370.0, 406.0, 435.0, V])
shape = (a.c.shape[1] - 1, b.c.shape[1])


def bases(u, v, d=0, e=0):
    h = a(abs(u), d)
    h[..., 1] += h[..., 0]
    if d % 2:
        h *= col(np.sign(u))
    return h[..., 1:], b(v, e)


def jac(p, d=0, e=0):
    u, v = split(p)
    a, b = bases(u, v, d, e)
    return (a[..., None] * b[..., None, :]).reshape(len(u), -1)


@lru_cache(None)
def read():
    if "BLADE" in os.environ:
        if not os.getenv("BLADE"):
            return None
        return np.load(WORK / (os.environ["BLADE"] + ".npy"))
    if (A / "blade.npy").is_file():
        return np.load(A / "blade.npy")


def height(u, v):
    p = read()
    if p is None:
        return 0.0
    u, v = np.broadcast_arrays(u, v)
    a, b = bases(u * U, v * V)
    return np.sum((a @ p) * b, -1)


def gradient(u, v):
    a, b = bases(u * U, v * V, 0, 1)
    return np.sum((a @ read()) * b, -1)
