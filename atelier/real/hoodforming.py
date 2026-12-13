"""Fine press of the hood from a two-dimensional B-spline displacement field.
The parameter lines change spacing around the twin creases. The same millimetre
offset acts on either half. Position and symmetries are exact at panel joints.
"""

from forge import *
from scipy.interpolate import NdBSpline

L = 1080.0


def uvw(t, y, params):
    from forming import valley, section

    k, e, h, w = params[:4]
    b, d = valley(t)
    # Continuous odd map. Spend more of the net on the narrow character lines.
    a = 0.947 * d + 10.0
    u = y + e * np.tanh(y / h) + w * (np.tanh((y - b) / a) + np.tanh((y + b) / a))
    s = section(t)[2] - abs(y)

    def end(u):
        return 1.0 - (1.0 - u.clip(0.0, 1.0)) ** 4

    E = end(t / 0.17) * end((1.0 - t) / 0.15) * end(s / 113.0)
    x = t * L
    if len(params) > 4:
        x += params[4] * (np.tanh(x / params[5]) - t)
    return uv(x, u), E


@lru_cache
def load():
    name = os.environ.get("HSTAMP")
    filename = WORK / (name + ".npz") if name else A / "bonnet-press.npz"
    if name == "" or not filename.exists():
        return
    with np.load(filename) as data:
        return NdBSpline((data["u"], data["v"]), data["c"], 3), data["params"]


def height(p, t):
    info = load()
    if info is None:
        return
    field, params = info
    X, e = uvw(np.asarray(t), p[..., 1], params)
    p[..., 2] += e * field(X)
