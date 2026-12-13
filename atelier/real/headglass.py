"""Optically clear lamp shields. Both hands share this final formed face.
The innermost 2.18 mm surface is a normal offset from the hardcoat. The
aperture and all four edges retain their original measured coordinates.
"""

from forge import *
from fair import retrieve


def path():
    f = os.getenv("GLASS_DIE")
    if f == "":
        return
    p = WORK / (f + ".npz") if f else A / "crystal-face.npz"
    return p if p.exists() else None


def knots():
    if path() is None:
        return ls(144), ls(63)
    return (
        segments(0.0, 25, 0.067, 163, 0.931, 26, 1.0),
        segments(0.0, 25, 0.136, 79, 0.861, 25, 1.0),
    )


def fit(panel, spline, u, v):
    q = panel.copy()
    q[..., 0] = spline(q[..., 1:].copy())
    # A short rolling edge around the casting, using a Coons correction for
    # the corners rather than taking the minimum of two crossing profiles.
    d = panel[..., 0] - q[..., 0]
    width = float(os.getenv("CRYSTAL_SEAT", "13."))
    span_u = norm(np.diff(panel, axis=0)).sum(0)
    span_v = norm(np.diff(panel, axis=1)).sum(1)

    def decay(x):
        return np.maximum(0.0, 1.0 - x / width) ** 3

    l = decay(u[:, None] * span_u)
    r = decay((1.0 - u[:, None]) * span_u)
    t = decay(v * span_v[:, None])
    b = decay((1.0 - v) * span_v[:, None])
    # First extend the two vertical sides. Then close the remaining error on
    # the horizontal spans. The second extension vanishes at each side edge.
    term = d[0] * l + d[-1] * r
    err = d - term
    term += t * err[:, 0, None] + b * err[:, -1, None]
    q[..., 0] += term
    if (
        max(abs(q[[0, -1]] - panel[[0, -1]]).max(), abs(q[:, [0, -1]] - panel[:, [0, -1]]).max())
        > 0.001
    ):
        raise ValueError("rim")
    g, h = np.gradient(q, u, v, axis=(0, 1), edge_order=2)
    n = -unit(cross(g, h))
    if np.max(n[..., 0]) > -0.1:
        raise ValueError("face reversal")
    return q, n


def form(m):
    filename = path()
    if filename is None:
        return
    objects = [q for q in m.items if q.mat == "headLens"]
    if not objects:
        return
    u, v = knots()
    spline = retrieve(filename)
    for q in objects:
        back = next(s for s in m.items if s.mat == "headBack" and s.group == q.group)
        flip = xyz(1.0, np.sign(q.v[0, 1]), 1.0)
        p = q.v.reshape(len(u), len(v), 3) * flip
        a, n = fit(p, spline, u, v)
        q.v[:] = (a * flip).reshape(-1, 3)
        q.n[:] = (n * flip).reshape(-1, 3)
        back.v[:] = q.v - np.float32(2.18) * q.n
        back.n[:] = -q.n
        from casewall import trim

        with m.group(q.group):
            with m.move(np.diag(flip)):
                trim(m, a, n, spline)
