"""Formed perimeter of the polycarbonate covers.

The narrow edge is cut in the actual YZ station plane. The transverse
prisms roll off the front and into the housing. This is a closed perimeter
with a sharp lower inboard corner. Use parallel transport around a
smoothed version of the curve to avoid folds on the inset strips.
"""

from forge import *
from scipy.ndimage import gaussian_filter1d as smooth


def env(k, d):
    return float(os.getenv(k, str(d)))


def loop(p):
    return np.vstack([p[:-1, 0], p[-1, :-1], p[:0:-1, -1], p[0, :0:-1]])


def trim(m, p, n, spline):
    outer = loop(p)
    back = loop(p - 2.18 * n)
    # Moulded closure from front to back. Cut edges sit just inside the
    # surrounding panels. The black mounting flange goes behind the rim.
    m.bridge("lensEdge", outer, back, closed=True)
    b = back + X * 1.72
    m.bridge("gap", back, b, closed=True)
    # Parameter in mm around the edge.
    full = np.vstack([outer, outer[0]])
    t = np.r_[0.0, np.cumsum(norm(np.diff(full, axis=0)))]
    L = t[-1]
    arc = t[:-1]
    F = CubicSpline(t, full, bc_type="periodic")
    count = round(L / 2.279)
    a = ls(count * 2, 0.0, L, True)
    border = F(a)
    y, z = split(border[:, 1:])
    tangent = unit(smooth(F(a, 1), 10.43, axis=0, mode="wrap"))
    up = unit(cross(X, tangent))
    bottom = step(672.0, 636.0, z) * step(681.0, 576.0, y)
    inner = step(481.0, 435.0, y) * step(644.0, 671.0, z)
    upper = step(744.0, 773.0, z)
    width = 5.69 + bottom * 1.08 + 1.58 * inner - 1.48 * upper
    # Use the YZ chart of the optical surface so that the entire lit strip
    # is behind the cover, even at the greatest local crown.
    ex = border[:, 0] - spline(border[:, 1:])

    def ring(d, h):
        q = border + up * col(d)
        q[:, 0] = spline(q[:, 1:]) + ex * np.exp(-np.maximum(0.0, d) / 7.0) + h
        return q

    # The rebate opens towards the camera. Its return into the body is
    # polished rather than a dark strip across the bottom of the lamp.
    e = ring(-0.12, 5.85)
    w = CubicSpline(np.r_[a, L], np.vstack([e, e[0]]), bc_type="periodic")(arc)
    m.bridge("lensEdge", b, w, closed=True)
    m.grid(
        "flute",
        np.stack([e, ring(0.48, 4.87), ring(1.0, 4.73), ring(1.45, 4.76)], 1),
        -X,
        (True, False),
    )
    p0 = ring(1.14, 4.99)
    p1 = ring(width - 0.51, 5.94)
    p2 = ring(width, 6.08)
    p3 = ring(width + 0.48, 6.62)
    p4 = ring(width + 0.78, 8.41)
    p5 = ring(width + 0.62, 12.7)
    p6 = ring(width + 0.24, 18.2)
    p7 = ring(width + 0.56, 24.73)
    p8 = ring(width + 1.29, 30.61)
    p9 = ring(width + 1.86, 38.09)
    m.grid(
        "relay",
        np.stack([p0 + X * 0.66, p1 + X * 0.9, p2, p3, p4, p5, p6, p7, p8, p9], 1),
        -X * 0.26 + up,
        (True, False),
    )

    # Each ridge has two separately shaded sides. A narrow crown on the
    # leading surface follows the rib direction as it turns into the case.
    def ribs(key, points, tips, guide):
        q = np.stack(points, 1)
        q[1::2] += np.stack(tips, 1)[1::2]
        q = np.concatenate([q, q[:1]])
        u = np.stack([q[:-1], q[1:]], 1)
        f = topo(2, u.shape[2], False, False)
        f = (f[None] + 2 * u.shape[2] * np.arange(len(a))[:, None, None]).reshape(-1, 4)
        # Flat at the crest across each flute, smooth along its length.
        N = unit(cross(u[:, 1] - u[:, 0], tangents(u.mean(1), 1)))
        m.raw(
            key, u, np.repeat(N[:, None], 2, 1), f, np.broadcast_to(guide[:, None, None], u.shape)
        )

    a1 = np.broadcast_to(-X, p0.shape)
    ribs("prismLedge", [p0, p1, p3], [a1 * 0.32, a1 * 0.567, a1 * 0.286], a1)
    ribs(
        "relay", [p3, p4, p5, p6, p7], [up * 0.3, up * 0.38, up * 0.768, up * 0.715, up * 0.34], up
    )
    # A folded ledge under the high-beam chamber sweeps under the centre
    # notch. Its alternating planes are reflected in the lens edge.
    d0 = ring(width + 1.45, 43.1)
    d1 = ring(width - 0.58, 57.4)
    d2 = ring(width + 1.11, 67.8)
    d3 = ring(width + 1.21, 92.3)
    m.grid("opticalChassis", np.stack([p9, d0, d1, d2, d3], 1), up, (True, False))
