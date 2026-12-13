"""Fair the frame between the grille and both lights, preserving folded joints."""

from forge import *
from scipy.sparse import eye, kron, coo_matrix, diags
from scipy.sparse.linalg import splu


def fair(p, t, v, scale=16.0):
    n, m = p.shape[:2]

    def op(s, order):
        i = np.arange(len(s) - order)
        if order == 1:
            w = np.diff(s)
            return diags([-1.0 / w, 1.0 / w], [0, 1], shape=(len(i), len(s)))
        a, b = np.diff(s)[:-1], np.diff(s)[1:]
        w = 0.5 * (a + b)
        return diags([1 / (a * w), -2 / (a * b), 1 / (b * w)], [0, 1, 2], shape=(len(i), len(s)))

    a = t * 1081.0
    b = v * 98.0
    d1 = kron(op(a, 2), eye(m), format="csr")
    d2 = kron(eye(n), op(b, 2), format="csr")
    twist = kron(op(a, 1), op(b, 1), format="csr")
    length = 9.84 + (scale - 9.84) * step(0.217, 0.302, t) * step(0.537, 0.44, t)
    mask = np.zeros((n, m), bool)
    mask[1:-1, 1:-1] = True
    free = mask.ravel()
    H = d1.T @ d1 + d2.T @ d2 + 1.74 * (twist.T @ twist)
    N = H[free][:, free] + diags(np.repeat(length**-4.0, m)[free])
    solve = splu(N.tocsc())
    # Solve for displacement, holding every boundary vertex exactly.
    delta = solve.solve(-(H @ p.reshape(-1, 3))[free])
    result = p.copy()
    result[mask] += delta
    return result


def rolled(q, tangent, normals, width=1.0):
    # Elliptical die rolls. The last row is tangent to the adjacent pressing.
    g = 2.22
    width = np.broadcast_to(width, (len(q),))
    a = ls(14, 0, pi / 2.0)
    dx = np.r_[0.0, 0.006, 1.0 - cos(a)] * 3.405 + g
    dz = np.r_[6.245, 4.963, 4.13 * (1.0 - sin(a))]
    # The full depth is on the return. Move the first two vertices inward.
    t = unit(tangent - col(dot(normals, tangent)) * normals)
    return (
        q[:, None]
        + (t[:, None] * dx[None, :, None] - normals[:, None] * dz[None, :, None])
        * width[:, None, None]
    )


def check(p, sign=-1):
    n = sign * gridnorm(p)
    a = unit(np.cross(p[1:, :-1] - p[:-1, :-1], p[:-1, 1:] - p[:-1, :-1]))
    b = unit(np.cross(p[:-1, 1:] - p[1:, 1:], p[1:, :-1] - p[1:, 1:]))
    print("face overlap", np.round(np.percentile(dot(a, b), [0, 0.1, 5]), 3))
    return n
