"""Least-bending tensor-product patches through surveyed hard points and tangent fences.

The control net is solved in millimetres. Surface values and control-net second and
third differences are solved in one linear system. A separate, small, local correction
preserves the exact common cut curves and their rolled edges.
"""

from forge import *
from scipy.interpolate import NdBSpline
from scipy.sparse import diags, vstack, kron, eye, csr_matrix
from scipy.sparse.linalg import spsolve
from threadpoolctl import threadpool_limits


def delta(n, d=2):
    stencil = np.diff(np.eye(d + 1), n=d, axis=0)[0]
    return diags(stencil, np.arange(d + 1), shape=(n - d, n))


class Surface:
    def __init__(self, extent, cell=12.0):
        x0, x1, z0, z1 = extent
        self.h = cell
        self.knots = tuple(
            np.arange(a - 3 * cell, b + 4.1 * cell, cell) for a, b in [(x0, x1), (z0, z1)]
        )
        self.size = tuple(len(s) - 4 for s in self.knots)
        self.pt = []
        self.v = []
        self.w = []
        self.group = []
        self.gradients = []

    def through(self, x, z, y, w=1.0, kind=""):
        a, b, c, d = map(np.ravel, np.broadcast_arrays(x, z, y, w))
        sel = np.isfinite(d) & (d > 1.0e-7)
        self.pt.append(np.stack([a, b], 1)[sel])
        self.v.append(c[sel])
        self.w.append(d[sel])
        self.group.append(kind)

    def slope(self, x, z, nx, nz, value, w=1.0, kind=""):
        # Derivative along (nx,nz) of the control net at x,z
        a, b, t, r, c, d = map(np.ravel, np.broadcast_arrays(x, z, nx, nz, value, w))
        sel = np.isfinite(d) & (d > 1.0e-7)
        self.gradients.append(
            (np.stack([a, b], 1)[sel], np.stack([t, r], 1)[sel], c[sel], d[sel], kind)
        )

    def weights(self, P):
        A = csr_matrix(NdBSpline.design_matrix(P, self.knots, 3))
        A.resize((len(P), int(np.prod(self.size))))
        return A

    def solve(self, bend=1.0, twist=1.0, change=1.5, print_=False):
        grid = np.vstack(self.pt)
        w = np.concatenate(self.w)
        y = np.concatenate(self.v)
        A = self.weights(grid)
        if self.gradients:
            points, directions, targets, factor, labels = zip(*self.gradients)
            k = np.vstack(points)
            d = np.vstack(directions)
            G = (self.weights(k + d * 0.15) - self.weights(k - d * 0.15)) * (1.0 / 0.3)
            A = vstack([A, G], format="csr")
            w = np.r_[w, np.concatenate(factor)]
            y = np.r_[y, np.concatenate(targets)]
        k = A.multiply(w[:, None]).tocsr()
        n, m = self.size
        dx = [eye(n)] + [delta(n, d) for d in range(1, 4)]
        dz = [eye(m)] + [delta(m, d) for d in range(1, 4)]

        def penalty(u, v, r):
            M = kron(dx[u], dz[v]) * r
            if hasattr(self, "adjust"):
                i, j = np.meshgrid(
                    np.arange(n - u) + u * 0.5 - 1.0,
                    np.arange(m - v) + v * 0.5 - 1.0,
                    indexing="ij",
                )
                w = self.adjust(u, v, self.knots[0][3] + i * self.h, self.knots[1][3] + j * self.h)
                M = M.tocsr().multiply(w.reshape(-1, 1))
            return M

        D = vstack(
            [k]
            + [
                penalty(u, v, r)
                for u, v, r in [
                    (2, 0, bend),
                    (0, 2, bend),
                    (1, 1, sqrt(2) * twist),
                    (3, 0, change),
                    (2, 1, sqrt(3) * change),
                    (1, 2, sqrt(3) * change),
                    (0, 3, change),
                ]
                if r > 0
            ],
            format="csr",
        )
        with threadpool_limits(limits=1):
            c = spsolve((D.T @ D).tocsc(), k.T @ (w * y), permc_spec="MMD_AT_PLUS_A")
        if print_:
            err = A @ c - y
            print("grid", self.size, grid.shape, "deviation per fence")
            start = 0
            for kind, v in zip(self.group, self.v):
                if kind and len(v):
                    print(
                        kind,
                        len(v),
                        np.round(np.quantile(abs(err[start : start + len(v)]), [0.5, 0.90, 1]), 2),
                    )
                start += len(v)
        self.c = c.reshape(self.size)
        self.patch = NdBSpline(self.knots, self.c, (3, 3))
        return self

    def __call__(self, x, z):
        return self.patch(uv(x, z))

    def save(self, path):
        np.savez(path, u=self.knots[0], v=self.knots[1], c=self.c)


def retrieve(path):
    d = np.load(path)
    return NdBSpline((d["u"], d["v"]), d["c"], (3, 3))
