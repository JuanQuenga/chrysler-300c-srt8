"""Shape-from-reflections adjustment for the production rear quarters."""

import os

os.environ["NO_GLINTS"] = "1"
from blackray import *
from qform import design, influence, basis, apply, size, upos
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import spsolve
import sys

# Coordinates inferred from the shop's direct and reflected observations.
# Hinge image coordinates occur on the outside corners of the trim, not
# at the photometric centre of a reflection band.
features = {
    "brick": (0, 1.689, 4.8, 1.0),
    "doorR": (0, -0.258, 4.78, 0.67),
    "doorL": (0, -1.185, 4.78, 0.52),
    "windowR": (0, 1.159, 4.831, 1.18),
    "windowL": (0, 0.284, 4.831, 1.12),
    "windowSill": (2, 1.192, 4.831, 1.39),
    "sign": (2, 1.083, 4.819, 0.74),
    "chair": (2, 0.745, 4.436, 0.66),
    "west": (2, -0.017, 4.854, 0.88),
}


def lines(i, name, p, offset=0.0):
    if name in ["strip", "arch", "second"]:
        y = 2.862 if i in [93, 95] else -1.58
        if name == "second":
            y = -6.48
        t = X
        f = xyz(0.0, y + offset, 3.26)
        w = 1.0
    else:
        axis, a, b, w = features[name]
        if axis == 0:
            t = Z
            f = np.array([a, b, 0.0])
        else:
            t = X
            f = np.array([0.0, b, a])
    return unit(cross(f - p, t)), w


def condition(i, name, p, q, dx, dz, offset=0.0):
    a = np.array([1.0, sign(i), 1.0])
    v = unit(position(C[i]) * a - q)
    m = cross(dz, dx)
    n = unit(m)
    f, w = lines(i, name, (q * a) @ room.T * 0.001, offset)
    h = (f @ room) * a
    E = dot(n, v)
    g = 2.0 * E * dot(n, h) - dot(h, v)
    v0 = 2.0 * (col(E) * h + col(dot(h, n)) * v)
    gradient = (v0 - col(dot(v0, n)) * n) / col(norm(m))
    d = xyz(dot(gradient, cross(dz, Y)), 0.0, dot(gradient, cross(Y, dx)))
    ss = norm(d).clip(0.031)
    return d[:, 0] / ss, d[:, 2] / ss, -g / ss, w * np.minimum(1.0, ss / 0.39)


def dense(i, k, density=25):
    a = np.array(landmarks()[i, k], float)
    t = arc(a)
    return CubicSpline(t, a, bc_type="natural")(ls(density))


def upper_rail(c):
    def fn(p):
        s, z = split(p)
        return S.nominal(s, z) + Y * col(apply(p, c))

    return fn


def slopes(c, details=False):
    fn = upper_rail(c)
    arr = []
    rhs = []
    for i, k, wt in [
        (95, "strip", 1.32),
        (93, "strip", 0.97),
        (92, "strip", 1.0),
        (92, "second", 0.46),
    ]:
        t = dense(i, k, 63)
        p, q, n = intersection(i, t, fn)
        x, z = split(p)
        u = upos(x, z)
        v0, v1 = jac(p, fn)
        a, b, r, w = condition(i, k, p, q, v0, v1)
        r0 = project(C[i], q * [1, sign(i), 1]) - t
        valid = (
            step(0.073, 0.137, u)
            * step(0.993, 0.881, u)
            * step(4580.0, 4532.0, x)
            * step(3685.0, 3815.0, x)
            * step(2.1, 0.28, norm(r0))
        )
        # Work in mm/mm slopes. Add soft resistance against fitting isolated
        # glare points close to occlusions.
        wt0 = wt * w * valid / (0.018 + np.minimum(0.095, abs(r)) * 0.147)
        if details:
            sel = valid > 0.32
            print(
                i,
                k,
                "samples",
                np.count_nonzero(sel),
                "slope quantiles",
                np.round(np.percentile(r[sel], [5, 50, 95]), 3),
                "RMS",
                round(np.sqrt(np.mean(r[sel] ** 2)), 4),
            )
        dx, dz = ((design(p + 0.12 * h) - design(p - 0.12 * h)) / 0.24 for h in np.eye(2))
        H = dx * col(a) + dz * col(b)
        arr.append(H * col(wt0))
        rhs.append((r + H @ c) * wt0)
    return np.vstack(arr), np.concatenate(rhs)


def penalty():
    # Restrain lateral motion and high-frequency variations on the profile.
    x, u = np.meshgrid(ls(69, 3350.0, 4586.0), ls(29, 0.0, 1.0))
    c = S.crown(x)[..., 2]
    a = S.top(x)[..., 2]
    y = c * (1.0 - u) + u * a
    q = S.nominal(x, y)[..., 1]
    B = basis(x, u)
    tx = np.interp(
        u.ravel(), [0.0, 0.1, 0.3, 0.85, 0.96, 1.0], [2.0, 1.0, 0.45, 0.25, 0.38, 1.0]
    ).reshape(u.shape)
    M = []
    v = []

    def penalty(A, b, w):
        w = np.broadcast_to(w, b.shape)
        M.append((A * w[..., None]).reshape(-1, A.shape[-1]))
        v.append((-b * w).ravel())

    penalty(B, 0.0 * q, 0.129 * tx)
    eye = np.eye(B.shape[-1]).reshape(size + (-1,))
    for axis, w in enumerate([0.074, 0.048]):
        d = np.diff(eye, n=2, axis=axis)
        penalty(d, d[..., 0] * 0.0, w)
    penalty(eye, eye[..., 0] * 0.0, 0.043)
    for i, j, w, k in [
        (2, 0, 2.1, 0.73),
        (1, 1, 3.12, 0.48),
        (0, 2, 2.76, 0.23),
        (3, 0, 4.12, 0.84),
        (2, 1, 4.2, 0.65),
        (1, 2, 4.13, 0.66),
        (0, 3, 5.21, 0.2),
    ]:

        def D(r):
            return np.diff(np.diff(r, n=i, axis=1), n=j, axis=0)

        A = D(B)
        nominal = D(q)
        h = u[: len(A), 0] + 0.5 * j / 28.0
        edge = step(0.045, 0.19, h) * step(0.987, 0.87, h)
        penalty(A, nominal * edge[:, None] * k, w)
    # Anchor the derivative and the original light break near the waist.
    penalty(B[1], q[1] * 0.0, 1.64)
    penalty(B[-2], q[-2] * 0.0, 0.32)
    return np.vstack(M), np.hstack(v)


def polish(name, tension=1.0):
    c = np.zeros(np.prod(size), float)
    M, b = penalty()
    for it in range(9):
        H, r = slopes(c, it in (0, 8))
        if it == 8:
            break
        U = np.vstack([H, M * tension])
        w = np.hstack([r, b * tension])
        y = np.linalg.solve(U.T @ U, U.T @ w)
        c = 0.59 * y + 0.41 * c
        print(
            "step",
            it + 1,
            c.min().round(2),
            c.max().round(2),
            round(norm(M @ c - b), 1),
            round(norm(H @ c - r), 1),
            flush=True,
        )
    x, u = np.meshgrid(ls(91, 3350.0, 4586.0), ls(81, 0.0, 1.0))
    h = S.crown(x)[..., 2]
    f = S.top(x)[..., 2]
    z = h + (f - h) * u
    delta = apply(uv(x, z), c)
    y = upper_rail(c)(uv(x, z))[..., 1]
    print("changes", np.percentile(delta, [0, 10, 50, 90, 100]).round(2))
    print("positive slope", np.max(np.diff(y[6:], axis=0)))
    np.save(WORK / f"{name}.npy", c)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        polish(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
