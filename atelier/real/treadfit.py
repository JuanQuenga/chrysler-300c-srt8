"""Fit a shared pneumatic tyre cross section and loaded lower shoulder to the
high-contrast silhouette arcs. Exclude shadows with little or no tire contrast.
No change to the comparison outlines in edge_audit.
"""

from quick import *
from scipy.optimize import least_squares
import alignment, rubber
from edge_audit import results
from scipy.spatial import cKDTree
from marks import side
import math

names = [
    "crown F",
    "crown R",
    "round",
    "side",
    "floor F",
    "floor R",
    "load",
    "expand",
    "steer",
    "toe",
    "camber F",
    "camber R",
    "axle",
    "R shift",
    "scale",
]
sigma = np.array(
    [3.0, 3.0, 3.1, 2.2, 5.0, 5.0, 3.0, 2.75, 0.26, 0.19, 0.47, 0.41, 2.0, 1.4, 0.0017]
)
zero = np.zeros(len(names))


def grid():
    # Closed convex envelope across a land between two tread grooves.
    ds = np.r_[
        np.arange(0.0, 76.0, 5.0),
        np.arange(76.0, 99.0, 2.0),
        np.arange(99.0, 113.0),
        np.arange(113.0, 116.61, 0.5),
    ]
    q = np.vstack([rubber.outer[:-6], np.c_[rubber.tread(ds)[::-1], ds[::-1]]])
    return np.vstack([q, q[-2::-1] * [1, -1]])


def local(u):
    tr = grid()
    a, r = params(ls(304, 0.0, 2 * pi, True), tr[:, 0])
    return xyz(r * sin(a), r * cos(a), tr[:, 1]).reshape(-1, 3)


def matrix(p, s, r):
    o, M = alignment.pose(s, r, False)
    yaw = p[8] if not r else s * p[9]
    cam = p[10 + r] * s
    R = rot(Z, math.radians(yaw)) @ rot(X, math.radians(cam))
    return o + X * p[12] + X * (p[13] * r), R @ M


def deform(p, q, r, h, up):
    # Smooth contact with a common pavement, plus tire expansion under load.
    D, side = norm(q[:, :2]), abs(q[:, 2])
    loss = (p[r] + p[2] * step(67.0, 112.0, side)) * smoother(330.0, 354.0, D)
    v = (
        q
        + col(loss) * unit(q * [1.0, 1.0, 0.0])
        + Z * col(p[3] * step(64.0, 118.0, side) * step(273.0, 289.0, D))
    )
    z = v[:, 2]
    radial = unit(q * [1, 1, 0])
    phi = radial @ up
    ca = rubber.tread(np.minimum(116.58, abs(z))) + p[r] + p[2] * step(67.0, 112.0, side)
    gap = h - p[4 + r] + ca * phi + z * up[2]
    w = 1.87
    rise = np.where(gap < -w, -gap, np.maximum(0.0, w - gap) ** 2 / (4.0 * w))
    pressure = step(10.0, -8.0, h - p[4 + r] + (364.25 + p[r]) * phi + z * up[2])
    bulge = (
        (3.27 + p[7])
        * step(72.0, 106.0, abs(z))
        * gauss((D - 313.0) / 23.0)
        * smoother(276.0, 302.0, D)
        * pressure
        * np.sign(z)
    )
    rise += p[6] * step(85.0, 18.0, gap) * step(1.0, 15.0, gap)
    return v + col(rise * smoother(278.0, 339.0, D) - bulge * up[2]) * up + col(bulge) * Z


def point(p, L, s, r, rim=False):
    o, M = matrix(p, s, r)
    y = deform(p, L, r, o[2], M[2]) if not rim else L
    return y @ M.T + o


@lru_cache(26)
def photo(i):
    v = np.array(shot(i)).astype("f") @ [0.25, 0.645, 0.105]
    return cv2.GaussianBlur(v.astype("f"), (0, 0), 0.59)


def samples(i, xy, normals, rim=False):
    d = ls(99, -12.25, 12.25)
    pos = xy[:, None] + d[:, None] * normals[:, None]
    im = cv2.remap(
        photo(i), pos.astype("f"), None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    inner = im[:, 6:-16]
    outer = im[:, 16:-6]
    # Filter incorrectly reversed gradients near the shiny wheel flange.
    if rim:
        g = inner - outer
        score = g * step(53.0, 102.0, inner) * step(148.0, 68.0, outer)
    else:
        g = outer - inner
        score = g * step(138.0, 48.0, inner) * step(45.0, 94.0, outer)
    d = d[11:-11]
    score *= np.exp(-0.5 * (d[None] / 5.9) ** 2)
    j = np.argmax(score, axis=1)
    x = np.arange(len(j))
    wt = step(19.0, 61.0 if rim else 66.0, score[x, j])
    q = (j[:, None] + np.arange(-3, 4)).clip(0, len(d) - 1)
    dd = np.take_along_axis(score, q, 1).clip(0.0) ** 2
    delta = (d[q] * dd).sum(1) / np.maximum(dd.sum(1), 0.1)
    return delta, wt


def nodes(p, s, r, i, raw, rim):
    # Support points at the visible side of the silhouette.
    if rim:
        a = ls(211, 0.0, 2 * pi, True)
        L = xyz(272.86 * cos(a), 272.86 * sin(a), 120.8)
        v = project(C[i], point(p, L, s, r, True))
        t = tangents(v, 0, True)
        n = t[:, ::-1] * [-1, 1]
        if dot(v - np.mean(v, 0), n).sum() < 0:
            n = -n
        return L, v, n
    q, v0 = raw
    v = project(C[i], v0).astype("f")
    indices = cv2.convexHull(v, clockwise=False, returnPoints=False)[:, 0]
    g = v[indices]
    a = np.r_[0.0, np.cumsum(norm(np.roll(g, -1, 0) - g))]
    u = np.arange(0.5, a[-1], 2.311)
    j = np.searchsorted(a[1:], u)
    t = (u - a[j]) / (a[j + 1] - a[j])
    k = indices[j]
    h = indices[(j + 1) % len(indices)]
    n = unit(v[h] - v[k])[:, ::-1] * [1.0, -1.0]
    return mix(q[k], q[h], t), mix(v[k], v[h], t), n


def observations(p, tag="r8", verbose=False):
    d = results(tag)
    L0 = local(0)
    all_names = np.array([any(q.startswith(u) for u in ("Eagle", "Stepped")) for q in d["names"]])
    ax = d["point"][:, 0] > 2150.0
    out = []
    for s in [-1, 1]:
        for r in [0, 1]:
            raw = (L0, point(p, L0, s, r))
            for i in range(25):
                q = (d["idx"] == i) & all_names & (ax == r) & (s * d["point"][:, 1] > 0.0)
                if q.sum() < 10:
                    continue
                tree = cKDTree(d["edge"][q])
                nr = []
                for rim in [False, True]:
                    L, V, N = nodes(p, s, r, i, raw, rim)
                    if not rim:
                        D, j = tree.query(V)
                        valid = (D < 6.7) & (dot(d["normal"][q][j], N) > 0.77)
                        L, V, N = [u[valid] for u in (L, V, N)]
                    else:
                        if side(i) != s:
                            continue
                        o, M = matrix(p, s, r)
                        eye = position(C[i])
                        if dot(M[:, 2], unit(eye - o)) < 0.43:
                            continue
                        if np.ptp(V, 0).min() < 78:
                            continue
                    delta, w = samples(i, V, N, rim)
                    k = w > 0.175
                    if k.sum() < 6:
                        continue
                    target = V + col(delta) * N
                    out.append((i, s, r, rim, L[k], target[k], N[k], np.sqrt(w[k])))
                    nr.append(("rim" if rim else "road", k.sum(), round(np.median(delta[k]), 2)))
                if verbose and nr:
                    print(i, "LH" if s == -1 else "RH", "R" if r else "F", *nr)
    return out


def fit(obs, prior=1.0):
    # Local linearization of support points. A tangent displacement leaves
    # the projected location along a contour normal unchanged to first order.
    mat = []
    y = []
    data = []
    for i, s, r, rim, L, goal, N, w in obs:

        def residual(p):
            uv = project(C[i], point(p, L, s, r, rim))
            return dot(uv + (uv - C[i][9:11]) * p[14] - goal, N)

        g = residual(zero)
        a = np.stack(
            [(residual(0.005 * e) - residual(-0.005 * e)) / 0.01 for e in np.diag(sigma)], 1
        )
        a = np.c_[a, np.zeros((len(a), 50))]
        # Shared nuisance camera shift for rim and rubber in each image.
        a[:, len(zero) + i * 2 : len(zero) + i * 2 + 2] = N * 1.12
        mat.append(a * col(w))
        y.append(g * w)
        data.extend([[i, s, r, rim]] * len(w))
    M = np.vstack(mat)
    d = np.concatenate(y)
    reg = prior * np.r_[np.ones(len(zero)) * 4.2, np.ones(50) * 5.67]
    A0 = np.vstack([M, np.diag(reg)])
    b0 = np.r_[d, np.zeros(len(reg))]
    k = least_squares(
        lambda x: A0 @ x + b0,
        np.zeros(len(reg)),
        jac=lambda x: A0.copy(),
        loss="soft_l1",
        f_scale=1.1,
    ).x
    p = k[: len(zero)] * sigma
    data = np.array(data)
    print("Count", len(d), "frames", len(np.unique(data[:, 0])))
    for r in [0, 1]:
        for rim in [False, True]:
            sel = (data[:, 2] == r) & (data[:, 3] == rim)
            print(
                r,
                "rim" if rim else "tire",
                sel.sum(),
                "absolute error",
                np.round(
                    [
                        np.median(abs(v[sel]))
                        for v in [d, d + M[:, : len(p)] @ k[: len(p)], d + M @ k]
                    ],
                    2,
                ),
            )
    print([(name, round(float(v), 4)) for name, v in zip(names, p)])
    return p


if __name__ == "__main__":
    o = observations(zero, verbose=True)
    p = fit(o)
    np.save(WORK / "tire-trial.npy", p)
