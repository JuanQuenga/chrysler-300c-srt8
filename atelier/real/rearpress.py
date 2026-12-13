"""A swept quarter-panel radius with a separate flat opening land.
Two tangent runouts join the flare to the cylindrical crown. Observed reflections
on the rear wing from outdoors and indoors determine the transition distances.
"""

from forge import *
from scipy.interpolate import CubicSpline
from functools import lru_cache
from panelwall import flank, read
import sides as S

A1 = S.arches[1]
T = np.array([0.328, 0.376, 0.428, 0.493, 0.561, 0.626, 0.686, 0.746, 0.799, 0.866])
data = np.array(
    [
        [37.0, 38.0, 37.0, 36.0, 35.0, 35.0, 34.0, 33.0, 31.0, 28.0],
        [119.0, 126.0, 133.0, 138.0, 138.0, 135.0, 130.0, 118.0, 104.0, 96.0],
        [19.0, 19.0, 23.0, 22.0, 22.0, 21.0, 21.0, 23.0, 26.0, 27.0],
        [28.0, 28.0, 32.0, 34.0, 34.0, 34.0, 31.0, 28.0, 25.0, 26.0],
    ]
)
basis = CubicSpline(T, np.eye(len(T)), bc_type="natural")


def wall(x, z):
    from panelwall import form

    h = S.crown(x)[:, 2]
    w = flank(x, z)
    # Adjacent upper stamping already fixes the position of the waist.
    return w - 0.819 * (flank(x, h) - S.crown(x)[:, 1])


def charts(q):
    from quarters import ledge

    x, z = split(q)
    p, t, tn, d = A1.nearest(q.reshape(-1, 2))
    w = wall(*q.reshape(-1, 2).T)
    a = ledge(p, tn, d)
    return (w, a, basis(np.clip(t, T[0], T[-1])), d), t.reshape(x.shape)


def roll(r, D):
    r0, r1, d0, d1 = split((r[2] @ D.T))
    s = r[3] - r0
    w = r1 - r0

    def F(t, k):
        u = clip(t / k)
        return u**3 * (1.0 - 0.5 * u) * k + np.maximum(0.0, t - k)

    p = (F(s, d0) - F(s - w + d1, d1)) / (w - 0.5 * d0 - 0.5 * d1)
    # Slightly sharper inside return near the flat lip.
    return linear(r[1], r[0], clip(p))


def section(p, D):
    r, t = charts(p)
    return xyz(p[..., 0], roll(r, D).reshape(t.shape), p[..., 1])


def data_positions():
    from rake import F, LOW, UP
    from scipy.interpolate import UnivariateSpline

    pts = []
    for k, b in enumerate([LOW, UP]):
        for i, row in b.items():
            ok = np.array(row) > 0
            T0 = F[ok]
            d = np.array(row)[ok]
            tt = ls(52, T0[0], T0[-1])
            dd = UnivariateSpline(T0, d, s=len(T0) * 0.99)(tt)
            q = A1.at(tt, dd)
            pts.append(
                (i, "lip" if not k else "eave", q, step(0.336, 0.39, tt) * step(0.79, 0.741, tt))
            )
    return pts


def observations(D):
    from diecut import dense, intersection, condition
    from rake import eave

    raw = data_positions()
    for i in [93, 95]:
        pix = dense(i, "arch", 67)
        p, q, n = intersection(i, pix, lambda p: section(p, D))
        r, t = charts(p)
        d = r[3]
        w = (
            step(0.393, 0.447, t)
            * step(0.752, 0.686, t)
            * step(28.0, 34.0, d)
            * step(158.0, 118.0, d)
        )
        raw.append((i, "arch", p, w))
    H = []
    measure = []
    for i, k, p, w in raw:
        h = [
            charts(p + s)[0]
            for s in [
                0.0 * X[:2],
                *[0.122 * u for u in np.eye(2)],
                *[-0.122 * u for u in np.eye(2)],
            ]
        ]
        V = np.stack([roll(m, D) for m in h])
        q = xyz(p[:, 0], V[0], p[:, 1])
        dx, dz = (V[1:3] - V[3:]) / 0.244
        if k == "arch":
            a, b, r, wt = condition(i, k, p, q, xyz(1.0, dx, 0.0), xyz(0.0, dz, 1.0))
            target = a * dx + b * dz + r
            w = w * wt * 0.885
        else:
            a, b, target = eave(i, q, xyz(-dx, 1.0, -dz))
            w *= 1.15 if k == "eave" else 0.76
        H.append((i, k, len(p)))
        measure.append((h, a, b, target, w))
    q = [tuple(np.concatenate([m[0][j][l] for m in measure]) for l in range(4)) for j in range(5)]
    a, b, target, w = [np.concatenate([m[j] for m in measure]) for j in range(1, 5)]

    def calc(d, log=False):
        v = np.stack([roll(r, d) for r in q[1:]])
        f, g = (v[:2] - v[2:]) / 0.244
        r = w * (a * f + b * g - target)
        if log:
            start = 0
            for i, k, l in H:
                print(i, k, np.round(np.percentile(abs(r[start : start + l]), [50, 90]), 4))
                start += l
        return r

    return calc


def fit(tag):
    from scipy.optimize import least_squares

    p = data.copy()
    for j in range(5):
        m = observations(p)
        if j == 0:
            m(p, True)

        def res(r):
            d = r.reshape(data.shape)
            v = m(d) / 0.033
            k = (d - data) / np.array([4.2, 5.7, 8.4, 10.3])[:, None]
            smooth = np.diff(d, n=2, axis=1) / np.array([0.8, 1.56, 2.2, 2.46])[:, None]
            cross = np.maximum(0.0, 5.0 + d[0] - d[1] + d[2] + d[3])
            return np.r_[v, k.ravel(), smooth.ravel(), cross * 1.8]

        loss = least_squares(
            res,
            p.ravel(),
            loss="soft_l1",
            x_scale="jac",
            max_nfev=26,
            bounds=(
                (data - np.array([9.0, 16.0, 14.0, 18.0])[:, None]).ravel(),
                (data + np.array([9.0, 18.0, 22.0, 26.0])[:, None]).ravel(),
            ),
        )
        print("loss", loss.cost, flush=True)
        p = 0.18 * p + 0.82 * loss.x.reshape(p.shape)
    m(p, True)
    print(p.round(2))
    np.save(WORK / (tag + ".npy"), p)


if __name__ == "__main__":
    import sys

    fit(sys.argv[1])


@lru_cache(None)
def solved():
    return np.load(A / "flare-section.npy")


def apply(x, q, y):
    wx, _, z = split(q)
    h = S.crown(x)[:, 2] - z
    k = (
        step(3644.0, 3847.0, x)
        * step(4586.0, 4511.0, x)
        * step(608.0, 738.0, z)
        * step(0.0, 4.37, h)
    )
    use = k > 0.0
    if not use.any():
        return y
    pts = uv(wx[use], z[use])
    r, t = charts(pts)
    out = roll(r, solved())
    j = k[use] * step(0.379, 0.476, t) * step(0.877, 0.781, t)
    y[use] += j * (out - y[use])
    return y
