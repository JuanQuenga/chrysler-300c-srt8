"""Constrain the tyre fit to a flat pavement and nominal hub coordinates.
Wheel rotation, track, brake offset, the flange and the bead are kept fixed.
The last fraction of the tread width rounds more rapidly just above the road.
"""

from forge import *
import rubber


def adjust(v, h, up, p):
    f, r, lip, soft, F, R, push, dk, g = p
    front = h < 356.0
    top = f if front else r
    depth = F if front else R
    radius = norm(v[:, :2])
    direction = unit(v * [1.0, 1.0, 0.0])
    t = direction @ up
    lateral = abs(v[:, 2])
    w = step(63.0, 103.0, lateral)
    s = step(99.0, 116.0, lateral)
    bed = rubber.tread(np.minimum(lateral, 116.58))
    shared = h + bed * t + v[:, 2] * up[2]
    load = step(78.0 + dk, 6.0 + dk, shared)
    y = step(75.0, 112.0, lateral)
    # Unloaded shape is strongest in the crown. Worn-edge estimates from
    # the two high-resolution sidewall photos limit the change near the lip.
    loss = linear(top, lip, w) * (1.0 - s * 0.721)
    loss += load * y * depth * (1.0 - s * 0.42)
    cover = bed - loss
    gnd = h + cover * t + v[:, 2] * up[2]
    # Smooth ramp up to the edge of the contact patch.
    a = soft
    lift = np.where(gnd < -a, -gnd, np.maximum(0.0, a - gnd) ** 2 / (4.0 * a))
    rho = smoother(312.0, 332.0, radius)
    disp = lift * rho
    pressure = step(32.0 + dk, -4.0 + dk, h + (364.25 - top) * t + v[:, 2] * up[2])
    bulge = (
        (pressure * push + g)
        * y
        * gauss((radius - 313.0) / 24.0)
        * smoother(277.0, 305.0, radius)
        * np.sign(v[:, 2])
    )
    return v + col(disp - bulge * up[2]) * up + col(bulge) * Z - col(loss * rho) * direction


# Robust parameters across the alternate-angle splits with conservative
# limits at the less rounded rear contact patch. All distances in millimetres.
fitted = (1.97, 1.74, 1.83, 2.36, 5.89, 2.82, 1.63, -3.14, 0.664)
start = [2.67, 1.38, 1.52, 2.45, 4.35, 2.56, 2.31, 0.0, 0.29]


def calib():
    from treadfit import observations, zero, point
    import pickle

    path = WORK / "arc-observations.pkl"
    if not path.exists():
        obs = observations(zero)
        with open(path, "wb") as dst:
            pickle.dump(obs, dst)
    else:
        with open(path, "rb") as src:
            obs = pickle.load(src)
    return obs


def experiment():
    from treadfit import observations, zero, point, matrix, project, C, least_squares
    import scipy.optimize as so

    obs = calib()
    data = []
    for i, s, r, rim, L, target, N, w in obs:
        if rim:
            continue
        v = point(zero, L, s, r)
        grad = np.column_stack(
            [dot(project(C[i], v + e) - project(C[i], v - e), N) * 0.5 for e in np.eye(3)]
        )
        delta = dot(project(C[i], v) - target, N)
        base, M = matrix(zero, s, r)
        local = (v - base) @ M
        data.append(
            np.c_[
                L,
                local,
                np.full(len(v), base[2]),
                np.broadcast_to(M[2], v.shape),
                grad @ M,
                delta,
                w,
                np.full(len(v), i),
            ]
        )
    a = np.vstack(data)

    def res(p):
        vals = np.zeros_like(a[:, :3])
        for h in [353.4, 358.4]:
            mask = abs(a[:, 6] - h) < 0.01
            for t in np.unique(a[mask, 7:10], axis=0):
                m = mask & (a[:, 7:10] == t).all(1)
                vals[m] = adjust(a[m, :3], h, t, p)
        return (dot(vals - a[:, 3:6], a[:, 10:13]) + a[:, 13]) * a[:, 14]

    ref = a[:, 13] * a[:, 14]
    data = np.array([a[:, 6] < 356.0, a[:, 6] > 356.0])
    for n in range(3):
        sel = ((a[:, 15] % 2) == n) if n < 2 else np.ones(len(a), bool)
        prior = np.array([1.82, 1.73, 0.78, 1.36, 2.33, 2.06, 1.51, 8.0, 1.04])

        def cost(x):
            return np.r_[res(x)[sel], (x - start) / prior * 2.67]

        fit = so.least_squares(
            cost,
            start,
            bounds=(
                [0.25, 0.25, 0.0, 1.3, 0.0, 0.0, 0.4, -11.0, -0.32],
                [4.32, 3.91, 2.15, 5.6, 6.68, 4.73, 5.76, 10.0, 1.46],
            ),
            loss="soft_l1",
            f_scale=0.85,
            max_nfev=30,
        )
        print(n, fit.x.round(3))
        for j, m in enumerate(data):
            mask = m & (~sel if n < 2 else sel)
            print(
                "axle",
                j,
                mask.sum(),
                np.round(
                    [
                        [np.median(abs(v[mask])), np.mean(abs(v[mask])), np.median(v[mask])]
                        for v in [ref, res(start), res(fit.x)]
                    ],
                    3,
                ).tolist(),
            )


if __name__ == "__main__":
    experiment()
