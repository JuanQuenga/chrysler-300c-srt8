"""Independent verification of the Diversion-based shape using the 2010 press car.
Keep its wheel angle, ride, lens, and crop independent of the first photo series.
"""

from optics import *
from bluemarks import marks, rims
from wheelmatch import spec
from alignment import rot, X, Y, Z
from scipy.optimize import least_squares
from board import shot

P = load_points("fit-points")
H = np.linspace(0, 2 * pi, 360, endpoint=False)
lip = np.stack((272.86 * np.cos(H), 120.8 + H * 0, 272.86 * np.sin(H)), 1)
rimpts = np.vstack([[0, 67.4, 0], lip])
guesses = {
    1: ([-3000, 6700, 1610], [2440, 0, 810], 1820),
    2: ([8500, 5800, 1740], [2520, 0, 1125], 1520),
    3: ([2498, 11329, 702], [2400, 0, 795], 2585),
    4: ([-2700, 4250, 410], [2300, 0, 890], 1680),
    5: ([8250, 3420, 415], [2760, 0, 834], 1455),
    6: ([-3900, 0, 513], [0, 0, 534], 2370),
}


def rimloop(c, r, a):
    M = rot(Z, np.deg2rad(0.0 if r else a)) @ rot(X, np.deg2rad(1.42 if r else 0.52))
    return project(c, np.asarray(spec(r)) + rimpts @ M.T)


def wheelpoints(c, r, a):
    x = rimloop(c, r, a)
    return np.r_[x[0], x[1:].min(0), x[1:].max(0)]


def inputs(i):
    return np.array(
        [P[k.strip("_")] * [1, -1 if k.startswith("_") else 1, 1] for k in marks[i]]
    ), np.array(list(marks[i].values()))


def solve(i, steer=None):
    o, t, f = guesses[i]
    c0 = np.r_[pose_from(o, t), f, 0, 0, 640.0, 400.0]
    X0, uv = inputs(i)

    def loss(v, report=False):
        c = v[:11]
        a = v[-1]
        delta = project(c, X0) - uv
        err = np.linalg.norm(delta, axis=1)
        if report:
            print(
                i,
                "eye",
                position(c).round(1),
                "lens",
                c[6:].round(4),
                "steer",
                round(a, 1),
                "50/90%",
                np.percentile(err, [50, 90]).round(2),
            )
            print(
                " ".join(
                    k + str(x.round(0).astype(int).tolist())
                    for k, x, e in zip(marks[i], delta, err)
                    if e > 7.0
                )
            )
        center = np.r_[
            (c[6:] - c0[6:]) / [0.7 * f, 0.048, 0.027, 37.0, 43.0], rotation(c)[0, 2] / 0.032
        ]
        if steer is not None:
            center = np.r_[center, (a - steer) / 0.002]
        else:
            center = np.r_[center, (a - 25.0) / 12.0]
        rows = [center, delta.ravel() / 3.0]
        for r in [0, 1]:
            if (i, r) not in rims:
                continue
            d = wheelpoints(c, r, a) - rims[i, r]
            if report:
                print(" rim", r, d.round(2))
            rows.append(
                d
                / (
                    np.array([10, 2, 12, 3, 14, 3])
                    if not r and i == 2
                    else np.array([1.8, 1.8, 2, 2, 2, 2])
                )
            )
        return np.concatenate(rows)

    u = np.r_[c0, steer if steer is not None else 25.0]
    lo = np.r_[np.full(6, -np.inf), 0.48 * f, -0.17, -0.065, 525, 285, 16.0]
    hi = np.r_[np.full(6, np.inf), 2.3 * f, 0.12, 0.065, 755, 515, 33.0]
    v = least_squares(
        loss, u, bounds=(lo, hi), loss="soft_l1", f_scale=7.0, x_scale="jac", max_nfev=240
    )
    v = least_squares(
        loss, v.x, bounds=(lo, hi), loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=200
    )
    loss(v.x, True)
    return v.x[:11], v.x[11]


def padded(c):
    result = c.copy()
    result[[6, 9, 10]] *= 1.125
    result[10] += 90
    return result


def render(i, c, a):
    im = np.asarray(shot(70 + i)).copy()
    u, o = inputs(i)
    for key, p, q in zip(marks[i], project(c, u), o):
        p = np.rint(p).astype(int)
        q = np.rint(q * 1.125 + [0, 90]).astype(int)
        cv2.line(im, p, q, (255, 50, 90), 1, cv2.LINE_AA)
        cv2.circle(im, p, 3, (0, 255, 255), 1, cv2.LINE_AA)
    for r in (0, 1):
        w = rimloop(c, r, a)
        cv2.polylines(im, [np.int32(w[1:] * 8)], True, (43, 255, 128), 1, cv2.LINE_AA, shift=3)
        cv2.circle(im, tuple(np.rint(w[0]).astype(int)), 4, (43, 255, 128), 1, cv2.LINE_AA)
    cv2.imwrite(str(WORK / f"blue{i}.png"), im[..., ::-1])


def main():
    import sys

    J = load_cameras("macro-cameras")
    for i in range(1, 7):
        c, a = solve(i, float(sys.argv[1]) if len(sys.argv) > 1 else None)
        J[i + 70] = c = padded(c)
        render(i, c, a)
    if len(sys.argv) > 1:
        json.dump(
            {k: v.tolist() for k, v in J.items()}, open(A / "macro-cameras.json", "w"), indent=1
        )


if __name__ == "__main__":
    main()
