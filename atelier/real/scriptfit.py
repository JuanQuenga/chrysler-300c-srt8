"""Pose and lens solve for the SRT8 script. The 2009 and 2010 badge placements
are fitted independently on the same stamped deck."""

from quick import *
from stern import tx
from scipy.optimize import least_squares
from rackrear import commit

tag = {
    25: [[427.8, 509.8], [716.8, 568.4], [428.35, 548.39], [714.24, 612.0]],
    22: [[532.2, 524.2], [606.1, 526.7], [531.7, 534.0], [605.2, 536.85]],
    9: [[906.63, 578.63], [962.17, 579.16], [906.1, 586.54], [961.5, 586.34]],
    93: [[439.0, 463.35], [511.72, 477.82], [436.8, 477.27], [509.98, 492.41]],
    95: [[30.9, 522.2], [94.1, 537.74], [29.74, 538.2], [91.6, 556.96]],
    97: [[1045.04, 532.81], [1139.24, 529.79], [1045.7, 545.34], [1140.2, 542.63]],
    94: [[265.8, 595.96], [1316.92, 550.6], [276.12, 723.2], [1319.63, 678.57]],
}


def f(p):
    y, z, s, w, h, d = p
    c = tx(y, z)
    a = unit(tx(y + 0.5, z + 0.5 * s) - tx(y - 0.5, z - 0.5 * s))
    b = tx(y, z + 0.35) - tx(y, z - 0.35)
    n = unit(cross(a, b))
    up = cross(n, a)

    def stamp(t, depth=d):
        return flatloop(c + n * depth, a, up, t * [w, h])

    return stamp


def quad(p):
    return f(p)(np.array([[-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]]))


seed = np.array([524.0, 867.0, -0.045, 148.0, 20.65, 4.31])


def common():
    idx = [25, 22, 9, 93, 95, 97]

    def param(p, i):
        return np.r_[p[:3] if i < 90 else p[3:6], p[6:]]

    def resid(p, i):
        v = project(C[i], quad(param(p, i)))
        return (v - tag[i]).ravel()

    def loss(p):
        d = np.r_[
            (p - ini) / [5.0, 4.0, 0.04, 6.0, 6.0, 0.041, 6.0, 1.31, 0.6],
            (p[7] / p[6] - 0.131) / 0.006,
        ]
        return np.r_[
            d,
            np.hstack(
                [resid(p, i) / (1.75 if i == 25 else 0.79 if i in (9, 22) else 1.44) for i in idx]
            ),
        ]

    ini = np.r_[seed[:3], seed]
    p = least_squares(loss, ini, x_scale="jac", loss="soft_l1").x
    for i in idx:
        print(i, resid(p, i).round(1))
    print("fit", p.round(5))
    return param(p, 9), param(p, 97)


def macro(p, save=False):
    pts = quad(p)
    c = pts.mean(0)
    n = unit(cross(pts[1] - pts[0], pts[0] - pts[2]))
    cam = np.r_[pose_from(c + n * 141.0 - Y * 9.0 + Z * 15.0, c - Y * 8.3 + Z * 11.0), C[95][6:]]
    # camera axes in badge-local mm so that rotations and translations
    # remain well conditioned only a few inches from the stamping.
    t = np.eye(3)
    cam[3:6] += rotation(cam) @ c

    def field(x):
        return np.r_[x[:6], x[6:], cam[9:]]

    def residual(u):
        v = field(u)
        err = (project(v, pts - c) - tag[94]).ravel() / 1.72
        return np.r_[
            err,
            (u[6:] - cam[6:9]) / [27.0, 0.015, 0.017],
            rotation(v)[0, 2] / 0.089,
            (position(v) - n * 141.0) / [22.0, 48.0, 27.0],
        ]

    u = least_squares(residual, cam[:9].copy(), x_scale="jac", max_nfev=260).x
    v = field(u)
    v[3:6] -= rotation(v) @ c
    print(
        "pose",
        v[6:].round(4),
        position(v).round(2),
        "residual",
        np.round(project(v, pts) - tag[94], 2),
    )
    if save:
        commit(v, 94)
    return v


if __name__ == "__main__":
    import sys

    a, b = common()
    macro(b, "save" in sys.argv)
