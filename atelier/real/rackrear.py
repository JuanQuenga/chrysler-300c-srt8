"""Register the up-angle rear view to the factory outlets and the plate pocket."""

from quick import *
from draft import line_delta
from rear_measure import pipeline
import apron as a
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def exhaust():
    t = ls(191, 0.0, 2.0 * pi)
    return [
        (
            pipeline([4910.0, -515.7, 298.25, 44.52, -0.088, 0.569], t),
            [
                [181.7, 289.5],
                [189.9, 266.4],
                [201.5, 254.5],
                [222.3, 246.4],
                [236.1, 247.1],
                [253.6, 254.1],
                [266.9, 273.1],
                [269.4, 291.3],
                [263.8, 314.8],
                [247.4, 332.9],
                [227.4, 340.6],
                [213.5, 339.7],
                [194.4, 328.3],
                [183.6, 309.9],
            ],
        ),
        (
            pipeline([4910.0, 522.45, 286.6, 44.52, 0.088, 0.569], t),
            [
                [1203.2, 291.6],
                [1211.4, 269.1],
                [1229.3, 255.8],
                [1241.5, 251.3],
                [1255.9, 251.1],
                [1275.9, 260.2],
                [1289.9, 282.5],
                [1291.3, 296.9],
                [1288.6, 313.4],
                [1276.1, 332.9],
                [1263.4, 341.4],
                [1247.1, 345.6],
                [1227.5, 339.8],
                [1209.8, 320.5],
                [1203.4, 305.0],
            ],
        ),
    ]


def anchors():
    P = np.array(
        [
            [*a.face(np.array([-364.0, 364.0]), np.array([605.46, 605.46]))],
            [[4931.73, -89.11, 602.93], [4931.73, 89.11, 602.93]],
            [*a.face(np.array([-314.0, 314.0]), np.array([631.9, 631.9]))],
            [*a.face(np.array([-294.0, 294.0]), np.array([451.0, 451.0]))],
            [*a.location(np.array([-810.0, 810.0]), np.array([375.0, 375.0]))],
        ]
    )
    v = np.array(
        [
            [[407, 65.1], [1046, 67.1]],
            [[651.4, 82.4], [805.8, 82.9]],
            [[455.6, 50.3], [1004.1, 49.9]],
            [[460.9, 152.1], [997, 152.4]],
            [[36, 265], [1423, 269]],
        ]
    )
    return P.reshape(-1, 3), v.reshape(-1, 2), np.repeat(np.array([4.1, 2.7, 4.2, 6.7, 67.0]), 2)


def ringlines():
    return [
        (
            a.face(ls(193, -323.0, 323.0), 633.0),
            [
                [467, 44.1],
                [488, 41.5],
                [541, 35.6],
                [606, 29.8],
                [653, 26.6],
                [720, 25.2],
                [822, 27.9],
                [901, 33.2],
                [981, 42.4],
            ],
            3.2,
        ),
        (
            a.location(ls(275, -898.0, 898.0), 370.0),
            [
                [320, 188.1],
                [462, 179.1],
                [632, 172.8],
                [714, 172.2],
                [860, 174.4],
                [994, 179.9],
                [1151, 190.4],
            ],
            6.8,
        ),
    ]


def fit():
    p0 = pose_from([5782.0, 0.0, -672.0], [3700.0, 0.0, 666.0])
    start = np.r_[p0, 1185.0, 0.086, -0.14, 720.44, 545.2]
    p, v, w = anchors()
    pipes = exhaust()
    Q = ringlines()

    def err(c):
        r = (project(c, p) - v) / w[:, None]
        t = np.hstack([line_delta(project(c, ring), coords).ravel() for ring, coords in pipes])
        g = np.hstack([line_delta(project(c, ring), coords).ravel() / k for ring, coords, k in Q])
        e = np.r_[
            r.ravel(),
            t / 1.72,
            g,
            (c[6:] - start[6:]) / [61.0, 0.027, 0.046, 21.0, 21.0],
            rotation(c)[0, 2] / 0.025,
            position(c)[1] / 67.0,
        ]
        return e

    c = start
    for a0 in [25.0, 2.0, 1.0]:
        c = least_squares(err, c, loss="soft_l1", f_scale=a0, x_scale="jac").x
    print("lens", c[6:], "eye", position(c), "axis", rotation(c)[2])
    print("obs and residuals", np.c_[v, project(c, p) - v].round(2))
    print("tube errors", np.percentile(abs(err(c)[10:65]), [25, 50, 95]))
    return c


def show(c):
    original = shot(53)
    im = np.asarray(original).copy()
    p, v, w = anchors()
    for j, pp in enumerate(
        [
            a.face_q(a.plate_outline()),
            a.location(ls(221, -964.0, 964.0), 370.0),
            a.location(ls(221, -964.0, 964.0), 315.0),
            *[x[0] for x in exhaust()],
        ]
    ):
        pix = project(c, pp)
        cv2.polylines(im, [np.rint(pix * 16).astype("i")], False, (48, 244, 255), 1, cv2.LINE_AA, 4)
    for t in project(c, p):
        cv2.circle(im, np.rint(t).astype("i"), 3, (64, 254, 77), -1)
    Image.fromarray(im[:390]).save(WORK / "well53.jpg", quality=95)


def commit(c, i=53):
    path = A / "macro-cameras.json"
    d = json.loads(path.read_text())
    d[str(i)] = c.tolist()
    path.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    import sys

    c = fit()
    show(c)
    if "save" in sys.argv:
        commit(c)
