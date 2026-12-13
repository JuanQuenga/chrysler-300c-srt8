"""Rectified wheel measurements. Sample reference photographs only for deriving geometry."""

from optics import *
from board import shot
from draft import C, P
from marks import side
from forge import *
from scipy.optimize import least_squares


def spec(r):
    return (863.0 + 3048.0 * r, 800.1 + 1.27 * r, 353.4 if not r else 358.4)


def coords(r, sgn, x, y, d):
    x0, y0, z = spec(r)
    return xyz(x0 - sgn * x, (y0 + d) * sgn, z + y)


def arc3(r, sgn, radius, d, a):
    return coords(r, sgn, radius * cos(a), radius * sin(a), d)


def rectified():
    parts = []
    details = {}
    for sgn, ids in [(-1, [2, 3, 4, 5, 6]), (1, [12, 13, 14, 15, 16])]:
        for r in (0, 1):
            row = []
            angles = []
            for i in ids:
                # map each material location on the rim face back to its camera
                y, x = np.mgrid[0:248, 0:248]
                X = (x - 123.5) * 2.315
                Y = -(y - 123.5) * 2.315
                d = linear(67.0, 121.0, step(42.0, 110.0, np.hypot(X, Y)))
                v = coords(r, sgn, X, Y, d)
                p = project(C[i], v)
                im = np.asarray(shot(i))
                img = cv2.remap(im, p.astype("f"), None, cv2.INTER_LANCZOS4)
                cv2.putText(
                    img,
                    str(i),
                    (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 222, 70),
                    1,
                    cv2.LINE_AA,
                )
                row.append(img)
                a = np.deg2rad(np.arange(1440) * 0.25)
                q = arc3(r, sgn, ls(14, 102, 246)[:, None], np.array([116.0]), a[None, :])
                colors = cv2.remap(im, project(C[i], q).astype("f"), None, cv2.INTER_LINEAR)
                y = colors.mean(axis=(0, 2))
                phase = (np.angle((y * np.exp(10j * a)).sum()) * 180 / np.pi / 10 + 36.0) % 36.0
                angles.append(round(phase, 2))
            parts.append(np.hstack(row))
            print(sgn, r, angles)
    cv2.imwrite(str(WORK / "machining.jpg"), np.vstack(parts)[..., ::-1], [1, 93])


if __name__ == "__main__":
    rectified()
# Native pixels on the front close-up vehicle. The rear table below is in the 1120 px proof.
LUGS = [
    np.array([[803, 528], [749, 443], [657, 466], [646, 563], [737, 601.0]]),
    np.array([[641, 391], [578, 343], [518, 389], [541, 460], [618, 461.0]]) * 1440.0 / 1120.0,
]
RIMS = [
    np.array(
        [
            [227, 418],
            [239, 330],
            [299, 226],
            [402, 137],
            [534, 86],
            [662, 86],
            [796, 154],
            [892, 274],
            [925, 426],
            [888, 571],
            [825, 660],
            [719, 727],
            [571, 762],
            [441, 738],
            [345, 682],
            [266, 571],
            [232, 490],
        ]
    )
    / 0.8,
    np.array(
        [
            [239, 407],
            [270, 277],
            [348, 166],
            [452, 98],
            [574, 76],
            [723, 106],
            [832, 183],
            [901, 286],
            [919, 413],
            [877, 578],
            [801, 664],
            [676, 733],
            [573, 751],
            [446, 725],
            [331, 641],
            [267, 548],
        ]
    )
    * 1440
    / 1120,
]
TREADS = [
    np.array(
        [
            [136, 410],
            [160, 275],
            [262, 145],
            [365, 61],
            [463, 24],
            [582, 6],
            [742, 34],
            [909, 154],
            [991, 298],
            [1016, 437],
            [978, 594],
            [894, 717],
            [787, 795],
            [600, 856],
            [452, 839],
            [343, 798],
            [208, 667],
            [161, 577],
        ]
    )
    / 0.8,
    np.array(
        [
            [147, 400],
            [194, 233],
            [255, 149],
            [395, 49],
            [546, 7],
            [696, 20],
            [870, 103],
            [970, 236],
            [1005, 386],
            [965, 595],
            [855, 732],
            [680, 817],
            [572, 830],
            [438, 813],
            [298, 730],
            [177, 567],
        ]
    )
    * 1440
    / 1120,
]
CENTERS = np.array([[718.0, 517.0], [743.0, 524.0]])


def radial_distance(q, p):
    # nearest point against a closed projected lathe loop
    a = q
    b = np.roll(q, -1, axis=0) - a
    d = p[:, None] - a
    k = (dot(d, b) / dot(b, b).clip(0.001)).clip(0, 1)
    return np.min(norm(d - col(k) * b), axis=1)


def local(r, c, angle, sh, scl):
    # angle of the first lug in the wheel's own x-z plane
    q = arc3(r, -1, 57.5, 72.5, angle + np.arange(5) * pi * 0.4)
    seats = project(c, q)
    fits = project(c, coords(r, -1, 0, 0, 64.0))
    b = np.linspace(0, 2 * pi, 128, endpoint=False)
    o = project(c, arc3(r, -1, 269.3, 122.0, b))
    t = project(c, arc3(r, -1, 355.5, 75.0, b))
    return np.r_[
        ((seats - LUGS[r]) / 2.4).ravel(),
        (fits - CENTERS[r]) / 2.8,
        radial_distance(o, RIMS[r]) / 4.0,
        radial_distance(t, TREADS[r]) / 6.0,
    ]


def wheel_camera(r):
    n = 60 if r else 61
    phase = (17.0 if r else -5.9) * pi / 180.0
    x, y, z = spec(r)
    c0 = np.r_[
        pose_from([x, -y - 895, z + 27], [x, -y, z - 15]),
        1196.0,
        0.073,
        -0.13256,
        720.0,
        540.0,
        phase,
    ]

    def cost(p):
        c = p[:11]
        a = p[11]
        o = position(c)
        R = rotation(c)
        return np.r_[
            local(r, c, a, None, None),
            (c[6:] - c0[6:-1]) / [50.0, 0.026, 0.026, 48, 42],
            (o - [x, -y - 956, z + 25]) / [150.0, 270.0, 120.0],
            R[0, 2] / 0.026,
            (a - phase) / 0.041,
        ]

    p = least_squares(cost, c0, loss="soft_l1", max_nfev=360)
    print(
        n,
        "cam",
        p.x.round(3),
        "eye",
        position(p.x[:11]).round(1),
        "phase deg",
        round(p.x[-1] * 180 / pi, 2),
        "resid",
        p.fun.round(1),
    )
    return p.x[:11], p.x[11]


def macros():
    J = load_cameras("macro-cameras")
    for r in [0, 1]:
        n = 61 - r
        c, a = wheel_camera(r)
        J[n] = c
        img = np.array(shot(n))

        def loop(k, col):
            v = project(c, k)
            cv2.polylines(img, [np.rint(v * 8.0).astype("i")], False, col, 2, cv2.LINE_AA, shift=3)

        for R, d in [(269.3, 122.0), (257.0, 118.0), (355.5, 75.0), (76.0, 109.0), (57.5, 72.5)]:
            loop(arc3(r, -1, R, d, ls(100, 0, pi * 2)), (63, 247, 216))
        for j in range(10):
            R = ls(31, 65, 260)
            loop(
                arc3(r, -1, R, linear(94, 122, step(84.0, 245.0, R)), a + j * pi / 5), (255, 62, 91)
            )
        cv2.imwrite(
            str(WORK / f"check{n}.jpg"),
            cv2.resize(img[..., ::-1], (583, 438), interpolation=cv2.INTER_AREA),
        )
    json.dump(
        {str(k): v.tolist() for k, v in J.items()}, open(A / "macro-cameras.json", "w"), indent=1
    )


if __name__ == "__main__":
    macros()
