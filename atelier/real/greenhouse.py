"""True-length header, daylight opening and sash registration. Grid points in camera 04."""

from draft import *
from windscreens import glass, rim
from scipy.interpolate import PchipInterpolator

# Tangent and rim fit. The lower front station leaves room for the cowl and wiper seals.
WG = np.array(
    [
        1332,
        1014.0,
        1566,
        791,
        984,
        1908.0,
        1376.06,
        2088,
        625.6,
        1357.15,
        5.88,
        -1.1,
        -13.7,
        13.0,
        4.2,
    ]
)
BG = np.array(
    [
        4359.1,
        1124.74,
        4205,
        674,
        1091,
        3794.4,
        1387.95,
        3685,
        595.82,
        1343.58,
        5.26,
        3.96,
        11.0,
        12.24,
        -7.44,
    ]
)
# side outline in view 4, including bright surround
upper04 = [
    [520, 597],
    [555, 565],
    [600, 534],
    [629, 516],
    [647, 508],
    [662, 504],
    [693, 501],
    [755, 499.2],
    [805, 499],
    [866, 499.8],
    [900, 501],
    [925, 502],
    [941, 505],
    [955, 511],
    [969, 520],
    [994, 542],
    [1017, 564],
    [1024, 574],
]
lower04 = [
    [520, 599],
    [550, 598],
    [620, 594],
    [703, 591.2],
    [783, 588],
    [840, 585.6],
    [918, 582.4],
    [1003, 580.5],
    [1024, 580],
]
B04 = [
    [763, 582.5],
    [778, 499.2],
    [797, 499.1],
    [781, 587.6],
    [811, 582],
    [814, 499],
    [975, 579],
    [975, 526],
]


def pane(x, z, A=np.array([824.0, 655.0, 19.0, -5.0, -7.0, -10.0])):
    h = (z - 1000.0) / 360.0
    d = (x - 2720.0) / 1000.0
    a, b, k, n, m, e = A
    return a + (b - a) * h + 4 * k * h * (1 - h) + n * d + m * d * d + e * h * d


def on_side(i, pts, A=None, dy=0):
    y = side(i) * 780.0
    for _ in range(8):
        v = plane(C[i], pts, 1, y)
        y = side(i) * (pane(v[:, 0], v[:, 2], *([A] if A is not None else [])) + dy)
    return v * [1, side(i), 1]


if __name__ == "__main__":
    a, b, m = (on_side(4, x) for x in [upper04, lower04, B04])
    print(np.round(np.vstack((a, b, m)), 1))
    issue(
        [sample(a), sample(b), m[:2], m[2:4], m[4:6], m[6:]],
        [4, 1, 7, 13, 11, 18],
        dst="sideglass",
        maxsize=(490, 157),
        cols=2,
    )
# Outside contour of the bright strip and the width of each B-pillar reveal.
# Groups are treated as 2D curves. Different rows need no point correspondences.
data = {
    4: (
        [
            [520, 596],
            [555, 566],
            [600, 534.5],
            [629, 516],
            [647, 508],
            [669, 503],
            [693, 501],
            [735, 500],
            [780, 499],
            [805, 499],
            [866, 499.8],
            [900, 501],
            [925, 503],
            [941, 507],
            [952, 513],
            [977, 535],
            [1002, 560],
            [1014, 573.5],
        ],
        [
            [520, 600],
            [547, 598],
            [620, 594],
            [703, 591.2],
            [783, 588],
            [840, 585.6],
            [918, 582.4],
            [1003, 580.5],
            [1013, 579.5],
        ],
        [[797, 499], [783, 582]],
        [[776, 500], [763, 582]],
        [[815, 500], [809, 581]],
    ),
    13: (
        [
            [1024, 579],
            [990, 554],
            [945, 521],
            [917, 503],
            [893, 493],
            [874, 490],
            [831, 487],
            [754, 484],
            [718, 484],
            [644, 486],
            [610, 489],
            [601, 492],
            [593, 498],
            [579, 513],
            [563, 532],
            [539, 568],
        ],
        [
            [1030, 584],
            [958, 581],
            [900, 580],
            [820, 578],
            [787, 577],
            [684, 576],
            [626, 574],
            [539, 573],
        ],
        [[755, 485], [785, 571]],
        [[773, 485], [801, 571]],
        [[739, 485], [761, 570]],
    ),
    1: (
        [
            [825, 566],
            [836, 542],
            [857, 504],
            [877, 470],
            [888, 466],
            [900, 463],
            [930, 458],
            [978, 455.5],
            [1000, 455],
            [1030, 456],
            [1056, 458.5],
            [1067, 463],
            [1083, 476],
            [1098, 493],
            [1122, 520],
        ],
        [[826, 570], [867, 564], [914, 554], [982, 544], [1006, 540], [1060, 531], [1117, 524]],
        [[979, 455], [1004, 536]],
        [[969, 457], [989, 537]],
        [[988, 456], [1018, 533]],
    ),
    7: (
        [
            [311, 482],
            [340, 452],
            [364, 426],
            [387, 405],
            [402, 399],
            [431, 396],
            [473, 397],
            [499, 400],
            [525, 404],
            [544, 409],
            [551, 414],
            [554, 445],
            [557, 476],
            [561, 505],
        ],
        [[309, 487], [343, 488], [382, 491], [419, 496], [474, 502], [534, 511], [555, 515]],
        [[468, 397], [420, 488]],
        [[460, 397], [409, 488]],
        [[479, 399], [434, 490]],
    ),
    11: (
        [
            [1102, 551],
            [1065, 515],
            [1041, 495],
            [1019, 480],
            [1001, 472],
            [979, 468],
            [947, 466],
            [925, 465],
            [880, 466],
            [843, 469],
            [830, 472],
            [826, 483],
            [810, 526],
            [802, 551],
        ],
        [[1102, 556], [1030, 555], [973, 555], [908, 555], [847, 556], [808, 557]],
        [[923, 465], [969, 551]],
        [[932, 466], [978, 550]],
        [[910, 466], [951, 549]],
    ),
}
init = np.array(
    [
        824.0,
        655.0,
        12.0,
        -5.0,
        -7.0,
        -8.0,
        1674,
        979,
        1997,
        1224,
        2175,
        1320,
        2284,
        1345,
        2530,
        1357,
        2834,
        1360,
        3200,
        1353,
        3350,
        1342,
        3440,
        1301,
        3550,
        1202,
        3679,
        1063,
        970,
        1015,
        1040,
        2797,
        2726,
        2714,
        2652,
        2870,
        2820,
    ],
    float,
)


def lines(params, all=False):
    a = params[:6]
    front = params[6:-9].reshape(-1, 2)
    vals = front[:, 0]
    height = front[:, 1]
    upper = CubicSpline(vals, height, bc_type="natural")
    lower = CubicSpline([vals[0], 2720, vals[-1]], params[-9:-6])

    def q(x, z):
        return XYZ(x, pane(x, z, a), z)

    x = np.linspace(vals[0], vals[-1], 140)

    def pillars(x, y):
        t = np.linspace(0, 1, 30)
        u = x + (y - x) * t
        return q(u, upper(x) * (1 - t) + (lower(y) + 20) * t)

    if all:
        return upper, lower, q
    return [q(x, upper(x)), q(x, lower(x)), *[pillars(*z) for z in params[-6:].reshape(-1, 2)]]


def fit_side():
    def cost(p):
        curves = lines(p)
        out = [
            (p - init)
            / np.r_[[9, 9, 8, 10, 8, 12], np.tile([15, 10], 11), [6, 8, 9], np.full(6, 13)]
        ]
        for i, groups in data.items():
            for j, (g, v) in enumerate(zip(groups, curves)):
                q = uv(i, v)
                weight = 1.0 if j < 3 else 0.7
                out.append(line_delta(q, g).ravel() * weight)
                if j < 2:
                    out.append((q[[0, -1]] - np.asarray(g)[[0, -1]]).ravel() * 0.43)
        return np.concatenate(out)

    val = multiview(cost, init)
    print(np.round(val, 2))
    print(np.round(np.vstack([np.c_[xy[0], xy[-1]].T for xy in lines(val)]), 1))
    issue(lines(val), [4, 1, 7, 13, 11, 0], dst="side-fitted", maxsize=(500, 176), cols=2)


if __name__ == "__main__":
    fit_side()
