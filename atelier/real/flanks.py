from sides import *
from sheet import *
from scipy.optimize import brentq
from strakes import step as stepRail
import silltool


def door_paths():
    f = sample(
        [
            [1618, 978],
            [1578.3, 941],
            [1553.5, 905],
            [1534.2, 863],
            [1523.5, 784],
            [1517.6, 660],
            [1517.7, 565],
            [1520.4, 501],
            [1526.7, 412],
            [1535.6, 341],
            [1550, 260.2],
        ],
        134,
    )
    b = sample(
        [
            [2729, 1016],
            [2712.2, 998],
            [2704.2, 981],
            [2694.7, 949],
            [2684.5, 889],
            [2680.3, 770],
            [2678.1, 608],
            [2680.1, 434],
            [2687.4, 272],
        ],
        141,
    )
    r = sample(
        [
            [3726, 1050],
            [3731.8, 1003],
            [3736.1, 946],
            [3733.3, 878],
            [3726, 822],
            [3718, 804],
            [3704, 787],
            [3644, 748],
            [3595, 711],
            [3556, 674],
            [3524, 630],
            [3495, 583],
            [3477.25, 537],
            [3446, 421],
            [3432.5, 321],
            [3426.2, 278.7],
        ],
        177,
    )
    return [f, b, r]


A0, A1 = arches
t0 = brentq(lambda t: A0.curve(t)[2] - sillZ(A0.curve(t)[0]), 0.61, 1.0)
t1 = brentq(lambda t: A1.curve(t)[2] - sillZ(A1.curve(t)[0]), 0, 0.28)
fitted = [seq(ls(219), t0, A0.tAtZ(668)), seq(ls(223), t1, A1.tAtZ(715.51, True))]


def band_paths():
    # The two bumper skins meet the cut lips, with a slight rise rearwards.
    f = A0.at(A0.tAtZ(668))
    r = A1.at(A1.tAtZ(715.51, True))
    return [
        sample([[269, 681], [345, 676], [429, 672], [516, 669], f], 71),
        sample(
            [
                r,
                [4213.0, 717.03],
                [4270.0, 718.90],
                [4350.0, 721.26],
                [4430.0, 724.87],
                [4508.0, 729.06],
                [4586.0, 733.0],
            ],
            84,
        ),
    ]


def flap():
    # Nine photographed shut lines. Stamp the opening across the crease
    # in the same (station, height) domain as the outer flank.
    p, t = split(splitline(rounds(187.05, 131.35, 18.14, 14), 3.18, True))
    v = t / 131.35
    return uv(
        3987.76
        + p
        - 2.59 * v
        - 0.577 * (v * v - 0.25)
        - 6.104 * (v**3 - 0.25 * v)
        + p * v * 0.01837,
        974.27 + t + 0.01720 * p,
    )


class FuelSeam(Crease):
    def __init__(self):
        super().__init__(flap(), 3.51, 2.55, 3.35, True)
        self.offset = self.half + np.array(
            [-0.84, -0.48, -0.11, 0.07, 0.21, 0.44, 0.73, 1.12, 1.64, 2.25, 3.12, 4.08, 5.15]
        )
        self.profile = PchipInterpolator(
            np.r_[0.0, self.offset],
            [
                3.35,
                3.35,
                3.24,
                2.48,
                1.93,
                1.52,
                1.09,
                0.778,
                0.48,
                0.243,
                0.109,
                0.046,
                0.014,
                0.0,
            ],
        )


def guidepts():
    guides = []
    q = ls(46, 269.0, 445.0)
    u = ls(48, 269.0, 440.0)
    for d in [1.3, 2.6, 4.35, 6.75, 9.4, 13.0, 16.5, 21.5, 27.5, 34.5, 41.5, 51.5]:
        guides.append(uv(u, frontFloor(u) + d))
    for d in [-12.0, -7.0, -5.2, -3.8, -2.8, -1.5, -0.76, 0.26, 1.35, 2.34, 3.17, 4.86, 8.0, 13.0]:
        guides.append(uv(q, lip_line(q) + d))
    for tra in [FR, RR]:
        v = ls(113, frontFloor(FR) if tra == FR else aftFloor(RR), top(tra)[2])
        for off in [1.8, 4, 8, 15]:
            guides.append(uv(tra + (off if tra == FR else -off), v))
    for x in [np.arange(FR, 1487, 6.5), np.arange(1487, 3701, 12.0), np.arange(3701, RR + 1, 7.0)]:
        s = top(x)[:, 2]
        for off in [0.72, 1.42, 2.48, 4, 6.2, 9, 15, 22, 31, 44, 60, 77, 97]:
            guides.append(uv(x, s - off))
        c = crown(x)[:, 2]
        for off in [-27, -15, -8, -4, -2, 0, 2, 4, 8, 14, 21, 32]:
            guides.append(uv(x, c + off))
    gx = ls(178, 3520.0, 4585.0)
    for d in [-6.0, -3.0, -1.0, 1.0, 3.0, 6.0, 10.0]:
        guides.append(uv(gx, crown(gx)[:, 2] + d))
    for a, t in zip(arches, fitted):
        if a.num == 0:
            for d in [
                29.3,
                31.05,
                33.8,
                35.5,
                37.1,
                43.6,
                97.0,
                100.0,
                102.5,
                107.3,
                110.0,
                112.6,
                115.0,
            ]:
                guides.append(a.at(ls(315, 0.145, 0.795), d))
        for d in [
            1.0,
            2.4,
            4.8,
            8.4,
            14.0,
            21.0,
            26.0,
            32.0,
            39.0,
            48.0,
            58.0,
            68.0,
            80.0,
            92.0,
            105.0,
            118.0,
            132.0,
            150.0,
        ]:
            guides.append(a.at(t, d))
    if os.getenv("FILL_WING", "1"):
        x = seq(ls(69, 269.1, 534.0), ls(89, 536.0, 1092.0), ls(38, 1095.0, 1230.0))
        u = ls(68, 0.14, 1.0)
        z = linear(top(x)[:, 2, None], np.maximum(585.0, top(x)[:, 2, None] - 264.0), u**1.77)
        guides.append(uv(x[:, None], z).reshape(-1, 2))
        for d in seq(ls(11, 28.0, 43.0), ls(17, 44.8, 93.0), ls(17, 94.2, 131.8)):
            guides.append(arches[0].at(ls(207, 0.198, 0.784), d))
    if not os.getenv("COARSE_ARCH"):
        # Tighter strips over the small fillets where the opening land joins
        # the fender bulge and the bulge flows back into the shoulder.
        s = ls(244, 0.366, 0.757)
        stations = seq(
            ls(16, 25.7, 52.0), ls(14, 54.5, 94.0), ls(26, 96.2, 142.0), 145.0, 149.0, 154.0
        )
        for d in stations:
            guides.append(arches[1].at(s, d))
    from fenderform import guides as line

    guides.append(line())
    from pockets import guides as die

    guides.extend(die())
    from doorfield import line_height

    x = seq(ls(184, 1347.0, 3449.0), ls(45, 1451.0, 1576.0))
    sill = sillZ(x)
    for off in [1.02, 2.4, 3.9, 5.2, 6.7, 8.2, 11.0, 16.0, 21.0]:
        guides.append(uv(x, silltool.top_edge(x) + off))
    for off in [
        -12.0,
        -8.0,
        -5.0,
        -3.0,
        -1.48,
        -0.35,
        0.86,
        2.0,
        3.0,
        5.0,
        7.0,
        12.0,
        19.0,
        29.0,
        42.0,
        63.0,
    ]:
        guides.append(uv(x, sill + line_height(x) + off))
    from valance import ridge_height

    x = ls(76, 4347.0, 4586.0)
    xw = nominal(x, 360.0)[:, 0]
    for d in [
        -15.0,
        -11.0,
        -9.7,
        -8.0,
        -7.0,
        -6.0,
        -4.5,
        -3.0,
        -0.9,
        0.6,
        2.0,
        4.0,
        6.0,
        8.0,
        11.0,
        15.0,
    ]:
        guides.append(uv(x, ridge_height(xw) + d))
    return guides


def edges():
    backbone = seq(
        ls(69, FR, 545),
        ls(92, 545, 1428),
        ls(32, 1428, 1680),
        ls(138, 1680, 3675),
        ls(56, 3675, 4205),
        ls(53, 4205, RR),
        1618.0,
        2729.0,
        3726.0,
    )
    front = seq(ls(66, 183, 664), ls(32, 664, 780), [681, 724, 752, 772])
    # Share the bumper's own vertices where its lower crease meets this edge.
    from fascia import chin_section

    crease = chin_section(np.array([880.0]))[0][0, :13, 2]
    front = front[np.min(abs(front[:, None] - crease), axis=1) > 0.9]
    front = np.sort(np.r_[front, crease])
    aftz = seq(ls(66, 296.89, 733), ls(67, 733, 1061), [951], ls(34, 349, 374))
    t = top(backbone)
    right = uv(RR, aftz)
    left = uv(FR, front)
    fp = ls(32, FR, A0.p[0, 0])
    rp = ls(36, A1.p[-1, 0], RR)
    rocker = seq(ls(167, A0.curve(t0)[0], A1.curve(t1)[0]), 1550.0, 2687.4, 3426.2)
    s = uv(rocker, silltool.top_edge(rocker))
    return [
        uv(backbone, t[:, 2]),
        right[::-1],
        uv(rp, aftFloor(rp))[::-1],
        A1.at(fitted[1][fitted[1] >= t1])[::-1],
        s[::-1],
        A0.at(fitted[0][fitted[0] <= t0])[::-1],
        uv(fp, frontFloor(fp))[::-1],
        left,
    ]


def build_side(m, driver=False):
    allg = guidepts()
    parts = door_paths() + band_paths()
    creases = [
        Crease(p, 3.9 if i < 3 else 3.3, 1.9, 3.65 if i < 3 else 2.9) for i, p in enumerate(parts)
    ]
    from bumpergap import BackSeam

    creases[4] = BackSeam(parts[4])
    if driver:
        creases.append(FuelSeam())
    rim = polyline(*edges())
    P, F = tracked_domain(rim, allg, creases, density=13.2)

    def groups(q):
        x, z = q.T
        front, middle, rear = (np.interp(z, *p[::-1, ::-1].T) for p in parts[:3])
        a, b = (np.interp(x, *p.T) for p in parts[3:])
        labels = np.select(
            [x < front, x < middle, x < rear],
            ["Front wing", "Front door", "Rear door"],
            default="Quarter",
        ).astype("<U32")
        labels[(x < 850) & (z < a)] = "Front fascia"
        labels[(x > 3960) & (z < b)] = "Rear fascia"
        if driver:
            labels[shapely.contains_xy(Polygon(flap()), x, z)] = "Fuel door"
        return np.char.add(labels, " LH" if driver else " RH")

    def skin(p):
        v = sp(p)
        # Sampling the left derivative just outside the lamp aperture would
        # read the unformed blank. Extrapolate the actual wing instead.
        behind = p[:, 0] < FR
        if np.any(behind):
            w = p[behind].copy()
            w[:, 0] = 2.0 * FR - w[:, 0]
            r = sp(w)
            w[:, 0] = FR
            v[behind] = 2.0 * sp(w) - r
        return creases[4].project(p, v)

    grooved(m, "red", skin, P, F, creases, Y, groups)


def build_sill(m):
    p = edges()[4][::-1]
    # Short removable cap at the lower end of each fender. In the photographs
    # it follows the front shut line into the rocker. The lower sill stays
    # continuous below the division between the two doors.
    joint = 1550.0
    x = seq(
        p[:, 0][abs(p[:, 0] - joint) > 8],
        joint
        + np.array(
            [
                -8.0,
                -5.0,
                -3.0,
                -2.45,
                -1.8,
                -1.45,
                -1.27,
                -1.04,
                0.0,
                1.04,
                1.27,
                1.45,
                1.8,
                2.45,
                3.0,
                5.0,
                8.0,
            ]
        ),
    )
    seam, Q = silltool.make(x, t0, t1, joint)
    m.grid("gap", seam, Y)
    d = x - joint
    low = int(np.argmin(abs(d + 1.04)))
    high = int(np.argmin(abs(d - 1.04)))
    m.grid("red", Q[: low + 1], Y)
    m.grid("red", Q[high:], Y)
    m.grid("gap", Q[low : high + 1], Y)
    m.bridge("liner", Q[:, -1], Q[:, -1] - Y * 145, -Z)


def wells(m, full=True):
    for j, (a, t) in enumerate(zip(arches, fitted)):
        p = a.curve(t)
        q = a.at(t)
        d = unit(a.curve(t, 1)[..., [0, 2]])
        lift = xyz(d[:, 1], 0, -d[:, 0])
        w = xyz(p[:, 0], p[:, 1] - 1.3, p[:, 2])
        m.grid(
            "red",
            np.stack(
                [
                    p,
                    p + lift * 0.9 - 0.18 * Y,
                    w + lift * 1.65,
                    w - 2 * Y + lift * 1.7,
                    w - Y * 8 + lift,
                ],
                1,
            ),
            lift + Y * 0.4,
        )
        m.band("return", w - Y * 8 + lift, -Y * 17 - lift * 1.25, lift)
        if not full:
            continue
        inner = p - Y * 25 - lift * 0.25
        shell = xyz(p[:, 0], 554, p[:, 2])
        m.grid(
            "liner",
            np.stack(
                [
                    inner,
                    inner - 2 * Y - 15 * lift,
                    inner - 36 * Y - 19 * lift,
                    shell - 19 * lift,
                    shell,
                ],
                1,
            ),
            lift,
        )
        m.disk(
            "liner", shell, Y, center=np.array([863.0 + 3048.0 * j, 554, 353.4 if not j else 364.4])
        )


def full(m):
    start = len(m.items)
    build_side(m)
    with m.move(np.diag([1, -1, 1])):
        build_side(m, True)
    with m.mirror():
        with m.group("Rocker cladding"):
            build_sill(m)
        with m.group("Arch returns"):
            wells(m)
    silltool.caps(m.items[start:])


if __name__ == "__main__":
    import time

    a = time.time()
    m = Model()
    full(m)
    print("time", time.time() - a)
    m.audit()
    m.save(WORK / "sides.pkl")
    m.glb(WORK / "sides.glb")
