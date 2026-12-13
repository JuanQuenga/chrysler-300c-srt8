"""Headlining, A, B and C pillar covers, belts, door cards, visors, carpeting."""

from forge import *
from canopy import roof, roofX, sill, wind, back, upper, lower, aperture, rail_data
from sheet import *
from emblem import lettering, flat
from instruments import plate, oblong, forward


def liner(m):
    # A separate inner roof with the moonroof cut through it
    u = ls(91, -1, 1)
    v = ls(69)
    p = polyline(
        roof(u, 0)[:, :2], roof(1, v)[:, :2], roof(u[::-1], 1)[:, :2], roof(-1, v[::-1])[:, :2]
    )
    hole = splitline(rounds(708.0, 915.0, 58.0, 9) + [2554.0, 0], 14.0, True)

    def ceiling(p):
        return roofX(*split(p)) - Z * 27.5

    sheet(m, "paper", ceiling, p, [hole], density=31, hint=-Z)
    m.band("headliner", ceiling(hole), 21.0 * Z, closed=True)
    m.tube("paper", ceiling(hole), 6.0, 8, True, Z)
    with m.mirror(False):
        x, h, g = rail_data()
        t = ls(8)
        cap = mixgrid(h - Z * 25.0, g - 18.0 * Y - Z * 7.0, t)
        k = step(2190.0, 1950.0, x) + step(3410.0, 3600.0, x)
        cap -= (
            col(4 * t * (1 - t))[None]
            * xyz((-10.0 + 18.0 * step(2222.0, 3322.0, x)) * k, 18.0 + 14.0 * k, 12.0 + 5.0 * k)[
                :, None
            ]
        )
        m.grid("paper", cap, -Y - Z * 0.4)
        m.tube("seal", cap[:, -1], 10.0, 7)
        m.band("headliner", cap[:, 0], Z * 26.0)
        m.band("seal", cap[:, -1], 18.0 * Y + 7.0 * Z)
        # broad light-colored trim on both windshield posts
        q = wind(1.0, ls(39))
        m.tube("paper", q + X * 25.0 - Y * 32.0 - Z * 23.0, 30.0, 13, axis=Y)
        q = back(1.0, ls(42))
        m.tube("paper", q - X * 23.0 - Y * 27.0 - Z * 26.0, 28.0, 13, axis=Y)
        # Upper B-pillar runs inside the two separate black outer door apertures.
        t = ls(25)
        q = aperture(2729.0 + 73 * t, 1008.0 + 343 * t)
        c = q - Y * 72.0
        v = ls(15, -pi * 0.56, pi * 0.56)
        inner = c[:, None] - col(cos(v))[None] * Y * 28.0 + col(sin(v))[None] * X * 55.0
        m.grid("paper", inner, -Y)
        m.band("paper", inner[:, [0, -1]][:, 0], 63.0 * Y + 4 * Z)
        m.band("paper", inner[:, -1], 63.0 * Y + 4 * Z)
        m.grid("black", inner + Y * 33.0, -Y)
        m.block("dash", [2731.0, 729.0, 661.0], [118.0, 101.0, 747.0], 34.0)
        m.cylinder("headliner", aperture(2774.0, 1231.0) - 113 * Y, -Y, 22.0, 16.0, 24, 2.0)
        # pull handles and sun visors
        for a in [2389.0, 3193.0]:
            m.tube(
                "paper",
                sample(
                    [
                        [a - 105.0, 631.0, 1361.0],
                        [a - 92.0, 607.0, 1356.0],
                        [a - 75.0, 599.0, 1353.0],
                        [a, 598.0, 1354.0],
                        [a + 75.0, 599.0, 1353.0],
                        [a + 95.0, 611.0, 1357.0],
                        [a + 104.0, 630.0, 1360.0],
                    ],
                    29,
                ),
                10.0,
                10,
                axis=Z,
            )
        with m.move(rot(Y, -0.08), [2133.0, 322.0, 1327.0]):
            m.block("paper", [0.0, 0.0, 0.0], [178.0, 423.0, 29.0], 14.0)
            m.block("headliner", [0.0, -24.0, -14.0], [109.0, 233.0, 4.0], 2.0)
        # webbing following the angle of the roof side trim
        for i, j in [(2778, 0), (3668, 1)]:
            if j:
                a = [
                    [3660, 611, 1216],
                    [3725, 661, 1087],
                    [3705, 665, 948],
                    [3601, 656, 729],
                    [3469, 643, 486],
                ]
            else:
                a = [
                    [2772, 600, 1231],
                    [2756, 644, 1185],
                    [2731, 688, 999],
                    [2661, 695, 827],
                    [2607, 689, 633],
                    [2568, 682, 331],
                ]
            x = sample(a, 24)
            m.bridge("belt", x - 23.0 * X, x + 23.0 * X, -Y)
            p = x[0]
            m.block("headliner", p, [72.0, 28.0, 56.0], 11.0)
            m.block("steel", p - Y * 13.0 - 16.0 * Z, [58.0, 7.0, 21.0], 3.0)
            m.block("black", p - Y * 17.0 - 16.0 * Z, [43.0, 2.0, 11.0], 0.8)
    m.block("paper", [2105.0, 0.0, 1344.0], [173.0, 213.0, 52.0], 18.0)
    for j in [-1.0, 1.0]:
        m.block("crystal", [2088.0, j * 50.0, 1318.0], [70.0, 71.0, 6.0], 3.0)
    # Interior mirror with stem and a prismatic cover
    m.cylinder("matte", [1907.0, 0.0, 1308.0], unit([0.84, 0, -1.0]), 14.8, 72.0, 28, 3.0)
    with m.move(rot(Z, -0.18) @ forward(-0.055), [1963.0, -3.0, 1254.0]):
        oblong(m, "seal", 0.0, 0.0, 0.0, 261.0, 66.0, 17.0, 34.0)
        oblong(m, "mirror", 0.0, 0.0, 1.0, 244.0, 53.0, 14.0, 3.0)
        m.block("matte", [0.0, -33.0, -7.0], [61.0, 15.0, 24.0], 4.0)


def floorpan(m):
    m.block("felt", [2432.0, 0.0, 225.0], [1900.0, 1480.0, 91.0], 39.0)
    # Toe board and firewall, floor, wheel tub closeouts
    for s in [-1.0, 1.0]:
        p = np.array(
            [
                [1423.0, s * 771.0, 893.0],
                [1508.0, s * 771.0, 369.0],
                [1766.0, s * 771.0, 264.0],
                [3246.0, s * 771.0, 261.0],
                [3361.0, s * 552.0, 278.0],
                [3511.0, s * 540.0, 296.0],
                [3777.0, s * 540.0, 635.0],
            ]
        )
        m.bridge("felt", p, p - np.array([0, s * 772.0, 0]), Z)
        m.block("felt", [1536.0, s * 383.0, 547.0], [238.0, 774.0, 715.0], 62.0)
        for x, w in [(2041.0, 629.0), (3040.0, 506.0)]:
            m.block("felt", [x, s * 391.0, 273.0], [w, 534.0, 16.0], 8.0)
            a = flatloop([x, s * 391.0, 280.0], X, Y, rounds(w - 27.0, 512.0, 51.0, 8))
            m.tube("belt", a, 3.3, 7, True, axis=Z)
        lettering(
            m,
            "piping",
            flat([2080.0, s * 595.0, 281.0], Z, -X),
            "CHRYSLER",
            174.0,
            16.0,
            0.81,
            -0.8,
            reduce=0.005,
        )
        m.block("seal", [2522.0, s * 766.0, 266.0], [1710.0, 96.0, 38.0], 22.0)
        for cx, l in [(2106.0, 706.0), (3118.0, 433.0)]:
            m.block("steel", [cx, s * 815.0, 285.0], [l, 61.0, 9.0], 4.0)
            m.block("satin", [cx, s * 815.0, 289.0], [l - 24.0, 43.0, 4.0], 1.8)
    for y, w in [(-331.0, 50.0), (-473.0, 103.0)]:
        with m.move(rot(Y, 0.38), [1762.0, y, 389.0]):
            m.block("black", [0.0, 0.0, 0.0], [25.0, w, 94.0], 9.0)
            for z in ls(7, -37.0, 37.0):
                m.block("seal", [12.0, 0.0, z], [8.0, w - 6.0, 5.5], 2.0)
    m.block("felt", [3898.0, 0.0, 695.0], [223.0, 1062.0, 612.0], 92.0)
    # rear parcel shelf follows the lower edge of the backlight
    t = ls(77, -1, 1)
    a = back(t, 0.0)
    b = xyz(3769.0 + 31 * t * t, t * 747.0, 1022.0 + 8.7 * t * t)
    q = mixgrid(b, a - Z * 17.0, ls(12))
    m.grid("dash", q, Z)
    m.band("seal", a, -33.0 * Z)
    m.band("felt", b, -143.0 * Z)
    for s in [-1.0, 1.0]:
        with m.move(rot(Y, -0.157), [4020.0, s * 416.0, 1051.0]):
            m.cylinder("seal", [0.0, 0.0, -3.0], Z, 83.0, 6.0, 33)
            for r in range(12, 84, 8):
                m.tube(
                    "black", flatloop([0.0, 0.0, 3.0], X, Y, oval(r, r, 34)), 1.28, 5, True, axis=Z
                )


def door(m, front=True):
    xa, xb = (1552.0, 2690.0) if front else (2691.0, 3652.0)
    x = ls(71, xa, xb)
    u = x - (xa + xb) / 2
    edge = lower(x)
    b = step(1520, 1760, x)
    thick = 10.0 * (u / 545.0) ** 2
    top = sill(x)
    rows = [
        top,
        xyz(x, top[:, 1] - 12.0, edge + 0.95),
        xyz(x, 763.0 - thick, edge - 0.5),
        xyz(x, 740.0 - thick, edge - 8.0),
        xyz(x, 733.0 - thick, edge - 19.0),
        xyz(x, 731.0 - thick, edge - 36.0),
        xyz(x, 733.0 - thick, edge - 58.0),
        xyz(x, 733.0 - thick, edge - 139.0),
        xyz(x, 756.0 - thick, edge - 159.0),
        xyz(x, 756.0 - thick, 771.0),
        xyz(x, 742.0 - thick, 611.0),
        xyz(x, 746.0 - thick, 308.0),
        xyz(x, 753.0 - thick, 264.0),
    ]
    p = np.stack(rows, 1)
    if not front:
        dq = step(3110.0, 3652.0, p[..., 0])
        # Rear door actually ends well before the wheel runout below the armrest.
        p[..., 0] -= dq * (
            249.0 * step(851.0, 609.0, p[..., 2]) + 28.0 * step(602.0, 342.0, p[..., 2])
        )
    m.grid("dash", p, -Y + Z * 0.24)
    for i, n in [(0, -X), (-1, X)]:
        m.disk("dash", p[i], n)
    m.tube("seal", top - 16.0 * Y - 1.7 * Z, 5.4, 7, axis=Y)
    x0 = 1956.0 if front else 2791.0
    x1 = 2590.0 if front else 3540.0
    d = ls(42, x0, x1)
    # satin upper blade, door release and leather armrest
    q = xyz(d, 721.0, lower(d) - 65.0)
    m.grid(
        "steel",
        np.stack(
            [
                q - 1.0 * Y - 13.0 * Z,
                q - 3.0 * Y - 11.0 * Z,
                q - 4.0 * Y + 9.0 * Z,
                q + 2.0 * Y + 14.0 * Z,
            ],
            1,
        ),
        -Y,
    )
    m.tube("satin", q - Y * 4 + 10 * Z, 1.52, 6, axis=Z)
    pos = np.array([x0 + 63.0, 712.0, lower(x0) - 84.0])
    m.block("trim", pos, [144.0, 25.0, 62.0], 12.0)
    m.block("chrome", pos - Y * 18.0 + Z * 3.0, [106.0, 19.0, 21.0], 8.0)
    c = (x0 + x1) * 0.5
    m.block("black", [c, 724.0, 732.0], [x1 - x0, 105.0, 84.0], 41.0)
    m.block("leather", [c, 709.0, 761.0], [x1 - x0 - 18.0, 122.0, 49.0], 23.0)
    m.block("trim", [c - 73.0, 693.0, 784.0], [179.0, 54.0, 9.0], 4.0)
    for j in range(4):
        m.block("black", [c - 125.0 + j * 32.0, 688.0, 792.0], [25.0, 30.0, 8.0], 3.0)
    m.block("darksteel", [c + 69.0, 661.0, 739.0], [140.0, 21.0, 48.0], 10.0)
    m.block("trim", [c + 69.0, 650.0, 739.0], [130.0, 9.0, 38.0], 4.0)
    if front:
        p = np.array([x0 - 162.0, 735.0, 482.0])
        m.cylinder("matte", p, -Y, 99.0, 38.0, 38, 5.0)
        m.cylinder("seal", p - 37 * Y, -Y, 79.0, 3.0, 38, 1.0)
        m.block("amber", [2242.0, 722.0, 382.0], [73.0, 29.0, 24.0], 6.0)
    # dark returns close off the shell against the carpet
    m.band("felt", xyz(linear(xa, xb if front else 3380.0, ls(len(x))), 750.0, 276.0), 94.0 * Y)


def clear_tubs(m):
    # The floor, rear lower door surfaces and bench follow the actual wheel tubs.
    # Keep interior surfaces behind the liners, including on the far side of the car.
    for p in m.items:
        x, y, z = split(p.v)
        if max(x) < 3310:
            continue
        rho = np.hypot(x - 3911.0, (z - 360.0).clip(0.0))
        fac = step(559.0, 466.0, rho) * step(844.0, 780.0, z)
        q = abs(y)
        inner = linear(q, 506.0 + 0.034 * (q - 506.0), step(467.0, 515.0, q))
        p.v[:, 1] = np.sign(y) * linear(q, inner, fac)


def build(m):
    with m.group("Roof lining"):
        liner(m)
    with m.group("Carpet and shelf"):
        floorpan(m)
    with m.mirror():
        with m.group("Front door panel"):
            door(m)
        with m.group("Rear door panel"):
            door(m, False)


if __name__ == "__main__":
    from quick import read_model

    m = read_model("cockpit")
    build(m)
    clear_tubs(m)
    m.audit()
    m.save(WORK / "inside.pkl")
    q = read_model("exterior")
    q.items.extend(m.items)
    q.save(WORK / "seated.pkl")
    q.audit()
