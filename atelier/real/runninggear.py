"""Visible underbody surfaces inferred from the lift views 48 to 58.
Display components are architectural envelopes and have no service dimensions.
"""

from forge import *
from sheet import *
from emblem import emboss, flat
from fascia import band


def sump(m):
    # undertray with kick-up behind the front lip
    a = np.array(
        [
            [271, 0],
            [275.0, 275.0],
            [298.0, 448.0],
            [314.0, 642.0],
            [355.0, 702.0],
            [420.0, 751.0],
            [449.0, 552.0],
            [639.0, 548.0],
            [711.0, 456.0],
            [1248.0, 440.0],
            [1276.0, 352.0],
            [1273.0, 0.0],
        ]
    )
    p = subdiv(np.vstack([a, a[-2:0:-1] * [1, -1]]), True, 1)

    def bottom(q, d=0):
        return xyz(
            *split(q),
            202.12 - 53.12 * step(209, 618, q[..., 0]) + d + 4.0 * step(881, 1244, q[..., 0]),
        )

    outline = splitline(p, 29.0, True)
    sheet(m, "black", lambda q: bottom(q, 0), outline, density=49, hint=-Z)
    m.band("liner", bottom(outline), Z * 19.0, closed=True)
    m.band("liner", bottom(outline) + Z * 19.0, X * 121.0 + Z * 12.0, closed=True)
    m.block("liner", [601.0, 0.0, 362.0], [690.0, 1020.0, 325.0], 45.0)
    m.block("matte", [427.0, 0.0, 585.0], [133.0, 1101.0, 408.0], 45.0)
    m.block("matte", [282.0, 0.0, 341.0], [118.0, 920.0, 186.0], 38.0)
    m.block("black", [881.0, 0.0, 317.0], [725.0, 926.0, 289.0], 41.0)
    # Sloping radiator, service access, recessed fastener points
    m.block("seal", [339.0, 0.0, 563.0], [29.0, 845.0, 481.0], 9.0)
    q = rounds(286.0, 394.0, 83.0, 10) + [781.0, 0.0]
    emboss(m, "matte", flat([0, 0, 149], -Z, -Y), q, 2.0, back=-7.0)
    m.tube("black", bottom(q, -2.0), 4.42, 5, True, axis=Z)
    for j in [-1.0, 1.0]:
        for x, y in [
            (351.0, 360.0),
            (444.0, 475.0),
            (641.0, 419.0),
            (920.0, 330.0),
            (1169.0, 338.0),
            (1165.0, 121.0),
        ]:
            a = bottom(np.array([x, y * j]))
            m.cylinder("seal", a, -Z, 15.5, 2.0, 16)
            m.cylinder("zinc", a - Z * 1.8, -Z, 8.0, 4.96, 6, 0.51)
        for x in ls(3, 118.0, 163.0):
            u = ls(18, 62.0, 680.0)
            m.tube("iron", xyz(x + step(313.0, 680.0, u) * 119.0, u * j, 218.0), 2.48, 5)
    # central transmission pan, casting and support beam
    m.block("iron", [1456.0, 0.0, 347.0], [510.0, 360.0, 347.0], 66.0)
    m.block("zinc", [1346.0, 0.0, 227.0], [339.0, 255.0, 108.0], 41.0)
    m.block("aluminized", [1458.0, 0.0, 177.0], [343.0, 268.0, 61.0], 26.0)
    m.tube(
        "zinc", flatloop([1458.0, 0.0, 149.0], X, Y, rounds(325.0, 256.0, 23.0, 8)), 4.0, 6, True, Z
    )
    for k in [-1, 1]:
        for x in ls(5, 1322.0, 1592.0):
            m.cylinder("iron", [x, 122.0 * k, 151.0], -Z, 8.0, 5.0, 6, 0.46)
        for y in [49.0, 96.0]:
            m.tube("zinc", [[1306.0, y * k, 149.0], [1600.0, k * y, 149.0]], 3.1, 6)
    m.block("iron", [1677.0, 0.0, 223.0], [71.0, 607.0, 93.0], 14.0)


def pan(m):
    # Structural closeout above the castings. Center tunnel has an aluminized heat shield.
    m.block("matte", [2558.0, 0.0, 320.0], [2849.0, 1083.0, 149.0], 33.0)
    m.block("liner", [970.0, 0.0, 557.0], [1082.0, 1074.0, 491.0], 91.0)
    m.block("liner", [1844.0, 0.0, 300.0], [1211.0, 1465.0, 174.0], 73.0)
    m.block("aluminized", [2250.0, 0.0, 248.0], [1188.0, 412.0, 52.0], 25.0)
    m.block("liner", [3409.0, 0.0, 469.0], [1393.0, 1094.0, 394.0], 73.0)
    # outer rolled floorpan and stamped ribs
    with m.mirror(False):
        m.block("shade", [2285.0, 481.0, 209.0], [1927.0, 625.0, 66.0], 26.0)
        m.block("liner", [2411.0, 765.0, 246.0], [2092.0, 95.0, 90.0], 37.0)
        m.block("shade", [2112.0, 748.0, 231.0], [1517.0, 125.0, 98.0], 36.0)
        m.block("return", [2270.0, 783.0, 228.0], [1846.0, 42.0, 68.0], 14.0)
        for y in [327.0, 379.0, 530.0, 584.0]:
            q = np.array(
                [
                    [1419.0, y - 42.0, 201.0],
                    [1558.0, y - 31.0, 179.0],
                    [1741.0, y, 175.0],
                    [2703.0, y, 171.0],
                    [2865.0, y - 11.0, 190.0],
                ]
            )
            m.tube("shade", q, 9.0, 7)
        for j, y in enumerate([611.0, 628.0, 643.0]):
            m.tube(
                "black",
                sample(
                    [
                        [1137.0, 420.0, 263.0],
                        [1324.0, 518.0, 208.0],
                        [1591.0, y, 171.0],
                        [2110.0, y, 165.0],
                        [2785.0, y, 167.0],
                        [3385.0, y - 37.0, 243.0],
                    ],
                    53,
                ),
                4.7 if j else 6.0,
                7,
                axis=Y,
            )
        for x in [1663.0, 2051.0, 2525.0, 2791.0]:
            m.block("iron", [x, 626.0, 165.0], [19.0, 75.0, 13.0], 4.0)
            for y in [291.0, 481.0, 698.0]:
                m.cylinder("seal", [x, y, 178.0], -Z, 14.0, 4.8, 18, 1.0)
                m.cylinder("zinc", [x, y, 174.0], -Z, 7.4, 4.7, 6, 0.89)
        m.block("iron", [3143.0, 458.0, 273.0], [626.0, 424.0, 205.0], 67.0)
        for y in [337.0, 582.0]:
            m.block("darksteel", [3135.0, y, 267.0], [633.0, 47.0, 200.0], 13.5)
        m.block("matte", [3819.0, 499.0, 514.0], [795.0, 137.0, 337.0], 28.0)
        m.block("return", [4533.0, 497.0, 452.0], [358.0, 561.0, 237.0], 42.0)
    # underseat crossbrace, pressed spare wheel well with two reinforcing channels
    m.block("black", [2454.0, 0.0, 160.0], [62.0, 721.0, 34.0], 9.0)
    m.block("liner", [4177.0, 0.0, 560.0], [807.0, 1104.0, 482.0], 69.0)
    m.block("liner", [4531.0, 0.0, 494.0], [502.0, 1486.0, 318.0], 81.0)
    m.block("iron", [4452.0, 0.0, 353.0], [728.0, 797.0, 103.0], 42.0)
    m.block("zinc", [4456.0, 0.0, 328.0], [729.0, 755.0, 77.0], 38.0)
    for y in [-269.0, -136.0, -67.0, 67.0, 136.0, 269.0]:
        m.block("zinc", [4459.0, y, 292.0], [644.0, 29.0, 33.0], 14.0)
    m.cylinder("steel", [4706.0, 225.0, 293.0], -Z, 34.0, 14.0, 23, 3.0)
    m.cylinder("iron", [4706.0, 225.0, 285.0], -Z, 21.0, 9.0, 22, 3.0)


def suspension(m, rear):
    x = 3911.0 if rear else 863.0
    z = 358.4 if rear else 353.4
    m.block("iron", [x, 0.0, 288.0], [223.0, 1220.0, 135.0], 46.0)
    with m.mirror(False):
        # Knuckles and spring assemblies. A short spindle disappears into each hub.
        m.cylinder("iron", [x, 316.0, z], Y, 19.0, 416.0, 28)
        m.cylinder("darksteel", [x, 522.0, z], Y, 36.0, 188.0, 24, 6.0)
        m.cylinder("seal", [x, 608.0, z], Y, 73.0, 102.0, 31, 7.0)
        m.block("iron", [x, 647.0, z], [88.0, 106.0, 227.0], 24.0)
        for dr in [-1.0, 1.0]:
            p = np.array([x + dr * 185.0, 276.0, 256.0])
            e = xyz(x + dr * 33.0, 644.0, 248.0)
            q = sample([p, mix(p, e, 0.47) - Z * 31.0, e], 11)
            m.tube("iron", q, 24.0, 10, axis=Z, cap=True)
            m.tube("black", q + 18.0 * Z, 13.0, 7)
            m.cylinder("iron", p - X * 38.0, X, 33.0, 76.0, 18, 4.0)
            m.cylinder("steel", p - X * 42.0, X, 13.0, 84.0, 6, 2.0)
        if rear:
            m.cylinder("iron", [x, 226.0, z], Y, 58.0, 106.0, 26, 7.0)
            for j in ls(5, 268.0, 349.0):
                m.cylinder("seal", [x, j, z], Y, 49.0, 7.0, 29, 3.0)
        p = xyz(x, 588.0, z + 35.0)
        axis = unit([-0.17, -0.142, 1.0])
        m.cylinder("darksteel", p, axis, 41.0, 264.0, 22, 3.0)
        m.cylinder("steel", p + axis * 228.0, axis, 23.0, 96.0, 23, 1.0)
        s = ls(97, 0, pi * 11.0)
        m.tube(
            "black",
            p + col(63.0 + s * 6.35) * axis + xyz(63.0 * cos(s), 63.0 * sin(s), 0.0),
            9.0,
            8,
            axis=Z,
        )
        for j in [62.0, 293.0]:
            m.cylinder("iron", p + axis * j, axis, 72.0, 13.0, 27, 4.0)
    if rear:
        m.block("zinc", [3891.0, 0.0, 300.0], [350.0, 264.0, 203.0], 56.0)
        for y in [-93.0, -62.0, -31.0, 0.0, 31.0, 62.0, 93.0]:
            m.block("iron", [3881.0, y, 204.0], [261.0, 9.0, 19.0], 3.0)
        m.cylinder("iron", [3264.0, 0.0, 327.0], X, 35.0, 531.0, 26)
    else:
        m.cylinder("black", [1032.0, -459.0, 292.0], Y, 25.0, 918.0, 22)


def exhaust(m):
    # The dual pipes come together behind the transmission, continue down the
    # center tunnel and divide again in front of the differential as seen in 49-53.
    with m.mirror(False):

        def tube(points, r, mat="exhaust"):
            q = sample(points, 62)
            m.tube(mat, q, r, 17, axis=Y)
            return q

        p = tube(
            [
                [1129.0, 399.0, 486.0],
                [1214.0, 393.0, 313.0],
                [1296.0, 383.0, 239.0],
                [1510.0, 382.0, 219.0],
                [1661.0, 377.0, 205.0],
                [1737.0, 347.0, 201.0],
                [1774.0, 242.0, 196.0],
                [1792.0, 141.0, 194.0],
                [1858.0, 56.0, 193.0],
                [1988.0, 45.0, 193.0],
                [2143.0, 42.0, 195.0],
                [2431.0, 41.0, 203.0],
                [2751.0, 42.0, 197.0],
                [3065.0, 42.0, 204.0],
            ],
            32.0,
        )
        axis = unit([1.0, -0.025, -0.082])
        c = np.array([1281.0, 388.0, 257.0])
        m.spin(
            "exhaust",
            c,
            axis,
            [
                (31, -39),
                (36, -21),
                (55, -8),
                (62.0, 2.0),
                (64.0, 26.0),
                (64.0, 141.0),
                (61.0, 151.0),
                (52.0, 163.0),
                (32.0, 176.0),
            ],
            36,
        )
        for x in [-6.0, 22.0, 149.0]:
            m.cylinder("iron", c + x * axis, axis, 64.5, 5.1, 31, 2.0)
        for i in [42, 50]:
            n = unit(p[i + 1] - p[i])
            m.cylinder("steel", p[i] - n * 7.0, n, 36.0, 13.9, 24, 2.0)
        q = tube(
            [
                [3266.0, 175.0, 219.0],
                [3428.0, 174.0, 214.0],
                [3570.0, 163.0, 221.0],
                [3781.0, 177.0, 231.0],
                [3999.0, 203.0, 230.0],
                [4079.0, 271.0, 247.0],
                [4140.0, 411.0, 269.0],
                [4221.0, 514.0, 281.0],
                [4429.0, 520.0, 290.0],
            ],
            32.0,
        )
        for i in [13, 23]:
            n = unit(q[i + 1] - q[i])
            m.cylinder("steel", q[i] - n * 11.0, n, 36.0, 21.0, 25, 1.2)
            m.block("iron", q[i] + Y * 34.0, [15.0, 17.0, 28.0], 3.0)
        m.block("aluminized", [4510.0, 520.0, 322.0], [458.0, 253.0, 145.0], 58.0)
        m.block("steel", [4509.0, 520.0, 329.0], [471.0, 257.0, 16.0], 8.0)
        for x in ls(3, 4402.0, 4621.0):
            m.block("zinc", [x, 520.0, 249.0], [17.0, 165.0, 11.0], 4.0)
        m.cylinder("darksteel", [4718.0, 520.0, 316.0], X, 55.0, 23.0, 32, 4.0)
    m.block("aluminized", [3115.0, 0.0, 245.0], [531.0, 502.0, 148.0], 41.0)
    m.block("zinc", [3115.0, 0.0, 251.0], [546.0, 533.0, 33.0], 16.0)
    for x in ls(6, 2975.0, 3240.0):
        m.tube(
            "zinc",
            flatloop(
                [x, 0.0, 172.0],
                Y,
                Z,
                np.array([[-187.0, 3.0], [-85.0, 0.0], [0.0, 5.0], [85.0, 0.0], [187.0, 3.0]]),
            ),
            3.9,
            7,
        )


def build(m):
    for label, fn in [("Engine shield", sump), ("Underfloor", pan), ("Exhaust system", exhaust)]:
        with m.group(label):
            fn(m)
    for rear in (False, True):
        with m.group("Rear suspension" if rear else "Front suspension"):
            suspension(m, rear)


if __name__ == "__main__":
    from quick import read_model

    m = Model()
    build(m)
    m.save(WORK / "base.pkl")
    m.audit()
    q = read_model("seated")
    q.items.extend(m.items)
    q.save(WORK / "full.pkl")
    q.audit()
