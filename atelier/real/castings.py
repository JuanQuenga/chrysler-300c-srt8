"""Outer and inner castings of the red four-piston calipers.

Local X points away from the wheel center. The broad entry and exit ends of
the front casting differ from the narrower, longer rear shoulders.
"""

from forge import *
from sheet import *
from fascia import band
from forging import ring, polar, turn
from emblem import lettering


def lip(rear):
    if rear:
        v = np.array(
            [
                [112.0, 0.0],
                [103.0, -37.0],
                [102.0, -65.0],
                [113.0, -90.0],
                [123.0, -107.0],
                [135.0, -125.0],
                [145.0, -127.0],
                [151.0, -120.0],
                [161.0, -96.0],
                [171.0, -76.0],
                [173.0, -55.0],
                [178.0, -42.0],
                [178.0, -23.0],
                [176.0, 0.0],
            ]
        )
    else:
        v = np.array(
            [
                [111.0, 0.0],
                [104.0, -36.0],
                [109.0, -64.0],
                [115.0, -80.0],
                [123.0, -99.0],
                [133.0, -118.0],
                [145.0, -124.0],
                [156.0, -118.0],
                [164.0, -97.0],
                [173.0, -81.0],
                [183.0, -67.0],
                [189.0, -54.0],
                [190.0, -39.0],
                [188.0, -21.0],
                [182.0, 0.0],
            ]
        )
    return splitline(subdiv(np.vstack([v, v[-2:0:-1] * [1, -1]]), True, 2), 7.2, True)


def cast(m, rear, d, inner=False):
    a = lip(rear)
    center = np.array([144.7 if rear else 149.7, 0.0])

    # The faces round more sharply near the ends, leaving two distinct bosses.
    def crown(q):
        x, y = split(q - center)
        return (
            d
            + 55.8
            - 0.00295 * x**2
            - 0.00078 * y**2
            - 0.000032 * abs(y) ** 2.61
            + 1.55 * gauss((abs(y) - 35.7) / 19.8)
        )

    def face(q, offset=0.0):
        return xyz(*split(q), crown(q) + offset)

    rings = []
    for k, h in [(0.068, d + 0.88), (0.018, d + 3.5), (0.0, d + 7.0), (0.0, d + 14.2)]:
        rings.append(xyz(*split(linear(a, center, k)), h))
    for k, h in [
        (0.007, 14.88),
        (0.026, 10.5),
        (0.087, 6.13),
        (0.156, 3.3),
        (0.224, 1.38),
        (0.266, 0.5),
        (0.317, 0.0),
    ]:
        rings.append(face(linear(a, center, k), -h))
    band(m, "caliper", rings, True, unit(xyz(*split(a - center), 4.0)))
    m.disk("caliper", rings[0], -Z)
    q = linear(a, center, 0.317)
    sheet(m, "caliper", face, q, density=4.85, hint=Z)
    # Two pressure cylinder covers under the lettered crest
    for s in [-1.0, 1.0]:
        p = center + [0.6, s * 37.6]
        rr = 37.83 if not rear else 33.35
        paths = []
        for radius, h in [
            (rr, d + 8.4),
            (rr, d + 30.0),
            (rr - 1.2, d + 37.0),
            (rr - 3.3, d + 41.0),
            (rr - 6.4, d + 44.0),
            (rr - 10.0, d + 45.0),
        ]:
            paths.append(xyz(*split(oval(radius, radius, 31) + p), h))
        band(m, "caliper", paths, True)
        m.disk("caliper", paths[-1], Z)
        # The dark friction pads face the annulus and clear its outer edge.
        with m.move(rot(Z, s * 0.208), [0.0, 0.0, 0.0]):
            m.block("brakePad", [141.0 - 3 * rear, 0.0, d + 0.539], [56.0, 61.0, 0.879], 0.34, k=3)
            m.block("iron", [139.0 - 3 * rear, 0.0, d + 3.1], [55.0, 60.0, 4.18], 1.23, k=3)
        if not rear:
            p = np.array([145.3, s * 84.77, d + 39.7])
            m.cylinder("caliper", p - 20.0 * Z, Z, 18.52, 22.5, 26, 3.6)
            m.cylinder("darkCell", p + 1.53 * Z, Z, 14.0, 1.57, 24, 0.6)
            m.cylinder("caliper", p + 2.1 * Z, Z, 11.81, 3.4, 23, 1.07)
            m.cylinder("caliper", p + 5.0 * Z, Z, 9.88, 4.61, 6, 1.51)
            p = np.array([173.2, s * 57.9, d + 38.5])
            m.cylinder("caliper", p - 14 * Z, Z, 8.5, 16.0, 23, 1.6)
            m.cylinder("darkCell", p + 1.7 * Z, Z, 4.15, 1.4, 19, 0.4)
            m.cylinder("matte", p + 2.81 * Z, Z, 3.01, 0.54, 18, 0.17)
        else:
            for x, y in [(147.8, 103.6), (164.8, 71.2), (173.9, 36.3)]:
                p = np.array([x, y * s, d + 35.2 - 0.0008 * y * y])
                m.cylinder("caliper", p - 17 * Z, Z, 8.0, 18.1, 16, 1.0)
                m.cylinder("darkCell", p + 0.75 * Z, Z, 4.57, 1.0, 14)
                m.cylinder("satin" if y < 50 else "caliper", p + 1.23 * Z, Z, 3.65, 1.2, 16, 0.42)
            m.cylinder("caliper", [119.0, s * 73.0, d + 18.1], Z, 12.3, 19.7, 20, 1.4)
            m.cylinder("darkCell", [119.0, s * 73.0, d + 37.3], Z, 7.6, 0.58, 19, 0.2)
        nipple = (
            np.array([135.55, s * 84.3, d + 39.4])
            if rear
            else np.array([138.75, s * 87.31, d + 21.5])
        )
        m.cylinder("caliper", nipple - 13.0 * s * Y, s * Y, 9.89, 16.0, 20, 1.28)
        m.cylinder("caliper", nipple + Y * s * 2.41, s * Y, 8.62, 8.0, 6, 0.64)
        if s > 0:
            m.cylinder("steel", nipple + s * Y * 10.0, s * Y, 3.85, 10.4, 14, 0.33)
            m.cylinder("seal", nipple + s * Y * 14.0, s * Y, 5.7, 12.3, 14, 1.5)
        else:
            return_z = d + 39.4 if rear else d + 21.5
            pts = np.array(
                [
                    nipple + s * Y * 10.0,
                    nipple + s * Y * 22.1,
                    [nipple[0] - 1.0, -120.0, return_z - 1.0],
                    [nipple[0] - 2.0, -127.0, return_z - 5.0],
                    [nipple[0] - 2.0, -128.0, return_z - 15.0],
                    [nipple[0] - 2.0, -128.0, d - (14.0 if rear else 16.0)],
                ]
            )
            m.tube("caliper", subdiv(pts, False, 2), 2.93, 8, axis=X)
    if inner:
        return

    # The lettering follows the calculated face. The leading spiral stands proud.
    def ink(p, h):
        q = turn(p, -pi * 0.5)
        return face(q + center, h)

    ctr = -28.66 if rear else -23.4
    lettering(
        m,
        "white",
        ink,
        "brembo",
        57.52,
        13.28,
        0.52,
        -0.31,
        (ctr + 43.47, 0.0),
        True,
        False,
        "Liberation Sans",
        0.0033,
    )
    t = ls(57, 1.38, 6.19)
    a = polar(np.linspace(9.46, 9.2, len(t)), t)
    bq = polar(np.linspace(9.2, 8.1, 19), ls(19, -0.093, 1.06))
    path = np.r_[a, bq, [[-0.84, 1.68], [0.51, 0.09], [1.54, 1.3]]]
    m.tube("white", ink(path + [ctr, 0.0], 0.587), 1.174, 6, False, Z)
    bq = polar(5.71, ls(37, 1.85, 7.229))
    m.tube("white", ink(bq + [ctr, 0.0], 0.587), 1.16, 6, False, Z)


def assembly(m, r, d, w):
    rear = r < 178.0
    cast(m, rear, d)
    # A second casting and end bridges frame the disc with an open center.
    with m.move(np.diag([1.0, 1.0, -1.0]), [0.0, 0.0, 2 * d - w]):
        cast(m, rear, d, True)
    for s in (-1.0, 1.0):
        angle = s * (0.54 if rear else 0.515)
        a = ls(9, angle - 0.185, angle + 0.185)
        p = ring(r + 1.62, d + 0.8, a)
        b = ring(r + 1.62, d - w - 0.8, a)
        for phase in [angle - 0.103, angle + 0.104]:
            with m.move(rot(Z, phase), [0.0, 0.0, 0.0]):
                m.block("caliper", [r + 7.76, 0.0, d - w * 0.5], [12.0, 37.0, w + 29.0], 3.8, k=4)
        with m.move(rot(Z, angle), [0.0, 0.0, 0.0]):
            for yy in [-16.0, 0.0, 16.0]:
                m.block("caliper", [r + 12.0, yy, d - 0.5 * w], [4.0, 2.4, w + 8.0], 0.98, k=3)
        a = np.array([r + 2.53, s * 43.0, d - 35.0 - w])
        m.cylinder("satin", a, Z, 3.66, 72.0 + w, 18, 0.44)
        m.cylinder("steel", a + Z * (69.1 + w), Z, 4.91, 3.4, 16, 0.33)
    # Stainless anti-rattle spring visible in the gap.
    p = np.array(
        [
            [r - 11.0, -61.0],
            [r + 4.0, -51.0],
            [r + 6.0, -44.0],
            [r + 14.0, -29.0],
            [r + 7.0, -13.0],
            [r + 7.0, 11.0],
            [r + 14.0, 29.0],
            [r + 6.0, 44.0],
            [r + 4.0, 51.0],
            [r - 11.0, 61.0],
        ]
    )
    p[:, 0] = np.maximum(r + 1.68, p[:, 0])
    p = subdiv(p, False, 2)
    m.band("satin", xyz(*split(p), d - w * 0.5 - 5.63), Z * 11.26, X)
