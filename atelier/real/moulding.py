"""Mould details from the detached right lamp. Small legible text, supplier
mark and the three circular tooling pin impressions. All relief is geometry.
The unresolvable lot number is left off.
"""

from forge import *
from emblem import emboss, lettering
from optics_rear import surface
from lamps import lamp


def legends(m, side):
    # A scale along the actual cover, so the brand does not stretch as the
    # surface curves. Read left to right on each car side.
    u = ls(321, 0.067, 0.693)
    arc = surface(u, 842.0)
    distance = np.r_[0.0, np.cumsum(norm(np.diff(arc, axis=0)))]
    inverse = CubicSpline(distance, u)

    def draw(p, d):
        t = inverse(p[:, 0] if side == 1 else distance[-1] - p[:, 0])
        q = surface(t, 841.0 + p[:, 1], -d)
        return q * [1.0, side, 1.0]

    def typeface(text, x, w, h, d=0.164, bold=True):
        lettering(
            m,
            "imprint",
            draw,
            text,
            w,
            h,
            depth=d,
            base=-0.063,
            center=(x, 0.0),
            bold=bold,
            reduce=0.005,
        )

    typeface("SAE", 6.7, 10.3, 3.14)
    typeface("AIP2S(2)T", 30.1, 29.2, 3.21)
    typeface("01", 52.9, 5.76, 3.19)
    typeface("DC", 77.1, 5.99, 3.29)
    t = pi / 2 + np.arange(5) * pi * 0.4
    star = uv(cos(t) * 2.42, sin(t) * 2.22)
    for a, b in zip(star, np.roll(star, -1, axis=0)):
        p = np.array([a * 0.974 + b * 0.026, b * 0.974 + a * 0.026, (a + b) * 0.136]) + [70.88, 0.0]
        emboss(m, "imprint", draw, p, 0.21, back=-0.047)
    typeface("MAGNA", 106.83, 19.47, 3.32)
    for points in [
        [[86.0, -1.81], [88.2, 1.7], [90.23, -1.81]],
        [[88.87, 1.89], [90.8, 1.89], [93.16, -1.81], [91.11, -1.81]],
        [[91.63, 1.89], [93.71, 1.89], [96.08, -1.81], [94.1, -1.81]],
    ]:
        emboss(m, "imprint", draw, np.array(points), 0.173, back=-0.061)
    a = ls(18, 0.0, 2 * pi, True)
    for x, z, r in [
        (51.0, 5.1, 0.96),
        (90.0, 2.87, 0.71),
        (117.0, 8.1, 0.96),
        (62.5, -57.7, 0.763),
    ]:
        mark = draw(uv(x + r * cos(a), z + r * sin(a)), 0.044)
        m.tube("imprint", mark, 0.115, 5, True, axis=X)
