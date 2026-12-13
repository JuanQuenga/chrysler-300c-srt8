"""Raised rubber moldings from the unwrapped tire sidewalls.

The outline of the main letters is drafted over the measured radial band.
All lettering is extruded geometry with closed counters. No image maps.
"""

from forge import *
from sheet import *
from emblem import emboss, lettering
from forging import ring


def g(p, h, base):
    return np.array([[p + x, h + y] for x, y in base])


# The tire maker uses flattened sloping bowls with a narrow slot. The
# wing between D and Y is separate from both.
G = np.array(
    [
        [166, 55],
        [175, 57],
        [173, 63],
        [151, 62],
        [145, 64],
        [130, 82],
        [130, 86],
        [134, 87],
        [142, 79],
        [142, 76],
        [143, 74],
        [140, 72],
        [175, 72],
        [164, 91],
        [140, 90],
        [121, 91],
        [104, 87],
        [98, 81],
        [99, 76],
        [105, 68],
        [114, 62],
        [126, 58],
        [141, 55],
    ]
)
O = np.array(
    [
        [233, 54],
        [249, 56],
        [257, 61],
        [259, 68],
        [256, 76],
        [247, 83],
        [234, 89],
        [217, 92],
        [201, 91],
        [190, 88],
        [184, 82],
        [184, 75],
        [188, 69],
        [198, 61],
        [211, 56],
    ]
)
Oh = np.array([[223, 60], [228, 60], [229, 63], [214, 85], [209, 85], [208, 83]])
D = np.array(
    [
        [368, 55],
        [403, 55],
        [418, 56],
        [428, 61],
        [430, 70],
        [425, 78],
        [416, 85],
        [395, 91],
        [346, 91],
    ]
)
Dh = np.array([[381, 86], [396, 61], [401, 60], [404, 62], [399, 71], [391, 82], [386, 85]])
foot = np.array(
    [
        [457, 51.0],
        [462.0, 50],
        [471, 54],
        [480, 54],
        [474, 60],
        [476, 62],
        [472, 66],
        [463, 65],
        [467, 72],
        [463, 76],
        [451, 80],
        [439, 91],
        [433, 94],
        [430, 91],
        [436, 84],
        [445, 73],
        [447, 65],
        [452, 61],
    ]
)
Y0 = np.array(
    [
        [492, 55],
        [527, 55],
        [534, 67],
        [550, 55],
        [568, 55],
        [535, 79],
        [530, 91],
        [501, 91],
        [508, 79],
    ]
)
E = np.array(
    [
        [581, 55],
        [641, 55],
        [635, 63],
        [604, 63],
        [600, 69],
        [624, 69],
        [620, 76],
        [596, 76],
        [592, 83],
        [624, 83],
        [619, 91],
        [559, 91],
    ]
)
A0 = np.array(
    [[633, 91], [669, 55], [698, 55], [718, 91], [684, 91], [681, 83], [660, 83], [653, 91]]
)
Ah = np.array([[665, 75], [675, 64], [679, 75]])
R = np.array(
    [
        [755, 55],
        [797, 55],
        [809, 57],
        [813, 61],
        [811, 68],
        [804, 74],
        [797, 76],
        [802, 91],
        [772, 91],
        [768, 78],
        [766, 77],
        [758, 91],
        [730, 91],
    ]
)
Rh = np.array([[773, 71], [780, 61], [787, 61], [786, 65], [781, 71]])
S0 = np.array(
    [
        [640, 88],
        [646, 81],
        [674, 86],
        [684, 84],
        [682, 82],
        [656, 78],
        [648, 74],
        [647, 69],
        [651, 63],
        [659, 59],
        [675, 55],
        [692, 55],
        [717, 59],
        [714, 66],
        [689, 62],
        [680, 64],
        [685, 67],
        [704, 69],
        [714, 73],
        [711, 82],
        [703, 88],
        [692, 91],
        [666, 93],
    ]
)


def draft(m, wrap):
    def cast(out, holes=None, shift=0, skew=0, rounding=True):
        def local(q):
            a = (np.asarray(q) - [476.0, 73.0]) * [0.3991, -0.3653]
            a[:, 0] += shift + skew * a[:, 1]
            return subdiv(a, True, 1) if rounding else a

        p = local(out)
        h = [] if holes is None else [local(holes)]
        emboss(m, "tireletter", wrap, p, 0.978, holes=h, back=-0.083, sides="tire")

    cast(G)
    for i in [0.0, 33.8]:
        cast(O, Oh, i)
    cast(D, Dh)
    cast(foot)
    cast(Y0, rounding=False)
    cast(E, rounding=False)
    cast(A0, Ah, rounding=False)
    cast(R, Rh)


def model(m, wrap):
    def cast(out, holes=None, where=0, width=76.0, skew=0, rounding=True):
        def local(q):
            a = (np.asarray(q) - [(out[:, 0].max() + out[:, 0].min()) * 0.5, 73.0]) * [
                0.3991 * width / np.ptp(out[:, 0]),
                -0.411,
            ]
            a[:, 0] += (where - 476.0) * 0.3991 + skew * a[:, 1]
            return subdiv(a, True, 1) if rounding else a

        p = local(out)
        h = [] if holes is None else [local(holes)]
        emboss(m, "tireletter", wrap, p, 0.975, holes=h, back=-0.106, sides="tire")

    cast(E, where=113, width=78.0, rounding=False)
    cast(A0, Ah, 194.0, 79.0, rounding=False)
    cast(G, where=280.0, width=80.0)
    cast(
        np.array([[318, 91], [337, 55], [371, 55], [356, 82], [392, 82], [386, 91]]),
        where=362.0,
        width=77.0,
        rounding=False,
    )
    cast(E, where=448.0, width=78.0, rounding=False)
    cast(R, Rh, 598.0, 82.3)
    cast(S0, where=686.0, width=83.0)
    cast(
        np.array([[733, 72], [748, 72], [745, 80], [730, 80]]),
        where=746.0,
        width=16.5,
        rounding=False,
    )
    cast(A0, Ah, 812.0, 83.5, rounding=False)


def legends(m, atlas, phase, lod):
    draft(m, atlas(phase, 316.7))
    model(m, atlas(phase + pi, 316.7))
    # The size and load code occur once on the fluted band, and again
    # opposite them, on the smooth inner band below the traction labeling.
    a = phase - np.deg2rad(88.42)

    def glyph(text, theta, r, w, h, b=0.614):
        lettering(
            m,
            "tireletter",
            atlas(theta, r),
            text,
            w,
            h,
            b,
            -0.213,
            bold=True,
            reduce=0.0061,
            sides="tire",
        )

    glyph("245 / 45ZR20", a, 316.3, 149.0, 12.21)
    glyph("99Y", a - 0.264, 314.55, 28.0, 8.24)
    glyph("M + S", a + 0.33, 314.55, 25.0, 8.61)
    if lod < 2:
        return
    glyph("245 / 45ZR20    99Y", a + pi, 294.6, 124.0, 6.75)
    glyph("RADIAL    TUBELESS", a - 0.248, 292.31, 68.0, 5.7)
    glyph("MADE  IN  USA", a + 0.50, 294.1, 47.0, 5.67)
    glyph("SIDE FACING OUTWARDS", a + pi - 0.041, 311.84, 103.0, 5.1)
    glyph("TRACTION    A       TEMPERATURE    A", a + pi - 0.033, 321.15, 172.0, 5.07)
    glyph("SAFETY   WARNING", phase + 0.388, 298.1, 76.0, 5.48)
    # No serials or unique tire identifiers on the replica.
    for theta in [a - 0.043, a + 0.062, a - 0.14, a - 0.217]:
        r = rounds(23.52, 8.54, 3.08, 4)
        m.tube("tireletter", atlas(theta, 296.44)(r, 0.22), 0.39, 5, True, axis=Z)
    glyph("DOT", a + 0.062, 296.44, 11.68, 6.36)
    for j in range(6):
        a0 = phase + pi / 6 + j * pi / 3
        q = np.array([[-3.21, -2.0], [0.0, 1.161], [3.21, -2.0]])
        emboss(m, "tireletter", atlas(a0, 336.63), q, 0.58, back=-0.21)
    # Fine mold pips at the inner and outer edges.
    for a0 in ls(38, 0, 2 * pi, True):
        p = atlas(a0, 304.4)(np.array([[0.0, 0.0], [0.28, -1.72], [0.72, -4.5]]), 0.11)
        m.tube("tireletter", p, [0.44, 0.38, 0.05], 4, axis=Z)
