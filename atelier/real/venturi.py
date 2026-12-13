"""Lower inlet and return ducting. Figure 13-205 of the 2010 LX parts book
shows the split guide behind the painted outboard throat, 0502990[01]AA.
Front edges measured in the exterior and lift shots, inner envelope estimated.
"""

from forge import *


def skin(m, key, sections, normal):
    m.grid(key, np.stack(sections, 1), normal, (True, False))


def duct(m, b, n):
    # Lead the flow outboard, around the end of the lower radiator saddle.
    # At its exit the front tyre and splash enclosure are behind the duct.
    x, y, z = split(b)
    u = (y - 487.0) / 104.0
    d = xyz(214.0 + 21.0 * u, 520.0 + 0.919 * (y - 487.0), 321.0 + 0.878 * (z - 326.0))
    e = xyz(251.0 + 18.0 * u, 548.0 + 0.761 * (y - 487.0), 316.0 + 0.881 * (z - 326.0))
    f = xyz(316.0 + 17.0 * u, 590.0 + 0.711 * (y - 487.0), 315.0 + 0.832 * (z - 326.0))
    g = xyz(383.0 + 9.0 * u, 631.0 + 0.591 * (y - 487.0), 319.0 + 0.828 * (z - 326.0))
    k = xyz(444.0 + 7.0 * u, 654.0 + 0.551 * (y - 487.0), 315.0 + 0.779 * (z - 326.0))
    skin(m, "liner", [b, b + 2.7 * X, b + 7.16 * X, mix(b, d, 0.43) + 4.5 * X, d, e, f, g, k], n)
    seal = unit(cross(tangents(b, 0, True), X))
    if np.mean(dot(seal, n)) < 0:
        seal = -seal
    skin(
        m,
        "black",
        [b + 2.0 * X, b + 3.8 * X + 0.37 * seal, b + 5.77 * X + 0.17 * seal, b + 7.9 * X],
        n,
    )
    # Molded divider beside the fog lamp housing. A separate black cooling
    # passage continues behind the painted horizontal vane.
    m.block("liner", [224.0, 508.0, 326.6], [82.0, 4.6, 81.0], 2.1, Y, Z)
    # Thin band at the trailing edge of the guide.
    m.band("black", k, -unit(n) * 3.14, X, True)


def airbox(m, a, b, n):
    # The dark silhouettes between the small upright ribs are the rear
    # interior of the intake, recessed deep behind the visible edge.
    y = b[:, 1]
    q = step(217.0, 296.0, abs(y))
    z = b[:, 2]
    skirt = step(312.0, 282.0, z)
    q1 = mix(a, b, 0.263) + Z * col(1.12 * skirt)
    q2 = mix(a, b, 0.708) + Z * col(0.76 * skirt)
    skin(m, "red", [a, q1, q2, b], n)
    p = xyz(142.0 + 7.0 * q, y * 0.989, 301.0 + (z - 304.0) * 1.134)
    r = xyz(218.0 + 1.7 * q, y * 0.971, 298.0 + (z - 304.0) * 1.185)
    skin(m, "liner", [b, b + X * 3.96, mix(b, p, 0.247), p, r], n)
    for side in (-1.0, 1.0):
        m.block("black", [102.0, side * 226.0, 304.6], [40.0, 2.44, 56.6], 1.14)
        m.block("matte", [185.0, side * 277.0, 302.0], [16.0, 4.17, 59.0], 1.57)
    for z0 in np.arange(267.0, 329.0, 6.2):
        m.block("matte", [214.53, 0.0, z0], [5.26, 571.0, 1.72], 0.55)
    for y0 in ls(49, -278.0, 278.0):
        m.block("matte", [218.1, y0, 300.0], [4.09, 1.53, 61.2], 0.43)
