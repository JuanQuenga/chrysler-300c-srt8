"""Continuous lower bumper return from the two rear arches to the centreline.
The arc-length stations follow two different creases traced in rear_measure.py.
Each cross section interpolates through the two rails on the same control net.
"""

from forge import *

U = 964.0
MOL = 634.0
RIDGE = 381.0
S = np.array([0.0, 150, 315, 470, 580, 660, 730, 785, 822, 864, 910, 964])
H = np.array(
    [
        291.0,
        306.0,
        331.0,
        352.0,
        370.0,
        393.0,
        447.0,
        535.0,
        600.0,
        634.0,
        663.0,
        696.0,
        728.0,
        733.0,
    ]
)
# half plan of the unembossed skin. Signed columns added for exact left/right tangency.
XG = np.array(
    [
        [4920, 4917, 4904, 4879, 4854, 4821, 4789, 4754, 4731, 4707, 4682, 4663],
        [4945, 4940, 4928, 4903, 4877, 4849, 4818, 4782, 4755, 4725, 4694, 4663],
        [4971, 4966, 4953, 4929, 4904, 4878, 4847, 4811, 4781, 4747, 4708, 4663],
        [4983, 4978, 4965, 4941, 4917, 4890, 4862, 4827, 4795, 4758, 4715, 4663],
        [4987, 4982, 4969, 4946, 4921, 4896, 4868, 4833, 4802, 4762, 4717, 4663],
        [4989, 4984, 4971, 4948, 4924, 4899, 4871, 4836, 4804, 4764, 4718, 4663],
        [4991, 4986, 4972, 4950, 4928, 4902, 4876, 4841, 4808, 4766, 4719, 4663],
        [4989, 4984, 4970, 4948, 4926, 4902, 4878, 4846, 4812, 4768, 4720, 4663],
        [4986, 4981, 4966, 4945, 4922, 4899, 4875, 4844, 4811, 4768, 4720, 4663],
        [4982, 4977, 4963, 4940, 4918, 4895, 4871, 4841, 4808, 4766, 4719, 4663],
        [4981, 4976, 4961, 4938, 4915, 4891, 4867, 4837, 4805, 4764, 4718, 4663],
        [4976, 4971, 4956, 4933, 4910, 4886, 4863, 4832, 4800, 4761, 4716, 4663],
        [4962, 4958, 4942, 4919, 4897, 4875, 4852, 4824, 4794, 4757, 4713, 4663],
        [4958, 4954, 4938, 4915, 4894, 4872, 4849, 4822, 4792, 4755, 4712, 4663],
    ],
    float,
)
YG = np.array(
    [
        [0.0, 150, 314, 466, 566, 632, 684, 716, 734, 748, 760, 770],
        [0.0, 150, 314, 467, 569, 637, 695.86, 734.1, 752.04, 767.18, 778.42, 787],
        [0.0, 150, 314, 467.5, 572, 644, 706.6, 744.9, 764.1, 779.13, 790, 799.4],
        [0.0, 150, 314, 467.7, 573, 648, 710, 750, 769, 785, 796, 805.1],
        [0.0, 150, 314, 467.8, 574, 649, 713, 754, 774, 790, 800.5, 808.8],
        [0.0, 150, 314.3, 468.2, 574.5, 651, 717, 759, 780, 796, 806.5, 814.8],
        [0.0, 150, 314.4, 468.3, 574.6, 652, 720, 764, 786, 803, 814, 822.8],
        [0.0, 150, 314.4, 468.4, 575, 653, 723, 770, 792, 810, 822, 831.6],
        [0.0, 150, 314.2, 468.5, 575.2, 653, 724, 772, 795, 815, 828, 836.3],
        [0.0, 150, 314.1, 468.2, 575, 653, 724, 772, 795, 815, 828, 838.7],
        [0.0, 150, 314.1, 468.0, 574.7, 653, 723, 772, 795, 815, 828.8, 840.0],
        [0.0, 150, 314.2, 468.0, 574.7, 653, 723, 772, 795, 815, 829, 840.7],
        [0.0, 150, 314.2, 468.0, 574.7, 653, 723, 772, 795, 815, 829, 840.6],
        [0.0, 150, 314.2, 468.0, 574.7, 653, 723, 772, 795, 815, 829, 840.5],
    ]
)


def across(grid, odd):
    return RectBivariateSpline(
        H, np.r_[-S[:0:-1], S], np.c_[(-1 if odd else 1) * grid[:, :0:-1], grid]
    )


TX = across(XG, False)
TY = across(YG, True)


def height(s, z):
    # The lower crease drops as it rounds the last corner towards the arch.
    return (
        z
        - step(776.0, U, abs(s)) * (7.71 + 1.4 * step(351.0, 303.0, z)) * step(493.0, 376.0, z)
        - 3.8 * step(0.0, 670.0, abs(s)) * step(470.0, 631.0, z) * step(730.0, 670.0, z)
    )


def underside(u, w):
    return height(u, 306.0 + w)


def belt(d):
    # Slender double reflection off the convex crest and recessed return below it.
    return 4.92 * gauss(d / 5.1) + 1.84 * gauss((d - 3.0) / 6.6) - 1.47 * gauss((d + 7.65) / 2.1)


def return_shape(s, z):
    u = abs(s)
    x = TX.ev(z, u)
    y = TY.ev(z, u)
    dx = TX.ev(z, u, dy=1)
    dy = TY.ev(z, u, dy=1)
    norm2 = np.hypot(dx, dy)
    n = xyz(dy / norm2, -np.sign(s) * dx / norm2, 0.0)
    # The two bosses over the outlets interrupt the underside but leave the rail straight.
    k = step(120.0, 71.0, abs(u - 522.0))
    d = belt(z - 370.0) * (1.0 - 0.14 * k)
    d += (10.67 + 1.1 * step(330.0, 353.0, z)) * k * step(376.0, 342.0, z)
    return xyz(x, np.sign(s) * y, height(s, z)) + col(d) * n


def location(s, z):
    s, z = np.broadcast_arrays(s, z)
    return return_shape(s, z)


def end(z):
    # Parameterize the common seam as a function of world height.
    v = z + 8.0 * step(465, 371, z) + 3.8 * step(478, 616, z) * step(730.0, 670.0, z)
    for _ in range(6):
        v += z - height(U, v)
    p = location(U, v)
    return p


def ridge_height(x):
    return 342.2 + 0.0643 * (x - 4347.0)


def face(s, z):
    s, z = np.broadcast_arrays(s, z)
    p = location(s, z)
    # Recess along the bottom of the number plate. A pair of long arrises run
    # out horizontally, flattening completely before the corners.
    u = abs(s)
    f = step(592.0, 245.0, u)
    h = z - 450.1 - 0.0000223 * s * s
    dx = -15.41 * f * step(-12.0, 0.8, h) * step(57.0, 1.6, h) - 1.25 * step(
        404.0, 238.0, u
    ) * gauss(h / 7.82)
    return p + X * col(dx)


def face_q(p):
    return face(*split(p))


def normal_at(s, z):
    return normal(face, s, z, 0.45)


def top_mark(s):
    return 635.55 - 0.49 * step(350.0, 760.0, s)


def signed_return(s, h, end, r):
    # Signed normal coordinate of a reveal. A straight bottom blends through a
    # quarter-round into the vertical end. Inside is positive.
    x = s - (end - r)
    y = r - h
    return r - np.hypot(np.maximum(x, 0), np.maximum(y, 0)) - np.minimum(np.maximum(x, y), 0.0)


def hook_z(s):
    r = 27.4
    return top_mark(s) + r - np.sqrt(np.maximum(0.0, r * r - np.maximum(0.0, s - U + r) ** 2))


def edge_projection(s):
    return (
        17.21
        - 4.57 * step(229.0, 638.0, s)
        - 6.54 * step(663.0, 859.0, s)
        - 3.13 * step(846.0, 944.0, s)
    )


def top_push(s, z):
    d = signed_return(s, z - top_mark(s), U, 27.4)
    # Separate rolled radii and a small line of shadow just above the cut.
    bead = edge_projection(s) * step(0.02, 9.06, d) ** 0.775
    groove = -1.83 * gauss(d / 1.54) * step(634.0, 635.03, z) * step(U + 2.6, U - 1.86, s)
    return bead + groove


def plate_outline_z(x):
    return np.full_like(x, 634.0)


def low_curve(s):
    d = abs(s - 522.0)
    # Fillet the two lower corners into the cutouts. The radiused lip just clears
    # the exhausts, which have an angled face.
    a = 297.6 + 58.37 * np.sqrt(np.maximum(0, 1.0 - (d / 79.4) ** 2))
    land = 306.0 + step(801.0, 670.0, s) * (
        -0.17 + 1.64 * step(360.0, 450.0, s) + 6.9 * step(498.0, 589.0, s) * step(723.0, 599.0, s)
    )
    lip = step(83.91, 57.26, d)
    return linear(land, np.maximum(land, a), lip)


def tail_cuts(m, sgn):
    # Model is built in place so a shallow bias and the two measured hanger
    # heights are preserved. Each tube has a polished rolled edge and a soot-dark bore.
    p = np.array([4910.5, 522.45 if sgn > 0 else -515.7, 286.6 if sgn > 0 else 298.25])
    a = ls(96, 0.0, 2.0 * pi, True)

    def ring(r, d):
        y = r * cos(a) * sgn
        z = r * sin(a)
        b = step(-99.0, -19.0, d)
        return p + xyz(d + b * (0.088 * sgn * y + 0.569 * z), y, z - d * 0.061)

    def sweep(mat, sect):
        q = np.array([ring(*v) for v in sect])
        n = q - p
        n[:, :, 0] = 0
        m.grid(mat, q, n if mat == "tipBright" else -n, (False, True))

    sweep(
        "tipBright",
        [
            (39.2, -157.0),
            (40.7, -142.0),
            (43.6, -130.0),
            (44.7, -120.0),
            (45.0, -98.0),
            (45.0, -65.0),
            (45.0, -33.0),
            (45.0, -20.0),
            (45.0, -9.0),
            (45.0, -2.0),
            (44.93, -0.89),
            (44.61, -0.34),
            (44.13, 0.04),
        ],
    )
    sweep("tipRoll", [(44.13, 0.04), (43.54, 0.12), (43.1, -0.13), (42.92, -0.7), (42.9, -2.2)])
    sweep("tipSoot", [(42.9, -2.2), (42.8, -4.0), (42.59, -10.0)])
    sweep(
        "tipSoot",
        [
            (42.59, -10.0),
            (42.37, -23.0),
            (42.35, -50.0),
            (42.28, -91.0),
            (39.0, -119.0),
            (26.0, -154.0),
            (0.2, -171.0),
        ],
    )
    m.cylinder("steel", p - 312 * X + 15.0 * Z, unit([1.0, 0.0, -0.041]), 36.8, 188.0, 44)
    m.cylinder("darksteel", p - 155.0 * X + 8.0 * Z, unit([1.0, 0.0, -0.045]), 41.5, 13.6, 46, 2.25)
