"""Rear lamp projected measurements, undamaged 2010 US rear assemblies.
Order is inner and outer top, shoulder crossing, side foot, rear foot, inboard foot,
clear sections top and bottom inboard then outboard, and the two circular optics."""

from draft import *

DATA = {
    7: [
        [811, 540],
        [771, 541],
        [731, 587.5],
        [745, 677],
        [768, 681],
        [855, 676.5],
        [839, 641],
        [768, 644],
        [845, 671],
        [773, 673],
        [779, 570],
        [779, 603],
    ],
    10: [
        [793, 523],
        [831, 524],
        [869, 568],
        [860, 659],
        [840, 664],
        [756, 661],
        [771, 625],
        [842, 626],
        [765, 654],
        [838, 655],
        [820, 553],
        [819, 585],
    ],
    9: [
        [985, 500],
        [1009, 501],
        None,
        None,
        [1044, 631],
        [973, 638],
        [984, 601],
        [1037, 596],
        [981, 629],
        [1039, 623],
        [1003, 526],
        [1003, 558],
    ],
    11: [
        [531, 563],
        [565, 565],
        [600, 605],
        [583, 683.5],
        [559, 687],
        [489, 683],
        [501, 651],
        [560, 654],
        [495, 676],
        [553, 679],
        [558, 590],
        [559, 620],
    ],
    22: [
        [655, 429],
        [701, 432],
        [750, 484],
        [746, 595],
        [726, 599],
        [616, 600],
        [634, 555],
        [721, 554],
        [625, 592],
        [719, 590],
        [692, 468],
        [698, 509],
    ],
    23: [
        [768, 379],
        [716, 382],
        [665, 440],
        [670, 560],
        [690, 565],
        [812, 567],
        [792, 517],
        [696, 516],
        [799, 556],
        [700, 555],
        [730, 420],
        [722, 465],
    ],
    5: [
        None,
        [1177, 570],
        [1163, 601],
        [1186, 665],
        [1211, 665],
        [1231, 661],
        None,
        [1203, 639],
        None,
        [1211, 659],
        None,
        None,
    ],
    4: [
        None,
        [1242, 573],
        [1239, 605],
        [1255, 655],
        [1274, 655],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ],
}
names = "ti to shoulder foot wrap bi wu wo bu bo top bottom".split()


def solve():
    L = {}
    for j, name in enumerate(names):
        table = {i: row[j] for i, row in DATA.items() if row[j] is not None}
        pt, r = solve_pt(table)
        L[name] = pt
        print(name, pt.round(1), np.round(r, 1).tolist())
    return L


if __name__ == "__main__":
    solve()
# Cross-sections run from the boot along the glass and around the corner to the quarter.
# z=951 is the upper body crease, z=733 coincides with the cover and bumper split.
ZX = np.array([733.0, 752.0, 822.0, 878.0, 951.0, 989.0, 1026.0, 1063.0])
LAMP = np.array(
    [
        [
            [4826, 626],
            [4816, 684],
            [4797, 745],
            [4765, 802],
            [4741, 825],
            [4712, 834],
            [4663, 840.5],
        ],
        [
            [4822, 628],
            [4812, 685],
            [4792, 744],
            [4761, 802],
            [4735, 825],
            [4705, 834],
            [4656, 840.2],
        ],
        [
            [4808, 635],
            [4794, 691],
            [4770, 752],
            [4739, 799],
            [4711, 823],
            [4678, 833],
            [4631, 838.2],
        ],
        [
            [4788, 643],
            [4774, 695],
            [4749, 751],
            [4715, 797],
            [4682, 820],
            [4651, 829],
            [4612, 834.7],
        ],
        [[4760, 650], [4746, 700], [4719, 750], [4681, 793], [4651, 814], [4618, 823], [4586, 827]],
        [[4746, 655], [4732, 700], [4708, 743], [4676, 773], [4652, 789], [4626, 799], [4597, 803]],
        [[4729, 660], [4718, 690], [4698, 719], [4674, 744], [4653, 758], [4635, 768], [4613, 776]],
        [
            [4709, 665.5],
            [4699, 679],
            [4687, 692],
            [4675, 705],
            [4664, 717],
            [4650, 729],
            [4635, 739],
        ],
    ]
)
axis = np.array([0.0, 0.207, 0.436, 0.659, 0.77, 0.872, 1.0])
from scipy.interpolate import RectBivariateSpline

mapTX, mapTY = [RectBivariateSpline(ZX, axis, LAMP[:, :, i], kx=3, ky=3) for i in range(2)]


def initial(u, v):
    # u from trunk to side, v from bumper to top.
    u, v = np.broadcast_arrays(u, v)
    z = 733 + 330 * v
    return XYZ(mapTX.ev(z, u), mapTY.ev(z, u), z + (3.3 - 5.3 * u) * v**3)


from lensform import specialize, jig

lamp = specialize(jig())


def lcomp():
    u = np.linspace(0, 1, 75)
    erase = []
    for z, u0, u1 in [
        (752, 0.08, 0.695),
        (781, 0.08, 0.695),
        (797, 0.08, 0.695),
        (822, 0.08, 0.695),
    ]:
        erase.append(lamp(u0 + u * (u1 - u0), (z - 733) / 330))
    return {
        (100, 248, 254): [lamp(u, 0), lamp(u, 1), lamp(0, u), lamp(1, u)],
        (243, 215, 37): erase,
        (35, 222, 84): [lamp(u * 0.25 + 0.75, (951 - 733) / 330)],
    }


if __name__ == "__main__":
    issue(lcomp(), [7, 9, 23, 10, 11, 5], dst="lampout", maxsize=(330, 295), cols=3, zoom=2.0)
