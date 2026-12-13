"""Master break lines of the side skin. Measured rise and plan taper, in mm.
Each fitted trace is shared with the corresponding return on the front or rear lamp.
"""

from draft import *
from greenhouse import pane, WG, BG
from lamps import lamp

SASH = np.array([840.3, 658.0, 8.0, 2.8, -18.4, 11.5])
SD = np.array(
    [
        [1680, 981.5],
        [1840, 1104.6],
        [2002, 1223.5],
        [2104, 1289],
        [2174, 1319.8],
        [2244, 1337.2],
        [2376, 1348.8],
        [2545, 1356.7],
        [2760, 1361.4],
        [2900, 1361.9],
        [3085, 1358.5],
        [3258, 1351.6],
        [3346, 1344.1],
        [3394, 1333.7],
        [3446, 1308.3],
        [3527, 1229.7],
        [3614, 1138.7],
        [3675, 1064.0],
    ]
)
upper = CubicSpline(*SD.T, bc_type="natural")
lower = CubicSpline(
    [1680, 2230, 2730, 3330, 3675], [969, 995.7, 1016, 1034.9, 1044.0], bc_type="natural"
)


def aperture(x, z):
    return XYZ(x, pane(x, z, SASH), z)


def line(F):
    return CubicSpline(F[:, 0], F[:, 1:], bc_type="natural")


def profile(F):
    return CubicSpline(*np.array(F, dtype=float).T, bc_type="natural")


# Height comes from the handles, lateral offsets from 15-view door-gap triangulation.
CRES = np.array(
    [
        [272, 764, 720],
        [355, 800, 764],
        [497, 840, 798.5],
        [785, 864, 823.3],
        [1160, 886, 846.2],
        [1520, 901.4, 865.8],
        [2050, 908.5, 889.5],
        [2516, 909.4, 908.5],
        [3090, 903.1, 927.3],
        [3531, 886.6, 939.8],
        [3900, 871, 947.1],
        [4240, 853, 950.6],
        lamp(1, (951.0 - 733) / 330.0),
    ]
)


def rail(points):
    f = line(points)

    def at(x):
        p = f(x)
        return XYZ(x, p[..., 0], p[..., 1])

    return at


shoulder = rail(CRES)
RUB = np.array(
    [
        [1530, 923, 584.8],
        [1920, 931, 595.6],
        [2360, 935.3, 606],
        [2682, 935, 613],
        [3040, 929, 621.5],
        [3392, 916, 629.9],
    ]
)
strip = rail(RUB)
SILL = np.array(
    [
        [1307, 879, 256],
        [1550, 877, 261],
        [2160, 885, 269],
        [2690, 884, 271.5],
        [3210, 873, 276.5],
        [3440, 874, 279],
    ]
)
step = rail(SILL)


def guides():
    u = np.linspace(0, 1, 120)
    x = np.linspace(1680, 3675, 170)
    return {
        (87, 255, 230): [
            shoulder(np.linspace(510, 4586, 198)),
            lamp(1, u),
            lamp(0, u),
            lamp(u, 0),
            lamp(u, 1),
        ],
        (252, 225, 70): [strip(np.linspace(1531, 3392, 50)), step(np.linspace(1310, 3440, 65))],
        (239, 245, 250): [aperture(x, upper(x)), aperture(x, lower(x))],
    }


if __name__ == "__main__":
    issue(guides(), [4, 11, 13, 7, 1, 5], "sideguides", (675, 238), cols=2)
