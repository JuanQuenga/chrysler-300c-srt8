"""Rear fascia rails digitised across the walk-around in original 1440 px coordinates.
Lines run from one rear arch to the centreline. Use perpendicular distance to avoid
forcing false point correspondences across the long, featureless runs.
"""

from draft import *
import apron
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
from sides import arches

# Highlight along the lower skirt. Centre of the second bright line across the rear.
lower = {
    4: [[1181, 753], [1201, 750], [1240, 745], [1268, 742], [1282, 740]],
    5: [[1091, 772.9], [1126, 769.4], [1164, 767.8], [1216, 765.7], [1242, 764.6], [1258, 758.8]],
    6: [
        [914, 776],
        [947, 777],
        [999, 779.3],
        [1047, 781.3],
        [1076, 782.1],
        [1099, 778],
        [1133, 770],
        [1171, 755],
        [1202, 740],
    ],
    7: [
        [664, 800],
        [699, 806.5],
        [732, 813.8],
        [787, 825.5],
        [808, 829],
        [836, 830.6],
        [870, 827.1],
        [947, 816],
        [1062, 792.2],
    ],
    8: [
        [490, 766],
        [508, 771.5],
        [546, 789],
        [571, 800],
        [601, 805.3],
        [667, 805.3],
        [729, 801.1],
        [821, 792.8],
        [886, 784.7],
    ],
    9: [[1031, 775], [1006, 781.5], [970, 785], [903, 791.5], [821, 796.8], [723, 798.5]],
    10: [
        [905, 774.5],
        [883, 779.5],
        [851, 792.5],
        [822, 804.2],
        [805, 808.5],
        [780, 811.3],
        [737, 810],
        [686, 805.7],
        [603, 798.3],
        [508, 784.3],
    ],
    11: [
        [673, 804],
        [642, 806.4],
        [586, 814],
        [537, 820],
        [515, 821.3],
        [492, 820.2],
        [423, 809.6],
        [323, 787],
    ],
    12: [
        [479, 793.3],
        [449, 793.7],
        [410, 795.3],
        [351, 796.6],
        [309, 796.2],
        [287, 793.8],
        [267, 785.7],
        [249, 777.1],
    ],
    13: [[341, 780.7], [318, 779.5], [265, 777.4], [203, 774.9], [185, 771.3], [178, 767.2]],
    14: [[265, 742.5], [222, 738.6], [195, 736.3], [153, 732.5], [136, 729.5]],
    22: [
        [798, 749],
        [776, 755.1],
        [737, 769.6],
        [700, 783.2],
        [670, 790],
        [646, 792.5],
        [583, 793.1],
        [510, 790.6],
        [373, 785],
        [295, 779.7],
    ],
    23: [
        [613, 721],
        [639, 730],
        [684, 752.6],
        [714, 764.1],
        [745, 775.7],
        [783, 778.8],
        [862, 777.9],
        [958, 773.8],
        [1068, 767.9],
        [1150, 760.5],
    ],
}
# Underside edge of the raised bumper strip. At the corner it hooks upwards
# and turns into the quarter just under the outside of the lamp.
upper = {
    7: [
        [747, 681.5],
        [753, 713],
        [758, 720],
        [773, 724],
        [807, 727],
        [850, 728.4],
        [895, 722.2],
        [946, 715.4],
        [1029, 700.4],
    ],
    8: [
        [538, 649],
        [539, 679],
        [544, 690],
        [556, 695.7],
        [578, 699.4],
        [610, 700.3],
        [647, 699.6],
        [721, 694.8],
        [791, 687.3],
        [890, 677.5],
    ],
    9: [[1041, 665], [1033, 676.4], [1015, 681], [955, 685.2], [840, 690.8], [722, 691.4]],
    10: [
        [859, 659],
        [849, 691],
        [843, 701],
        [831, 704],
        [796, 709.5],
        [754, 708.5],
        [686, 705.2],
        [611, 695.4],
        [510, 682.6],
    ],
    11: [
        [578, 686],
        [571, 711],
        [566, 721],
        [554, 724.5],
        [523, 727.4],
        [508, 727.9],
        [463, 724.2],
        [405, 716],
        [343, 705.5],
    ],
    12: [
        [379, 686],
        [371, 706],
        [364, 713.3],
        [352, 717.1],
        [323, 716.9],
        [301, 713],
        [276, 705.8],
        [245, 693],
    ],
    13: [[239, 671], [230, 696], [225, 701.2], [219, 701.8], [197, 701.6], [180, 695]],
    14: [[181, 640], [174, 660], [171, 664.7], [164, 666], [144, 665.2], [133, 661.4]],
    22: [
        [744, 595],
        [738, 629],
        [733, 640.5],
        [724, 647],
        [689, 654.5],
        [633, 657],
        [545, 656],
        [446, 654],
        [298, 646],
    ],
    23: [
        [670, 565],
        [675, 610],
        [680, 619],
        [698, 624.8],
        [724, 630.7],
        [762, 634],
        [837, 633.5],
        [951, 627],
        [1103, 618.5],
        [1188, 613.9],
    ],
}


def arch(z):
    a = arches[1]
    return a.curve(a.tAtZ(z, True))


def gen(p, u):
    q = arc(p)
    # tangent lies in Y direction at the centre
    return CubicSpline(
        q,
        p,
        bc_type=((2, np.zeros(3)), (1, np.array([0.0, -length(np.diff(p, axis=0)).sum(), 0.0]))),
    )(u)


def closest(s, v):
    a = v[:-1]
    d = np.diff(v, axis=0)
    i = cKDTree(v).query(s)[1]
    ix = np.stack([i - 1, i], -1).clip(0, len(a) - 1)
    w = d[ix]
    x = a[ix]
    u = ((s[:, None, :] - x) * w).sum(2) / (w * w).sum(2).clip(0.00001)
    r = s[:, None, :] - x - w * u.clip(0, 1)[..., None]
    j = (r * r).sum(2).argmin(1)
    return r[np.arange(len(r)), j]


def initL():
    return np.array(
        [
            arch(339),
            [4473, 846, 349],
            [4590, 821, 359],
            [4690, 800, 365],
            [4775, 775, 366],
            [4844, 729, 366],
            [4882, 645, 366],
            [4916, 521, 366],
            [4945, 384, 366],
            [4968, 188, 366],
            [4975, 0, 366],
        ]
    )


def initU():
    return np.array(
        [
            [4663, 840, 733],
            [4709.0, 834.0, 651.0],
            [4729.0, 831.0, 635],
            [4790, 808, 633],
            [4849, 771, 633],
            [4888, 689, 633],
            [4912, 589, 633],
            [4938, 468, 633],
            [4959, 316, 633],
            [4973, 170, 633],
            [4977, 0, 633],
        ]
    )


def fit(kind="L", quiet=False):
    L = kind == "L"
    data = lower if L else upper
    p0 = initL() if L else initU()
    d0 = np.diff(p0, axis=0)
    n = unit(d0)

    # Point-to-curve, with weak smoothness and station-order constraints
    def objective(v):
        p = v.reshape(-1, 3)
        q = gen(p, np.linspace(0, 1, 338))
        terms = [
            (p - p0) / [28, 26, 24],
            p[-1, 1:2] / 0.05,
            (length(np.diff(p, axis=0)) - length(d0)) / 6,
        ]
        if L:
            terms.append((p[0] - arch(p[0, 2]))[:2] / 2.0)
            terms.append(np.diff(p[:, 2], n=2) / 3.0)
            terms.append(np.diff(p[4:, 2]) / 3.2)
        else:
            terms.append((p[0] - p0[0]) / [1.0, 1.0, 1.0])
            terms.append((p[:3] - p0[:3]) / [9.0, 7.0, 6.0])
            terms.append((p[3:] - p0[3:]) / [16.0, 15.0, 7.0])
            terms.append(np.diff(p[3:] - p0[3:], 2, axis=0) / 6.0)
            terms.append((p[-1] - [4976.0, 0.0, 634.0]) / [7.0, 1.0, 4.0])
            terms.append(np.diff(p[3:, 2], n=2) / 2.4)
            terms.append(np.diff(p[2:, 2]) / 4.0)
        for i, pts in data.items():
            poly = uv(i, q)
            r = closest(np.array(pts), poly)
            terms.append(r / 1.7)
            if (L and i != 9) or not L and i in (7, 8, 11, 12, 14, 22, 23):
                terms.append((poly[0] - pts[0]) / 2.9)
        return np.concatenate([row.ravel() for row in terms])

    r = least_squares(objective, p0.ravel(), loss="soft_l1", max_nfev=70)
    p = r.x.reshape(-1, 3)
    print(kind, "initial and fitted")
    print(np.round(np.c_[p0, p], 1))
    if not quiet:
        for i, pts in data.items():
            v = uv(i, gen(p, np.linspace(0, 1, 348)))
            off = closest(np.array(pts), v)
            print(i, np.median(length(off)).round(1), np.round(off[:, 1], 1))
    return p


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        for kind in ["L", "U"]:
            p = fit(kind)
            np.save(WORK / ("rail" + kind + ".npy"), p)
# Outer lip of the tail pipe. The cylindrical section is cut on a bias.
tailpipes = {
    7: [
        [893, 855],
        [895, 848],
        [902, 840],
        [912, 832],
        [917, 831],
        [920, 834],
        [918, 843],
        [910, 853],
        [900, 860],
        [895, 860],
    ],
    8: [
        [672, 834],
        [674, 827],
        [679, 821],
        [686, 815],
        [695, 812],
        [703, 814],
        [706, 820],
        [702, 831],
        [695, 838],
        [684, 843],
        [677, 842],
        [674, 840],
    ],
    9: [
        [914, 821],
        [917, 813],
        [923, 807],
        [930, 806],
        [938, 807],
        [946, 815],
        [948, 820],
        [944, 827],
        [935, 832],
        [927, 833],
        [919, 830],
    ],
    10: [
        [684, 829],
        [686, 824],
        [691, 822],
        [699, 823],
        [709, 830],
        [716, 839],
        [716, 845],
        [711, 849],
        [703, 849],
        [693, 843],
        [687, 837],
    ],
    22: [
        [530, 823],
        [532, 817],
        [537, 813],
        [544, 812],
        [554, 814],
        [564, 821],
        [571, 830],
        [573, 839],
        [571, 845],
        [565, 849],
        [557, 849],
        [547, 846],
        [538, 839],
        [532, 832],
    ],
    23: [
        [862, 819],
        [865, 811],
        [872, 805],
        [882, 797],
        [891, 793],
        [898, 792],
        [904, 795],
        [907, 801],
        [905, 811],
        [899, 820],
        [890, 827],
        [879, 832],
        [871, 832],
        [865, 829],
    ],
}


def pipeline(p, theta):
    x, y, z, R, b, c = p
    dx = R * (np.cos(theta) * b + np.sin(theta) * c)
    return np.stack([x + dx, y + R * np.cos(theta), z + R * np.sin(theta)], axis=-1)


def getpipe():
    start = np.array([4905.5, 519.6, 294.3, 45.0, -0.16, 0.22])

    def fun(p):
        q = pipeline(p, np.linspace(0, 2 * np.pi, 138))
        a = [(p - start) / [10.0, 6.0, 5.0, 1.06, 0.33, 0.27]]
        for i, t in tailpipes.items():
            v = uv(i, q)
            a.append(closest(np.array(t), v).ravel() / 1.33)
        return np.concatenate(a)

    r = least_squares(fun, start, loss="soft_l1")
    print("fit pipe", r.x)
    for i, t in tailpipes.items():
        v = uv(i, pipeline(r.x, np.linspace(0, 2 * np.pi, 138)))
        e = length(closest(np.array(t), v))
        print(i, np.round(np.quantile(e, [0.5, 0.9]), 2), np.round(np.r_[v.min(0), v.max(0)], 1))
    return r.x


def truepipe():
    start = np.array([4905.0, 520.0, 295.0, 4905.0, 520.0, 288.0, 45.0, 0.05, 0.52])

    def fun(p):
        a = [
            (p - start) / [12.0, 8.0, 7.0, 12.0, 8.0, 7.0, 0.44, 0.22, 0.29],
            (p[:2] - p[3:5]) / [5.0, 5.0],
        ]
        for i, t in tailpipes.items():
            k = (i in (9, 10, 11, 22)) * 3
            q = pipeline(np.r_[p[k : k + 3], p[6:]], np.linspace(0, 2 * np.pi, 181))
            v = uv(i, q)
            a.append(closest(np.array(t), v).ravel() / 1.48)
        return np.concatenate(a)

    r = least_squares(fun, start, loss="soft_l1")
    print(r.x)
    for i, t in tailpipes.items():
        k = (i in (9, 10, 11, 22)) * 3
        v = uv(i, pipeline(np.r_[r.x[k : k + 3], r.x[6:]], np.linspace(0, 2 * np.pi, 181)))
        e = length(closest(np.array(t), v))
        print(i, np.round(np.quantile(e, [0.5, 0.9]), 2), np.round(np.r_[v.min(0), v.max(0)], 1))
    return r.x


band = {
    4: [[1138, 664.8], [1153, 664.3], [1177, 661.1], [1195, 659.9], [1238, 657.6], [1273, 655.3]],
    6: [[891, 657], [907, 657.3], [956, 660.5], [989, 661.8], [1012, 662.5], [1041, 664]],
    7: [[609, 654.5], [623, 656.4], [653, 659], [704, 670], [744, 678.2]],
    11: [[730, 674.3], [709, 675.2], [680, 677.4], [624, 681.1], [581, 685.6]],
    13: [[397, 675.3], [373, 674.1], [353, 673.3], [291, 671.4], [239, 671.6]],
    14: [[315, 645.5], [302, 644.8], [272, 642.8], [242, 641.8], [181, 639.8]],
    23: [[573, 540.1], [589, 541.2], [606, 544.0], [650, 555.1], [670, 560.6]],
}


def fitband():
    from sides import side
    from flanks import A1

    def gen(u):
        z, x1, x2, x3, x4, x5 = u
        v = A1.at(A1.tAtZ(z, True))
        t = np.linspace(0, 1, 181)
        x = 4586.0 * t + v[0] * (1 - t)
        h = CubicSpline(
            np.r_[v[0], 4213.0, 4270.0, 4350.0, 4430.0, 4508.0, 4586.0],
            np.r_[z, x1, x2, x3, x4, x5, 733.0],
            bc_type="natural",
        )
        return side(x, h(x))

    start = np.array([715.0, 715.0, 718.0, 720.0, 724.0, 729.0])

    def fun(u):
        p = gen(u)
        rows = [(u - start) / 13, np.diff(np.r_[u, 733.0], 2) / 3.0]
        for i, pts in band.items():
            v = uv(i, p)
            rows.append(closest(np.array(pts), v).ravel() / 1.39)
            if i in (4, 7, 11, 13, 14, 23):
                rows.append((v[0] - pts[0]) / 2.4)
        return np.concatenate(rows)

    opt = least_squares(fun, start, loss="soft_l1", max_nfev=11)
    print("band", opt.x)
    p = gen(opt.x)
    for i, pts in band.items():
        v = uv(i, p)
        print(
            i, "tip", v[0].round(1), "obs", pts[0], "DY", closest(np.array(pts), v)[:, 1].round(1)
        )
    print(p[::20].round(2))
