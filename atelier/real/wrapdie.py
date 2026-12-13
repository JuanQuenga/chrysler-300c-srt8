"""Numerical die correction for the painted bumper end.

A common field across both adjacent panels removes the reflected dent
below the marker and the break in tangent at x = 269 mm. The lower return
is rounded back towards the undertray before it reaches the tire.
"""

from forge import *


def build():
    from wrapcheck import section
    from foreform import uncompensated

    xs = np.array([175, 200, 224, 248, 269, 300, 335, 370, 404, 440])
    zs = np.array([223, 260, 300, 351, 389, 451, 476, 526, 560, 576])
    table = np.array(
        [
            [704.6, 716.8, 730.7, 743.9, 755.2, 772.0, 791.1, 810.0, 827.0, 839.7],
            [708.3, 727.4, 741.72, 754.96, 766.13, 782.1, 800.4, 820.0, 836.89, 849.0],
            [714.0, 738.4, 752.56, 765.49, 776.5, 792.4, 810.51, 829.53, 846.47, 858.0],
            [725.7, 750.5, 764.12, 776.31, 787.21, 803.0, 820.0, 838.62, 855.62, 867.8],
            [732.0, 755.8, 770.19, 782.9, 793.05, 807.33, 825.0, 842.93, 860.9, 874.2],
            [734.9, 758.12, 772.94, 785.52, 795.92, 810.46, 828.26, 846.51, 867.72, 883.2],
            [734.9, 758.29, 772.96, 785.54, 795.71, 810.0, 828.02, 846.46, 868.6, 886.3],
            [733.0, 758.34, 772.92, 785.03, 794.32, 808.64, 827.4, 845.86, 867.0, 888.7],
            [726.8, 756.6, 772.2, 784.8, 793.8, 806.66, 824.1, 844.8, 864.0, 886.4],
            [720.6, 753.1, 770.0, 783.3, 792.8, 805.8, 823.2, 843.5, 861.5, 884.4],
        ]
    )
    target = RectBivariateSpline(zs, xs, table, s=2.34)
    xk = ls(121, 175.0, 440.0)
    zk = ls(145, 226.0, 576.0)
    base = np.stack([uncompensated(section(z, xk)) for z in zk])
    x, y, z = split(base)
    change = target.ev(z, x) - y
    # Preserve the signed derivative in all cut walls. Delta depends only
    # on the transverse section coordinates and not on the material.
    print("fender correction range", np.round(np.percentile(change, [0, 5, 50, 95, 100]), 1))
    np.savez(A / "wrap-fit.npz", x=xk, z=zk, dy=change)


@lru_cache(maxsize=1)
def die():
    with np.load(A / "wrap-fit.npz") as data:
        return RectBivariateSpline(data["z"], data["x"], data["dy"])


def correct(p):
    x, y, z = split(p)
    mask = (x > 157.0) & (x < 635.0) & (z < 592.0) & (abs(y) > 536.0)
    x, y, z = x[mask], y[mask], z[mask]
    side = np.sign(y)
    a = abs(y)
    shape = (
        smoother(175.0, 216.0, x)
        * smoother(440.0, 369.0, x)
        * smoother(226.0, 294.0, z)
        * smoother(576.0, 524.0, z)
    )
    dy = die().ev(z, x) * shape
    # Narrow angled shadow underneath the guard.
    dy -= (
        1.58
        * step(478.0, 487.0, z)
        * step(540.0, 503.0, z)
        * step(175.0, 221.0, x)
        * step(354.0, 315.0, x)
    )
    # Progressively deepen the roll beside the arch. Below the old floor
    # the liner follows the return all the way to the tangent of the metal.
    d = z - (183.0 - 0.04793 * (x - 269.0))
    g = step(206.0, 380.0, x) * step(606.0, 442.0, x)
    h = 31.0 + 13.23 * step(266.0, 389.0, x)
    s = clip(1.0 - d / h)
    lateral = (14.6 + 13.17 * step(286.0, 404.0, x)) * s**2.16
    dy -= lateral * g
    dx = -g * step(357.0, 439.0, x) * s**2.36 * 6.5
    dz = (
        (2.69 + 1.24 * step(376.0, 442.0, x))
        * step(46.0, 0.0, d)
        * step(160.0, 314.0, x)
        * step(567.0, 442.0, x)
    )
    q = p.copy()
    q[mask] += xyz(dx, dy * side, dz) * col(smoother(536.0, 685.0, a))
    return q


if __name__ == "__main__":
    build()
