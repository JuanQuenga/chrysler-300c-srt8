"""Examine transverse and vertical fairness at the bumper seam."""

from quick import *
from nose import bumper
from sides import side as wall
from foreform import corr
from scipy.interpolate import PchipInterpolator


def section(z, x):
    u = ls(661, 670.0, 880.0)
    p = bumper(u, z)
    y = wall(np.clip(x, 269.0, None), z)[:, 1]
    q = PchipInterpolator(p[:, 0], p[:, 1])(x)
    mask = x < 269.0
    return xyz(x, np.where(mask, q, y), z)


def table(xs, zs, fn=corr):
    M = np.array([fn(section(z, xs)) for z in zs])
    print("X", xs)
    for z, q in zip(zs, M):
        print(z, " ".join("%4.1f" % x for x in q[:, 1]))
    return M


if __name__ == "__main__":
    p = table(
        np.array(
            [
                174.0,
                192.0,
                215.0,
                240.0,
                255.0,
                269.0,
                283.0,
                305.0,
                334.0,
                359.0,
                390.0,
                419.0,
                445.0,
            ]
        ),
        [250.0, 269.0, 309.0, 362.0, 404.0, 424.0, 445.0, 469.0, 488.0, 533.0, 571.0],
    )
