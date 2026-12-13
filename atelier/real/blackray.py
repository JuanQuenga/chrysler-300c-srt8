"""Measured room features reflected in the quarter panel.
This works in geometry space. We invert the camera at each observed pixel, then
reflect the light ray at the local normal and test it against the surveyed room.
"""

from quick import *
import sides as S
from marks import side as sign
from dekwall import room
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from functools import lru_cache


def landmarks():
    # Each path follows the center of a narrow glare or a break in reflected paint.
    # Positive and negative x directions are the same as the primary survey.
    return {
        (95, "strip"): [
            [331, 386],
            [392, 383],
            [475, 381.5],
            [576, 382],
            [665, 382.5],
            [770, 384],
            [815, 385.5],
            [856, 389],
            [883, 391],
            [903, 392],
        ],
        (95, "arch"): [
            [907, 442],
            [882, 439.8],
            [861, 441],
            [839, 445],
            [815, 452.5],
            [803, 458],
            [802, 462],
            [816, 468.2],
            [838, 473.6],
            [855, 480.1],
            [874, 489],
            [890, 491],
            [914, 491],
        ],
        (95, "crease"): [
            [382, 457.4],
            [462, 448.3],
            [547, 437.1],
            [623, 426.8],
            [701, 416.6],
            [773, 406.5],
            [818, 400.7],
            [885, 394.6],
            [907, 392.4],
        ],
        (95, "brick"): [
            [419.5, 457.1],
            [425, 469.7],
            [429.7, 493],
            [433.5, 525],
            [437.4, 572],
            [447, 614],
        ],
        (95, "doorR"): [
            [652, 423.6],
            [657.7, 436],
            [660.1, 455],
            [660.5, 474],
            [661.0, 492],
            [662.4, 499.3],
        ],
        (95, "doorL"): [[717, 416], [727, 431], [730.9, 459], [733.4, 471.8]],
        (95, "windowR"): [[496.2, 447.3], [499.1, 454], [501.6, 469.6], [503.7, 478.4]],
        (95, "windowL"): [[599.0, 432], [604.0, 436.1], [606.0, 445], [606.8, 459.5]],
        (95, "windowSill"): [
            [503.7, 478.4],
            [512, 477],
            [534, 473.5],
            [548, 470.2],
            [581, 463.5],
            [599, 461.0],
            [606.8, 459.5],
        ],
        (95, "chair"): [[503, 521], [533, 520], [563, 519.6], [614, 513], [621, 510.6]],
        (95, "sign"): [[503.0, 490.4], [534, 485], [568, 479], [588.8, 474.8], [612.5, 469.8]],
        (93, "strip"): [
            [662, 369.4],
            [715, 366.8],
            [800, 359.7],
            [873, 351.6],
            [930, 347.5],
            [943, 344.2],
        ],
        (93, "crease"): [
            [708, 428.4],
            [741, 418],
            [797, 399.2],
            [852, 378.5],
            [906, 358],
            [939, 347],
        ],
        (93, "arch"): [
            [931, 380],
            [921, 388],
            [908, 399.2],
            [906, 403],
            [911, 408],
            [920, 417],
            [929, 424],
        ],
        (92, "strip"): [
            [718, 473],
            [701, 468],
            [672, 450],
            [635, 430],
            [583, 403],
            [549, 391.6],
            [512, 378],
            [464, 365],
            [424, 354],
            [415, 352],
        ],
        (92, "second"): [[642, 451], [598, 432], [573, 421], [546, 411], [530, 403], [499, 394]],
        (92, "crease"): [
            [676, 526],
            [623, 505.7],
            [565, 484.8],
            [506, 463],
            [448, 440],
            [393, 418],
        ],
        (91, "strip"): [[1053, 423], [1100, 418], [1181, 417], [1245, 416], [1295, 415]],
        (91, "crease"): [[998, 423], [1064, 420], [1189, 416], [1274, 413], [1339, 410.5]],
        (91, "arch"): [[1082, 468], [1096, 464], [1119, 463], [1146, 464], [1161, 469]],
    }


def sheet(p):
    return S.side(*split(p), dimples=False)


def jac(p, fn=sheet):
    return [(fn(p + k * 0.18) - fn(p - k * 0.18)) / 0.36 for k in np.eye(2)]


def intersection(i, t, fn=sheet):
    from optics import plane

    axis = np.array([1, sign(i), 1])
    c = C[i]
    q = plane(c, t, d=1, value=sign(i) * 867.0)
    p = q[:, [0, 2]].clip([3080, 125], [4586, 1100])
    d = rays(c, t) * axis
    g = position(c) * axis
    # Iteratively intersect the tangent plane with the viewing ray in (s,z).
    for it in range(8):
        B = fn(p)
        u, v = jac(p, fn)
        residual = g - B
        A = np.stack([u, v, d], axis=-1)
        delta = np.linalg.solve(A, residual[..., None])[..., :2, 0]
        p += delta.clip(-86.0, 86.0)
        p = p.clip([3090, 120], [4585.95, 1114])
        if abs(delta).max() < 0.009:
            break
    B = fn(p)
    u, v = jac(p, fn)
    nn = unit(cross(v, u))
    return p, B, nn


def reflections(i, t, fn=sheet):
    p, q, n = intersection(i, t, fn)
    a = np.array([1, sign(i), 1])
    v = unit(position(C[i]) * a - q)
    ray = 2.0 * n * col(dot(n, v)) - v
    return p, q, n, (q * a) @ room.T / 1000.0, (ray * a) @ room.T


def projected(P, D, axis, h):
    return P + col((h - P[:, axis]) / D[:, axis]) * D


def study(A=None):
    for (i, k), pts in landmarks().items():
        if A and not k in A:
            continue
        t = np.array(pts)
        p, q, n, P, D = reflections(i, t)
        gap = S.crown(p[:, 0])[:, 2] - p[:, 1]
        z = projected(P, D, 2, 3.26)
        wall = projected(P, D, 1, 4.86)
        base = projected(P, D, 2, 0.0)
        a = np.stack(
            [
                p[:, 0],
                p[:, 1],
                gap,
                z[:, 1] * 1000.0,
                wall[:, 0] * 1000.0,
                wall[:, 2] * 1000.0,
                base[:, 1] * 1000.0,
            ],
            1,
        )
        n0 = 0 if (i, k) != (95, "strip") else 1
        print(i, k, "s z below · lamp Y wall X wall Z yard Y")
        for u, v in zip(t, a):
            print(*np.rint(u).astype(int), *v.round(1))


if __name__ == "__main__":
    import sys

    study(sys.argv[1:])
