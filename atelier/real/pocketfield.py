"""Survey and reflection fit of the license plate indentation.
Parameter domain is the projection on the Y-Z plane in millimetres.
"""

from quick import *
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from functools import lru_cache
import sys

family = [7, 8, 9, 10, 11, 22, 23]


def original(u, v):
    base = 4934.07 - 0.213 * (v - 543.0) - 4.72 * step(542.0, 465.0, v) - 0.000022 * u * u
    recess = 1.36 * gauss((abs(u) - 89.15) / 10.4) * gauss((v - 602.93) / 10.4)
    ease = 0.18 * sin((v - 473.0) * 0.047) * cos(u * 0.026) + 0.12 * cos(u * 0.041) * gauss(
        (v - 509.0) / 43.0
    )
    return xyz(base + ease - recess, u, v)


def domain(n=172, m=54):
    x = ls(n, -268.0, 268.0)
    z = ls(m, 627.0, 466.0)
    return np.meshgrid(x, z)


def field(surface, params):
    y, z = params
    q = surface(y, z)
    dx = (surface(y + 0.28, z) - surface(y - 0.28, z)) / 0.56
    dz = (surface(y, z + 0.28) - surface(y, z - 0.28)) / 0.56
    n = unit(cross(dx, dz))
    return q, n


def rays_scene(i, q, n):
    view = unit(position(C[i]) - q)
    r = 2.0 * col(dot(view, n)) * n - view
    return view, r


def plane_hits(q, r):
    q = q * 0.001
    d = r[..., 1] + 0.1832458 * r[..., 0]
    t = (7.9648 - q[..., 1] - 0.1832458 * q[..., 0]) / np.maximum(0.016, d)
    return q + r * col(t)


def actual(i, q, folder=None):
    v = (
        np.array(shot(i))
        if folder is None
        else cv2.imread(str(WORK / folder / f"{i:02}.png"))[..., ::-1]
    )
    p = project(C[i], q.reshape(-1, 3)).reshape(*q.shape[:-1], 2).astype("f")
    return cv2.remap(v, (p + 0.5) * (v.shape[1] / 1440.0) - 0.5, None, cv2.INTER_LINEAR)


def render(surface, tag, folder="camera-b"):
    y, z = domain(391, 112)
    q, n = field(surface, (y, z))
    lines = []
    for i in family:
        a = actual(i, q)
        b = actual(i, q, folder)
        view, r = rays_scene(i, q, n)
        E = plane_hits(q, r)
        for k in [0, 1]:
            x, yy, h = split(E)
            w = 0.82 - 0.73 * (
                ((x > 10.194) & (x < 12.446) & (h < 2.177))
                | ((x > 16.877) & (x < 19.771) & (h < 2.953))
                | ((x > 13.062) & (x < 14.706) & (h > 1.445) & (h < 2.179))
            )
            w = np.where((h < 0.0) | (h > 3.7) | (x > 21.907), 0.31, w)
        c = np.stack([w, w, w], 2)
        if i in [9, 10, 22, 11]:
            c = r * 0.5 + 0.5
        lines.append(np.hstack([a, b, np.uint8(c.clip(0.0, 1.0) * 255.0)]))
    out = np.vstack(lines)
    Image.fromarray(out).save(WORK / (tag + ".jpg"), quality=97)


if __name__ == "__main__":
    render(original, "pocket-first")


def tools(y, z):
    # Low order continuous tool profile, mirrored about the vehicle center plane.
    # Tensor-product polynomials in squared width let the lower corners round up.
    u = y / 265.0
    v = (z - 543.0) / 84.0
    a = 0.5 * (3.0 * u**2 - 1.0)
    b = 0.125 * (35.0 * u**4 - 30.0 * u**2 + 3.0)
    c = (231.0 * u**6 - 315.0 * u**4 + 105.0 * u**2 - 5.0) / 16.0
    low = step(0.138, -0.966, v)
    e = np.exp(-(((np.sqrt(y**2 + 1.0) - 152.0) / 26.0) ** 2))
    f = np.exp(-(((np.sqrt(y**2 + 1.0) - 95.0) / 26.0) ** 2))
    right = np.exp(-(((np.sqrt(y**2 + 1.0) - 228.0) / 33.0) ** 2))
    return np.stack(
        [
            u * 0.0 + 1.0,
            v,
            low,
            v * v,
            v**3,
            a,
            a * v,
            a * low,
            a * v * v,
            a * v**3,
            b,
            b * v,
            b * low,
            b * v * v,
            c,
            c * v,
            e,
            e * v,
            f,
            f * v,
            right,
            right * v,
        ],
        -1,
    )


def skin(y, z, params):
    y, z = np.broadcast_arrays(y, z)
    mount = 1.37 * gauss((abs(y) - 89.15) / 12.92) * gauss((z - 602.93) / 13.73)
    x = 4934.07 - 0.213 * (z - 543.0) - 4.72 * step(542.0, 465.0, z) - 0.000022 * y * y
    ease = 0.085 * sin((z - 473.0) * 0.047) * cos(y * 0.026) + 0.061 * cos(y * 0.041) * gauss(
        (z - 509.0) / 43.0
    )
    return xyz(x + tools(y, z) @ params + ease - mount, y, z)
