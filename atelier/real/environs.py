"""Sunlight occluders and reflected shapes for the real outdoor camera rig.

No photographed textures. None of this scene becomes part of the car.
Coordinates are metres. Positive X is rearward and positive Y is curbside.
"""

import numpy as np, os
from math import pi, cos, sin, atan, atan2, hypot
from daylight import *


def aggregate(n, link, p, tex):
    # Separate aggregate, fines, tar, block patches and the worn paint of the stripes.
    # Use object coordinates in metres so the texture works under camera movements.
    coord = tex.outputs["Object"]

    def node(name, x, y):
        k = n.new("ShaderNode" + name)
        k.location = (x, y)
        return k

    def connect(t, i, a):
        if isinstance(a, (float, tuple, int)):
            t.inputs[i].default_value = a
        else:
            link(a, t.inputs[i])

    def op(mode, a, d, x, y):
        g = node("Math", x, y)
        g.operation = mode
        connect(g, 0, a)
        connect(g, 1, d)
        return g.outputs[0]

    def noise(scale, detail, x, y):
        g = node("TexNoise", x, y)
        link(coord, g.inputs[0])
        g.inputs["Scale"].default_value = scale
        g.inputs["Detail"].default_value = detail
        g.inputs["Roughness"].default_value = 0.659
        return g.outputs[0]

    def spread(v, a, d, e, f, x, y):
        s = node("MapRange", x, y)
        for j, l in enumerate((v, a, d, e, f)):
            connect(s, j, l)
        return s.outputs[0]

    def mix(a, d, c, x, y):
        g = node("MixRGB", x, y)
        connect(g, 1, a)
        connect(g, 2, d)
        connect(g, 0, c)
        return g.outputs[0]

    def dot(d, x, y):
        k = node("VectorMath", x, y)
        k.operation = "DOT_PRODUCT"
        link(coord, k.inputs[0])
        k.inputs[1].default_value = (*d, 0.0)
        return k.outputs[1]

    tex.location = (-2260, 100)
    # 4 to 16 mm stones, shallow water stains and larger tar patches
    fine = noise(264.0, 0.63, -1910, -40)
    stone = noise(82.0, 1.3, -1910, 420)
    wash = noise(3.76, 4.0, -1910, 875)
    slab = noise(0.782, 3.0, -1910, 1350)
    grains = mix(fine, stone, 0.47, -1540, 328)
    blend = mix(wash, slab, 0.557, -1520, 912)
    w = mix(grains, blend, 0.325, -1242, 647)
    k = spread(w, 0.431, 0.606, 0.0, 1.0, -1000, 588)
    tone = mix((0.056, 0.056, 0.047, 1), (0.652, 0.564, 0.455, 1), k, -750, 621)
    # Voronoi edge distance and mottled noise for intermittent shrinkage cracks
    v = node("TexVoronoi", -1880, -538)
    v.feature = "DISTANCE_TO_EDGE"
    v.inputs["Scale"].default_value = 0.659
    l = node("TexNoise", -2400, -702)
    l.inputs["Scale"].default_value = 9.53
    l.inputs["Detail"].default_value = 4.7
    link(coord, l.inputs[0])
    g = node("VectorMath", -2160, -639)
    g.operation = "MULTIPLY_ADD"
    link(l.outputs["Color"], g.inputs[0])
    g.inputs[1].default_value = (0.084,) * 3
    link(coord, g.inputs[2])
    link(g.outputs[0], v.inputs[0])
    h = spread(wash, 0.421, 0.587, 0.001, 0.009, -1551, -180)
    cracks = op("LESS_THAN", v.outputs[0], h, -1245, -426)
    dry = spread(slab, 0.459, 0.607, 0.0, 0.884, -1200, 44)
    contact = op("MULTIPLY", dry, cracks, -989, -272)
    tone = mix(tone, (0.008, 0.008, 0.008, 1), contact, -448, 540)
    # Paint is almost abraded away at the ends of the spaces
    length = dot((0.18325, 1.0), -1850, 2078)
    edge = dot((1.0, -0.18325), -1868, 1730)
    s = op("SUBTRACT", edge, 4.602, -1660, 1690)
    s = op("PINGPONG", s, 1.373, -1420, 1670)
    on = spread(s, 0.043, 0.061, 1.0, 0.0, -1170, 1610)
    on = op("MULTIPLY", on, op("GREATER_THAN", length, 1.374, -1160, 1952), -926, 1550)
    on = op("MULTIPLY", on, op("LESS_THAN", length, 7.64, -945, 2044), -672, 1602)
    wear = spread(w, 0.447, 0.579, 0.324, 0.985, -778, 1127)
    on = op("MULTIPLY", on, wear, -395, 1390)
    faded = mix((0.335, 0.224, 0.031, 1), (0.913, 0.688, 0.217, 1), k, -414, 939)
    tone = mix(tone, faded, on, -166, 628)
    bump = node("Bump", -439, -240)
    bump.inputs["Strength"].default_value = 0.37
    bump.inputs["Distance"].default_value = 0.0013
    plug = op("SUBTRACT", grains, op("MULTIPLY", contact, 0.52, -796, -100), -631, 132)
    link(plug, bump.inputs["Height"])
    link(bump.outputs[0], p.inputs["Normal"])
    link(tone, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.811
    p.inputs["Specular IOR Level"].default_value = 0.153


def world(F, key, *p):
    F.facet(key, *[(x, -y, z) for x, y, z in p])


def box(F, x, y, z, l, w, h, key):
    F.box(x - l * 0.5, x + l * 0.5, z, z + h, -y + w * 0.5, -y - w * 0.5, key)


def post(F, c0, c1, r, key, n=6, r1=None):
    if r1 is None:
        r1 = r
    a, b = np.asarray(c0, "d"), np.asarray(c1, "d")
    d = b - a
    d /= np.linalg.norm(d)
    t = np.eye(3)[np.argmin(abs(d))]
    h = np.cross(d, t)
    h /= np.linalg.norm(h)
    e = np.cross(d, h)
    angle = np.arange(n + 1) * 2 * pi / n
    u = np.cos(angle)[:, None] * h + np.sin(angle)[:, None] * e
    for j in range(n):
        world(F, key, a + r * u[j], a + r * u[j + 1], b + r1 * u[j + 1], b + r1 * u[j])
    world(F, key, *(b + r1 * u[:-1]))


def warehouse(F):
    # Blue gable behind the luggage compartment. Two walls are at an angle to both bays.
    # The closest eave and the far corner were triangulated from 00, 19 and 20.
    ax, ay = 49.13, 4.87
    u = np.array([0.98, -0.202, 0.0])
    v = np.array([0.202, 0.98, 0.0])
    p = lambda s, t, z: np.array([ax, ay, z]) + s * u + t * v
    for y in (0, 29):
        world(F, "blue", p(0, y, 0), p(32.25, y, 0), p(32.25, y, 5.4), p(0, y, 5.4))
        for x in np.arange(0.0, 32.0, 0.326):
            world(
                F,
                "blue2",
                p(x, y - 0.04, 0),
                p(x + 0.067, y - 0.04, 0),
                p(x + 0.067, y - 0.04, 5.41),
                p(x, y - 0.04, 5.41),
            )
        post(F, p(-0.08, y, 5.41), p(32.35, y, 5.41), 0.102, "frame")
    for x in (0, 32.25):
        world(
            F, "blue", p(x, 0, 0), p(x, 0, 5.42), p(x, 14.5, 6.62), p(x, 29.0, 5.42), p(x, 29.0, 0)
        )
        for y in np.arange(0.07, 28.94, 0.329):
            world(
                F,
                "blue2",
                p(x - 0.036, y, 0),
                p(x - 0.036, y, 5.42),
                p(x - 0.036, y + 0.052, 5.42),
                p(x - 0.036, y + 0.052, 0),
            )
        post(F, p(x, 0, 5.4), p(x, 14.5, 6.62), 0.107, "frame")
        post(F, p(x, 29.0, 5.4), p(x, 14.5, 6.62), 0.107, "frame")
        post(F, p(x, 0, 0), p(x, 0, 5.4), 0.067, "frame")
    for t in (0, 29):
        world(
            F,
            "fold",
            p(-0.17, t, 5.48),
            p(32.49, t, 5.48),
            p(32.49, 14.5, 6.68),
            p(-0.17, 14.5, 6.68),
        )
    for s in (4.1, 19.2):
        world(
            F,
            "frame",
            p(s, -0.066, 0),
            p(s + 1.26, -0.066, 0),
            p(s + 1.26, -0.066, 2.43),
            p(s, -0.066, 2.43),
        )
        world(
            F,
            "door",
            p(s + 0.06, -0.12, 0.17),
            p(s + 1.19, -0.12, 0.17),
            p(s + 1.19, -0.12, 2.38),
            p(s + 0.06, -0.12, 2.38),
        )
        post(F, p(s + 0.58, 0.0, 3.9), p(s + 0.58, -0.533, 4.237), 0.072, "frame")
        post(F, p(s + 0.58, -0.412, 4.161), p(s + 0.58, -0.719, 4.112), 0.117, "ink")
    for h in [0.14, 0.51, 0.978]:
        post(F, p(-3.41, -2.0, h), p(14.36, -2.0, h), 0.033, "ochre", 5)
    for s in np.linspace(-3.41, 14.36, 11):
        post(F, p(s, -2.0, 0.012), p(s, -2.0, 1.0), 0.034, "ochre", 5)
    # Pale industrial building across the road facing the front of the car
    box(F, -76.0, 3.0, 0.0, 22.6, 42.5, 5.21, "cloud")
    box(F, -65.0, 3.0, 5.2, 1.23, 42.9, 0.164, "roof")
    for y in [-16.0, -4.4, 7.9, 19.2]:
        box(F, -64.6, y, 0.0, 0.48, 2.37, 5.231, "rust")
    for y in [-23.0, -20.0, 21.0, 24.0, 27.0]:
        box(F, -64.1, y, 0.0, 0.31, 2.66, 3.825, "bay")
    box(F, -73.0, -32.0, 0.0, 21.0, 34.0, 3.9, "bay")
    box(F, -63.0, 13.3, 0.0, 3.87, 8.85, 3.14, "rust")
    box(F, -62.1, 13.3, 3.03, 3.55, 9.25, 0.23, "frame")
    for y in [11.05, 14.42]:
        box(F, -61.0, y, 0.0, 0.42, 2.54, 2.27, "window")
    # High-voltage service beyond the fence. Soft arc high enough to break up reflections.
    for x, y, h in [(89.0, -15.7, 8.31), (72.0, -8.79, 7.69), (-20.26, 9.88, 7.953)]:
        post(F, (x, y, 0), (x, y, h), 0.132, "limb", 8, r1=0.083)
        if x < 0 and y < 0:
            box(F, x, y + 0.247, h - 0.26, 0.31, 0.784, 0.276, "frame")
        else:
            box(F, x, y, h - 0.36, 0.133, 1.58, 0.135, "bark")
    for k in range(2):
        v = np.linspace(0, 1.0, 25)
        q = np.c_[24 + v * 5, -12.0 + 20.0 * v, 3.928 + k * 0.51 - 0.91 * v * (1 - v)]
        for a, b in zip(q, q[1:]):
            post(F, a, b, 0.006, "bark", 3)


def vehicle(F, x, y, rot, color="silver", truck=False):
    u = np.array([cos(rot), sin(rot), 0.0])
    v = np.array([-sin(rot), cos(rot), 0.0])
    p = lambda s, t, h: np.array([x, y, h]) + s * u + t * v

    def carbox(key, a, r, lo, hi, w):
        for i in (1, -1):
            t = w * i
            b = r if i > 0 else a
            h = hi if i > 0 else lo
            world(F, key, p(a, t, lo), p(r, t, lo), p(r, t, hi), p(a, t, hi))
            world(F, key, p(b, -w, lo), p(b, w, lo), p(b, w, hi), p(b, -w, hi))
            world(F, key, p(a, -w, h), p(r, -w, h), p(r, w, h), p(a, w, h))

    L, W, R = (2.95, 1.022, 0.409) if truck else (2.29, 0.877, 0.333)
    low, high = (1.278, 1.944) if truck else (0.931, 1.486)
    carbox(color, -L, L, 0.327, low - 0.092, W)
    carbox(color, -L + 0.092, L - 0.081, low - 0.12, low, W - 0.052)
    carbox("wheel", -L + 0.17, L - 0.17, 0.223, 0.362, W - 0.176)
    carbox("ink" if truck else "steel", -L - 0.053, -L + 0.062, 0.309, 0.546, W - 0.027)
    carbox("ink", -L - 0.074, -L + 0.02, 0.56, low - 0.153, W * 0.626)
    carbox("steel", L - 0.065, L + 0.041, 0.355, 0.511, W)
    for h in (1, -1):
        for a, k in [(-L - 0.082, "bay"), (L + 0.034, "lamp")]:
            tint = low - 0.31 if a < 0 else low - 0.46
            world(
                F,
                k,
                p(a, 0.66 * W * h, low - 0.117),
                p(a, 0.94 * W * h, low - 0.117),
                p(a, 0.94 * W * h, tint),
                p(a, 0.66 * W * h, tint),
            )
    for t in [-L * 0.658, L * 0.655]:
        post(F, p(t, -W, R), p(t, W, R), R, "wheel", 15)
        for j in [1, -1]:
            post(F, p(t, W * j, R), p(t, (W + 0.013) * j, R), R * 0.645, "steel", 12)
            post(F, p(t, (W + 0.014) * j, R), p(t, (W + 0.026) * j, R), R * 0.43, "slate", 11)
            post(F, p(t, (W + 0.028) * j, R), p(t, (W + 0.035) * j, R), R * 0.188, "steel", 9)
    front = -L * 0.412
    end = L * 0.364 if truck else L * 0.81
    a = front + 0.55 if truck else front + 0.87
    r = end - 0.16 if truck else end - 0.872
    carbox(color, a, r, high - 0.073, high, W * 0.773)
    for i in (-1, 1):
        B, T = (front, a) if i == -1 else (end, r)
        world(
            F,
            "glass",
            p(B, -W * 0.925, low),
            p(T, -W * 0.758, high - 0.052),
            p(T, W * 0.758, high - 0.052),
            p(B, W * 0.925, low),
        )
        world(
            F,
            "glass",
            p(front, i * W * 0.928, low),
            p(a, i * W * 0.756, high - 0.045),
            p(r, i * W * 0.756, high - 0.045),
            p(end, i * W * 0.928, low),
        )
        for a0, b0 in [(front, a), (end, r), (0.122, 0.114)]:
            post(
                F,
                p(a0, W * 0.931 * i, low),
                p(b0, W * 0.765 * i, high - 0.05),
                0.064,
                color if a0 != 0.122 else "frame",
                4,
            )
        post(
            F,
            p(front + 0.168, W * 0.902 * i, low + 0.05),
            p(front + 0.25, W * 1.187 * i, low + 0.147),
            0.104,
            "ink",
            5,
        )


def plant(F):
    # Lot lamp, fitted in 09 and 10 and reflected at the outer rear glass in 08.
    post(F, (-46.107, -10.273, -0.03), (-46.107, -10.273, 8.99), 0.118, "steel", 10, 0.085)
    box(F, -46.053, -9.91, 8.802, 0.526, 0.792, 0.479, "pipe" if "pipe" in F.mats else "ink")
    box(F, -46.06, -9.92, 8.742, 0.43, 0.614, 0.076, "ivory" if "ivory" in F.mats else "white")
    # Buildings at the ends of the access lane cast very different shadows.
    p = F.__class__(F.rig, F.mats)
    for j in [-0.01, 0.07]:
        world(
            F,
            "roof",
            (-12.73, -17.97, 4.79 + j),
            (26.42, -9.83, 4.79 + j),
            (27.95, -17.49, 6.42 + j),
            (-11.1, -25.73, 6.42 + j),
        )
    for x in [-12.53, 26.02]:
        y = 0.20783 * x - 15.221
        world(
            F,
            "cloud",
            (x, y, 0),
            (x, y, 4.765),
            (x + 1.61, y - 7.75, 6.43),
            (x + 3.22, y - 15.5, 4.765),
            (x + 3.22, y - 15.5, 0.0),
        )
    for x in [-8.12, 21.94]:
        y = 7.9648 - 0.1832458 * x
        world(
            F,
            "siding",
            (x, y, 0),
            (x, y, 3.815),
            (x + 1.41, y + 7.75, 5.1),
            (x + 2.83, y + 15.5, 3.815),
            (x + 2.83, y + 15.5, 0.0),
        )
    # Silhouettes of parked cars, a pickup and horse trailer affect the chrome.
    if not os.getenv("PARKED"):
        for k in range(3):
            vehicle(
                F,
                -6.68 - 2.73 * k,
                -11.174 - 0.586 * k,
                1.765,
                ["silver", "slate", "ink"][k],
                k == 1,
            )
        vehicle(F, 31.1, -7.254, pi * 0.544, "slate", True)
        vehicle(F, 34.15, -6.676, pi * 0.544, "silver", True)
    box(F, 38.0, -14.312, 2.02, 4.1, 10.671, 2.24, "cloud")
    box(F, 37.778, -14.312, 1.84, 3.902, 10.563, 0.233, "frame")
    for t in [-16.3, -15.35, -8.42]:
        box(F, 37.0, t, 0.282, 0.25, 0.23, 1.85, "ink")
        if t < -12:
            post(F, (36.0, t, 0.471), (39.0, t, 0.471), 0.463, "wheel", 12)
    if os.getenv("PARKED"):
        from forecourt import fleet

        fleet(F.rig, F.mats)
        return
    for j in range(15):
        vehicle(
            F,
            -48.0 + 1.91 * sin(1.3 * j),
            -24.0 + j * 3.6,
            pi * 1.121,
            ["frame", "silver", "glass", "ink", "white"][j % 5],
            j % 3 == 0,
        )
    for j in range(7):
        vehicle(
            F, -59.477, -7.84 + 4.21 * j, pi - 0.08, ["ink", "white", "slate"][j % 3], j % 4 == 2
        )
    vehicle(F, -40.77, -2.7, -1.37, "silver")
    vehicle(F, -38.27, -6.9, -1.37, "white")


def surround(rig, mats, facade):
    f = facade(rig, mats)
    warehouse(f)
    plant(f)
    f.make("Beyond the doors")
    winter(rig, mats)


def unit_vec(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True).clip(1.0e-8)


def botanical(n, p, q, r0, r1):
    # Closed around circumference, open ends within the parent limb.
    d = unit_vec(q - p)
    t = np.eye(3)[np.argmin(abs(d), axis=1)]
    a = unit_vec(np.cross(d, t))
    b = np.cross(d, a)
    k = np.arange(n) * 2 * pi / n
    u = np.cos(k)[:, None] * a[:, None] + np.sin(k)[:, None] * b[:, None]
    v = np.concatenate(
        [p[:, None] + u * r0[:, None, None], q[:, None] + u * r1[:, None, None]], axis=1
    ).reshape(-1, 3)
    j = np.arange(n)
    s = (j + 1) % n
    f = (np.c_[j, s, s + n, j + n] + (np.arange(len(p)) * 2 * n)[:, None, None]).reshape(-1, 4)
    return v, f


def oaks(rng, x, y, h, r, s):
    # Vary the split angle between an upright and a lateral branch.
    pos = np.array([[x, y, -0.14], [x, y, h * 0.101], [x - 0.093, y + 0.047, h * 0.18]])
    end = np.vstack([pos[1:], [x + 0.08, y - 0.025, h * 0.265]])
    w = np.array([1.17, 1.0, 0.95]) * r
    yield (*botanical(8, pos, end, w, w * 0.88), "bark")
    n = 8
    phi = np.arange(n) * 2.39
    slopes = rng.uniform(0.44, 1.35, n)
    slopes[0] = 0.12
    d = unit_vec(np.c_[np.cos(phi) * slopes, np.sin(phi) * slopes, np.ones(n)])
    p = pos[2] + (end[2] - pos[2]) * rng.uniform(0.13, 1.0, n)[:, None]
    w = r * rng.uniform(0.31, 0.51, n)
    L = rng.uniform(0.151, 0.245, n) * h
    for j in range(s):
        d = unit_vec(d + 0.132 * rng.normal(size=d.shape) + [0, 0, 0.034 * j])
        q = p + d * L[:, None]
        yield (
            *botanical(6 if j < 2 else 3, p, q, w, w * 0.671),
            "limb" if j == 1 else "bark" if j < 4 else "twig",
        )
        a = rng.uniform(0, 2 * pi, len(p))
        b = unit_vec(np.cross(d, rng.normal(size=d.shape)))
        spread = np.cos(a)[:, None] * b + np.sin(a)[:, None] * np.cross(d, b)
        pupil = unit_vec(d + spread * rng.uniform(0.48, 1.136, len(a))[:, None] + [0.0, 0.0, 0.049])
        upright = unit_vec(d - spread * rng.uniform(0.14, 0.32, len(a))[:, None])
        p = np.concatenate([q, q])
        d = np.concatenate([upright, pupil])
        L = np.concatenate(
            [L * rng.uniform(0.68, 0.951, len(a)), L * rng.uniform(0.502, 0.824, len(a))]
        )
        w = np.concatenate([w * 0.716, w * 0.54])


def firs(rng, x, y, h, r, high):
    p0 = np.array([[x, y, -0.04]])
    yield (
        *botanical(8, p0, p0 + [0.013, -0.024, h], np.array([0.061 * h * 0.42]), np.array([0.039])),
        "bark",
    )
    n = 170 if high else 68
    z = np.linspace(0.14, 1, n)
    u = np.arange(n) * 2.3999632297
    A = np.c_[np.cos(u), np.sin(u), np.zeros(n)]
    T = np.c_[-np.sin(u), np.cos(u), np.zeros(n)]
    radius = r * (1.0 - z * 0.95) ** 0.664 * rng.uniform(0.7, 1.23, n)
    points = np.array([x, y, 0]) + np.c_[0 * z, 0 * z, h * z]
    for k in range(4):
        cols = 14 if high else 7
        t = np.linspace(0.01, 1.0, cols)
        span = radius[:, None] * t[None, :]
        d = points[:, None, :] + span[..., None] * A[:, None, :]
        d[:, :, 2] += h * (
            0.048 * t**4
            - 0.115 * t[None, :] * (1.0 - z[:, None])
            + 0.011 * rng.normal(size=span.shape)
        )
        # Broad random fans about the bough with broken ends and additional needles
        angle = (0.23 + k * 0.8) + rng.uniform(-0.276, 0.274, n)
        side = np.cos(angle)[:, None] * T + np.sin(angle)[:, None] * [0, 0, 1]
        half = (0.433 - 0.328 * t) * rng.uniform(0.43, 1.211, span.shape) * radius[:, None]
        half *= rng.uniform(0.25, 0.6, n)[:, None]
        a = d + side[:, None] * half[..., None] + rng.normal(0.0, 0.044, (*span.shape, 3))
        c = d - side[:, None] * half[..., None] + rng.normal(0.0, 0.05, (*span.shape, 3))
        v = np.concatenate([a, c], axis=1).reshape(-1, 3)
        j = np.arange(cols - 1)
        f = np.c_[j, j + 1, j + cols + 1, j + cols]
        f = (f[None] + 2 * cols * np.arange(n)[:, None, None]).reshape(-1, 4)
        yield (v, f, ["branch", "pine", "leaf", "pine2"][k])


def drift(rng, x, y, h, l, w, a):
    t = np.linspace(-1.0, 1.0, max(int(l * 4), 20))
    r = np.linspace(-1.0, 1.0, 18)
    t, r = np.meshgrid(t, r)
    n = rng.normal(0.0, 0.094, t.shape)
    noise = rng.normal(0.0, 0.045, t.shape)
    d = t * l * 0.5 + noise
    e = r * w * 0.5 + noise
    v = np.stack(
        (
            x + cos(a) * d - sin(a) * e,
            y + sin(a) * d + cos(a) * e,
            -0.097
            + h
            * (
                np.maximum(0.0, 1.0 - abs(t) ** 4) * np.maximum(0.0, 1.0 - abs(r) ** 1.3)
                + n
                + 0.08 * np.cos(37 * t)
            ),
        ),
        -1,
    )
    j = np.arange(t.size).reshape(t.shape)[:-1, :-1].ravel()
    return v.reshape(-1, 3), np.c_[j, j + 1, j + 1 + t.shape[1], j + t.shape[1]], "snow"


def winter(rig, mats):
    rng = np.random.default_rng(3026)
    verts = []
    faces = []
    ids = []
    n = 0

    def emit(v, f, k):
        nonlocal n
        verts.append(v.astype("f"))
        faces.append((f + n).astype("i"))
        ids.append(np.full(len(f), list(mats).index(k), "i"))
        n += len(v)

    for x, y, h, r, level in [
        (-19.7, 6.78, 10.97, 0.488, 9),
        (-24.15, -12.39, 11.2, 0.46, 9),
        (-41.78, -5.3, 8.6, 0.226, 7),
        (-47.0, -10.48, 9.2, 0.181, 7),
        (-40.8, 1.63, 8.9, 0.22, 7),
        (-51.5, 6.39, 7.71, 0.223, 7),
        (-39.0, 13.29, 7.61, 0.238, 7),
        (-10.0, 18.3, 8.9, 0.265, 7),
        (-56.0, -18.4, 7.26, 0.227, 7),
        (-38.0, -16.2, 7.6, 0.211, 7),
    ]:
        for z in oaks(rng, x, y, h, r, level):
            emit(*z)
    for x, y, h, r in [
        (-15.88, 10.89, 10.94, 2.99),
        (-12.79, 11.61, 8.69, 2.5),
        (-16.28, -16.72, 9.3, 3.3),
        (-17.29, -11.43, 10.5, 2.76),
        (-27.0, -9.91, 8.6, 2.011),
        (-25.7, -13.83, 9.24, 2.17),
        (-13.1, -17.72, 6.41, 1.21),
        (-33.1, -7.72, 7.85, 2.27),
        (-21.0, -11.73, 7.82, 1.92),
        (-34.0, 19.73, 7.72, 2.28),
        (-11.7, 8.02, 1.41, 1.61),
        (-30.0, 4.9, 1.5, 2.33),
        (-33.1, 4.73, 1.34, 2.22),
    ]:
        for z in firs(rng, x, y, h, r, abs(x) < 25.0):
            emit(*z)
    for i in range(21):
        for z in firs(
            rng,
            rng.uniform(57.0, 67.0),
            -20.0 + i * 1.04,
            rng.uniform(4.48, 7.176),
            rng.uniform(0.97, 1.67),
            False,
        ):
            emit(*z)
    for z in [
        (-13.76, 5.48, 0.559, 9.12, 2.77, 0.99),
        (-13.684, 7.27, 0.247, 8.0, 4.91, 0.39),
        (-17.1, 3.86, 0.482, 7.056, 2.81, 1.973),
        (-22.0, -12.4, 0.726, 12.96, 4.58, 1.07),
        (-17.0, -14.0, 0.27, 13.0, 3.56, -0.38),
        (-12.3, 11.7, 0.794, 10.0, 4.0, 0.68),
        (-28.0, 17.0, 0.957, 10.0, 4.51, 0.569),
        (-41.6, -4.11, 0.567, 32.0, 4.0, 1.537),
        (42.0, -9.0, 0.534, 23.0, 3.42, -0.105),
    ]:
        emit(*drift(rng, *z))
    v = np.vstack(verts)
    f = np.vstack(faces)
    c = b.data.meshes.new("Winter shadows")
    c.vertices.add(len(v))
    c.vertices.foreach_set("co", v.ravel())
    c.loops.add(f.size)
    c.loops.foreach_set("vertex_index", f.ravel())
    c.polygons.add(len(f))
    c.polygons.foreach_set("loop_start", np.arange(len(f), dtype="i") * 4)
    for k in mats:
        c.materials.append(mats[k])
    c.polygons.foreach_set("material_index", np.concatenate(ids))
    c.update()
    o = new("Bare maples, pines and snow banks", c, rig)
    o.visible_camera = mats["siding"].get("show", True)
