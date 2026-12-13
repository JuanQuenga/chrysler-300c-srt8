"""Winter light blockers. Tapered branching and conifer sprays occupy their
own positions in space so the same objects cast shadows, transmit and reflect.
Distances are in metres in the surveyed lot. All geometry is procedural.
"""

from environs import botanical, unit_vec, box, post
import numpy as np
from math import sin, cos, pi
import bpy as b
from daylight import new


def unit(v):
    return unit_vec(v)


def tape(points):
    n, m = points.shape[:2]
    j = np.arange(m - 1)
    k = np.c_[2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2]
    return points.reshape(-1, 3), (k[None, :, :] + np.arange(n)[:, None, None] * 2 * m).reshape(
        -1, 4
    )


def sides(d, a):
    p = unit(np.cross(d, np.eye(3)[np.argmin(abs(d), 1)]))
    return np.cos(a)[:, None] * p + np.sin(a)[:, None] * np.cross(d, p)


def stem(rng, x, y, z, h, r, sway=(0.0, 0.0), size=18, levels=19):
    # Continuous trunk and broad, irregular root flare
    u = np.linspace(0.0, 1.0, levels)
    j = (np.arange(size) / size + 0.018 * np.sin(u[:, None] * 10.0)) * 2 * pi
    p = np.array([x, y, z])
    t = np.c_[x + u * sway[0], y + u * sway[1], z + h * u]
    t[:, :2] += sin(0.31 * x) * 0.032 * np.sin(4.0 * u[:, None]) + rng.normal(
        0.0, 0.007, (levels, 2)
    )
    profile = r * (1.0 - u**0.92 * 0.962) * (1.0 + 0.385 * np.exp(-u * 57.0))
    profile = profile[:, None] * (
        1.0
        + 0.051 * np.cos(7.0 * j)
        + 0.043 * np.cos(4.0 * j - 0.9)
        + 0.025 * rng.normal(size=j.shape)
    )
    v = np.stack([np.cos(j), np.sin(j), j * 0], -1) * profile[:, :, None] + t[:, None, :]
    k = np.arange(size)
    l = (k + 1) % size
    f = np.c_[k, l, l + size, k + size]
    f = f[None, :, :] + size * np.arange(levels - 1)[:, None, None]
    yield v.reshape(-1, 3), f.reshape(-1, 4), "bark"


def elongate(p, q, a, b, extend=0.132):
    v = unit(q - p)
    return (p - v * (extend * a)[:, None], q + v * (extend * b)[:, None])


def ash(rng, x, y, z, h, r, level=4, open=1.0, sway=(0.0, 0.0)):
    # Upright primary forks with shorter renewal shoots around each joint.
    # The sunlit trees on the street and parking verge have very different habits.
    base = np.array([x, y, z])
    p0 = base.copy()
    start = 0.169 * h
    a0 = r * 1.03
    z0 = z - 0.22
    trunk = []
    for j, portion in enumerate(
        [0.0, 0.013, 0.039, 0.067, 0.098, 0.14, 0.184, 0.245, 0.30, 0.372, 0.46, 0.556]
    ):
        u = h * portion
        p = base + np.array([sway[0] * portion, sway[1] * portion, u - 0.217])
        p[:2] += np.array([0.033 * sin(j * 0.65), 0.026 * cos(j * 0.82)]) * h / 10.0
        a = r * np.interp(
            portion,
            [0, 0.018, 0.095, 0.18, 0.246, 0.3, 0.46, 0.56],
            [1.58, 1.17, 1.0, 0.948, 0.826, 0.675, 0.315, 0.107],
        )
        if j:
            trunk.append((*p0, *p, a0, a))
        p0 = p
        a0 = a
    t = np.array(trunk)
    p, q, a, c = t[:, :3], t[:, 3:6], t[:, 6], t[:, 7]
    v, w = elongate(p, q, a, c, 0.147)
    yield (*botanical(16, v, w, a, c), "bark")
    # Position the branch crotches within the taper so that joins nest.
    limbs = 13 if level >= 4 else 10
    s = (np.arange(limbs) + rng.random(limbs) * 0.72) / limbs
    low = 0.179 if open < 0.93 else 0.156
    high = 0.504
    angle = rng.random() * pi * 2 + np.arange(limbs) * 2.399967
    h0 = np.interp(s, [0.0, 1.0], [low, high])
    hp = z + h0 * h - 0.217
    p = np.c_[np.interp(hp, q[:, 2], q[:, 0]), np.interp(hp, q[:, 2], q[:, 1]), hp]
    d0 = np.cos(angle)
    d1 = np.sin(angle)
    theta = rng.uniform(0.349, 1.13, len(angle)) * open
    d = unit(np.c_[d0, d1, np.tan(theta)])
    stretch = rng.uniform(0.83, 1.15, len(angle))
    a = np.interp(hp, q[:, 2], q[:, 2] * 0 + t[:, 7]) * rng.uniform(0.373, 0.575, len(p))
    # Upper forks continue the leader and taper out a little above the main crown.
    d[-1] = unit(np.array([0.13, 0.085, 1.0]))
    L = (0.15 - 0.093 * s) * stretch * h
    L[-1] = 0.142 * h
    a[-1] = r * 0.157
    # At each level, two connected segments turn gradually upward.
    # Most secondary stems follow the preceding fork. Size decreases toward the tips.
    for j in range(6 + level):
        n = len(p)
        wobble = rng.normal(0.0, 0.077 + j * 0.007, (n, 3))
        drift = np.array([0.005, 0.0, 0.04 if j < 2 else 0.119])
        bend = unit(d + wobble + drift)
        mid = p + 0.46 * L[:, None] * d
        q = mid + 0.55 * L[:, None] * bend
        width = np.maximum(a * (0.617 if j < 3 else 0.733), 0.00443 if level >= 4 else 0.00715)
        q0, q1 = elongate(p, mid, a, 0.781 * a, 0.421)
        q2, q3 = elongate(mid, q, 0.78 * a, width, 0.431)
        nr = 8 if j < 3 else 6 if j < 5 else 3
        key = ("limb", "bark", "limb", "bark", "twig", "bark")[min(j, 5)]
        yield (
            *botanical(
                nr, np.r_[q0, q2], np.r_[q1, q3], np.r_[a, a * 0.789], np.r_[a * 0.81, width]
            ),
            key if j < 6 else "twig",
        )
        if j == level + 5:
            break
        # Continue older wood. Offset branches and occasional forks use the local radial frame.
        rad = sides(bend, rng.uniform(0.0, 2 * pi, n))
        side = unit(bend + rad * rng.uniform(0.49, 1.37, n)[:, None] + [0.0, 0.0, 0.08])
        right = unit(
            bend - rad * rng.uniform(0.027, 0.477, n)[:, None] + rng.normal(0.0, 0.045, (n, 3))
        )
        choose = rng.uniform(size=n) < (0.95 if j < 3 else 0.84)
        split = rng.uniform(size=n) < (0.594 if j < 4 and level >= 4 else 0.087 if j < 6 else 0.015)
        pos = np.r_[q, (mid + (q - mid) * rng.uniform(0.36, 1.0, n)[:, None])[choose], mid[split]]
        d = np.r_[right, side[choose], unit(bend - rad * 0.969 + [0.0, 0.0, 0.13])[split]]
        scale = 0.958 if j == 0 else 0.841 if j <= 2 else 0.829 if j < 5 else 0.758
        l = L * rng.uniform(scale * 0.78, scale * 1.158, n)
        L = np.r_[l, l[choose] * rng.uniform(0.664, 1.174, np.sum(choose)), l[split] * 0.781]
        p = pos
        a = np.maximum(
            0.0037 if level >= 4 else 0.00589,
            np.r_[width, 0.767 * width[choose], 0.591 * width[split]],
        )


def spruce(rng, x, y, z, h, r, quality=1, tilt=(0.0, 0.0), bottom=0.148):
    # Nodal groups of primary branches, paired lateral boughs and short terminal sprays.
    yield from stem(rng, x, y, z - 0.16, h + 0.16, h * 0.0179, tilt, 14, 24)
    courses = 29 if quality == 2 else 21 if quality else 15
    u = np.repeat(np.linspace(bottom, 1.0, courses), 7 if quality == 2 else 6)
    count = len(u)
    k = np.arange(count)
    u = u + rng.normal(0.0, 0.012, count)
    ai = k * 2.39997 + rng.uniform(-0.112, 0.112, count)
    center = np.c_[x + tilt[0] * u, y + tilt[1] * u, z + h * u]
    A = np.c_[np.cos(ai), np.sin(ai), u * 0.0]
    T = np.c_[-np.sin(ai), np.cos(ai), u * 0.0]
    R = r * rng.uniform(0.718, 1.154, count) * np.maximum(0.009, 1.093 - 1.089 * u) ** 0.563
    t = np.linspace(0.0, 1.0, 8 if quality > 0 else 5)
    shift = rng.normal(0.0, 0.043, count)
    delta = rng.uniform(0.24, 0.48, count) * (1.15 - u)

    def at(t):
        s = R[:, None] * t
        q = center[:, None] + s[:, :, None] * (
            A[:, None, :] + T[:, None, :] * (np.square(t) * shift[:, None])[:, :, None]
        )
        q[:, :, 2] += s * (-delta[:, None] + 0.185 * t**3 + 0.018)
        return q

    branch = at(t)
    a = branch[:, :-1].reshape(-1, 3)
    c = branch[:, 1:].reshape(-1, 3)
    w = ((1.09 - t[None]) ** 0.941) * R[:, None] * 0.0132
    yield (*botanical(4, a, c, w[:, :-1].ravel(), w[:, 1:].ravel()), "limb")
    # A dark centre between the sprays only reaches part of the way to the tips.
    for j in range(2):
        t0 = np.linspace(0.02, 1.0, 13 if quality else 8)
        q = at(t0)
        dirs = (T if j == 0 else np.broadcast_to([0.0, 0.0, 1.0], T.shape))[:, None, :]
        tip = np.sqrt(1.0 - t0) * (0.099 if quality else 0.228)
        width = R[:, None, None] * tip[None, :, None] * dirs
        left = q + width * rng.uniform(0.48, 1.5, (count, len(t0), 1))
        right = q - width * rng.uniform(0.48, 1.5, (count, len(t0), 1))
        left[:, :, 2] += rng.normal(0.0, 0.025, q.shape[:2])
        right[:, :, 2] += rng.normal(0.0, 0.025, q.shape[:2])
        yield (*tape(np.stack([left, right], 2)), "branch" if j == 0 else "pine")
    # Short folded, curved sprays end independently. Their openings admit flecks of daylight.
    if quality > 0:
        n = 14 if quality == 2 else 9
        for j in range(4):
            axis = np.linspace(0.034, 0.983, n)[None, :] + rng.normal(0.0, 0.018, (count, n))
            start = at(axis)
            pivot = rng.uniform(-0.42, 0.35, (count, n)) + 0.8 * (j >= 2)
            sgn = 1.0 if j % 2 == 1 else -1.0
            rad = (
                sgn * T[:, None, :] * np.cos(pivot)[:, :, None]
                + [0.0, 0.0, 1.0] * np.sin(pivot)[:, :, None]
            )
            d = unit(rad + (0.337 + 0.427 * axis)[:, :, None] * A[:, None, :])
            L = rng.uniform(0.758, 1.354, (count, n)) * R[:, None] * (0.102 + 0.214 * (1.0 - axis))
            m = 7 if quality == 2 else 5
            t = np.linspace(0.0, 1.0, m)
            knots = start[:, :, None, :] + d[:, :, None, :] * (t * L[..., None])[..., None]
            knots[:, :, :, 2] += L[:, :, None] * (
                0.29 * t**2 - 0.227 * t + 0.042 * rng.normal(size=(count, n, m))
            )
            cross = unit(np.cross(d, rad + [0.0, 0.0, 0.326]))
            across = unit(unit(np.cross(cross, d)) + cross * rng.normal(0.0, 0.48, (count, n, 1)))
            w = rng.uniform(0.041, 0.231, (count, n, m)) * (1.15 - t) ** 0.647 * L[:, :, None]
            # Jagged outer boundaries suggest tufts even below a single camera pixel.
            left = knots + across[:, :, None, :] * w[:, :, :, None]
            right = knots - across[:, :, None, :] * w[:, :, :, None] * rng.uniform(
                0.462, 1.343, (count, n, m, 1)
            )
            leaves = np.stack([left, right], 3).reshape(-1, m, 2, 3)
            yield (*tape(leaves), ["leaf", "pine2", "needle", "pine"][j])


def drift(rng, x, y, h, l, w, a, grade=0.0):
    t, r = np.meshgrid(
        np.linspace(-1.0, 1.0, max(int(l * 10.0), 28)), np.linspace(-1.0, 1.0, max(int(w * 10), 25))
    )
    import cv2

    def waves(k):
        return cv2.resize(
            rng.normal(size=(max(2, int(w * k)), max(2, int(l * k)))),
            t.shape[::-1],
            interpolation=cv2.INTER_CUBIC,
        )

    n = 0.037 * waves(1.51) + 0.034 * waves(3.55) + 0.031 * waves(7.5)
    d = t * l * 0.5 + waves(1.41) * 0.067
    e = r * w * 0.5 + waves(2.61) * 0.086
    flake = np.maximum(0.0, 1.0 - abs(r) ** 1.353 - 0.31 * abs(t) ** 4)
    z = (
        grade
        - 0.059
        + h
        * (
            np.maximum(0.0, 1.0 - abs(t) ** 5) * (flake**1.633 + 0.137 * waves(0.77))
            + 0.082 * waves(0.46)
            + n
            + 0.032 * np.cos(37 * t)
        )
    )
    z -= 0.74 * (abs(t) ** 34 + abs(r) ** 34)
    v = np.stack((x + cos(a) * d - sin(a) * e, y + sin(a) * d + cos(a) * e, z), -1)
    j = np.arange(t.size).reshape(t.shape)[:-1, :-1].ravel()
    yield v.reshape(-1, 3), np.c_[j, j + 1, j + 1 + t.shape[1], j + t.shape[1]], "snow"


def emit(rig, mats, group, generator, tips=False):
    vs = []
    fs = []
    ids = []
    n = 0
    for v, f, key in generator:
        vs.append(v.astype("f"))
        fs.append((f + n).astype("i"))
        ids.append(np.full(len(f), list(mats).index(key), "i"))
        n += len(v)
    v = np.vstack(vs)
    f = np.vstack(fs)
    c = b.data.meshes.new(group)
    c.vertices.add(len(v))
    c.vertices.foreach_set("co", v.ravel())
    c.loops.add(f.size)
    c.loops.foreach_set("vertex_index", f.ravel())
    c.polygons.add(len(f))
    c.polygons.foreach_set("loop_start", np.arange(len(f), dtype="i") * 4)
    for k in mats:
        c.materials.append(mats[k])
    c.polygons.foreach_set("material_index", np.concatenate(ids))
    if tips:
        c.polygons.foreach_set("use_smooth", np.ones(len(f), dtype="?"))
    c.update()
    o = new(group, c, rig)
    o.visible_camera = mats["siding"].get("show", True)


def grove(rng):
    a = [
        (-19.17, 6.60, 0.14, 10.225, 0.309, 4, 0.927, (0.38, -0.39)),
        (-21.21, -11.128, 0.53, 8.506, 0.327, 4, 0.808, (-0.173, 0.136)),
        (-38.35, 5.96, 0.15, 7.246, 0.279, 3, 0.917, (-0.115, -0.331)),
        (-49.0, -17.41, 0.25, 8.432, 0.216, 2, 0.93),
        (-54.0, -10.48, 0.21, 6.14, 0.144, 2, 1.23),
        (-42.8, 1.63, 0.06, 6.92, 0.21, 2, 1.35),
        (-51.5, 6.39, 0.12, 7.71, 0.19, 1, 1.3),
        (-39.0, 13.29, 0.04, 7.61, 0.238, 1),
        (-10.0, 18.3, 0.03, 8.9, 0.265, 2),
        (-56.0, -18.4, 0.28, 7.26, 0.187, 1),
        (-38.0, -16.2, 0.2, 7.6, 0.211, 1),
        (-60.0, -6.77, 0.23, 8.4, 0.196, 2, 1.17),
        (-61.3, 1.05, 0.27, 7.67, 0.179, 2, 1.18),
        (-55.54, 4.33, 0.14, 6.76, 0.167, 2, 1.28),
        (-31.7, -9.87, 0.19, 6.51, 0.171, 3, 0.87),
        (-39.44, -10.44, 0.16, 6.87, 0.137, 2, 0.87),
        (-46.3, -6.3, 0.145, 5.25, 0.123, 1),
        (-26.6, 2.1, 0.23, 2.54, 0.054, 1, 0.64),
        (-6.7, 17.46, 0.27, 8.1, 0.238, 1),
        (-3.19, 17.453, 0.15, 7.72, 0.21, 2),
        (1.24, 14.6, 0.15, 6.81, 0.173, 1),
    ]
    for i, v in enumerate(a):
        center = np.array(v[:3])
        mul = np.array([1.062, 1.34 if i != 1 else 1.388, 0.895 if i == 1 else 1.0])
        for p, f, k in ash(rng, *v):
            w = np.clip((p[:, 2] - 2.23) / 1.914, 0.0, 1.0)[:, None]
            yield (p - center) * (1.0 + w * (mul - 1.0)) + center, f, k


def conifers(rng):
    a = [
        (-13.18, 9.53, 0.164, 9.04, 2.567, 2, (-0.32, 0.042), 0.237),
        (-17.067, -12.66, 0.59, 9.58, 2.754, 2, (0.703, 0.832), 0.209),
        (-17.679, -15.61, 0.502, 10.336, 2.861, 2, (0.28, 0.114), 0.204),
        (-16.18, -20.47, 0.42, 7.365, 1.221, 1, (0.0, 0.04), 0.032),
        (-43.9, -21.712, 0.142, 7.182, 2.287, 1),
        (-46.9, -17.4, 0.132, 7.942, 2.348, 1),
        (-61.0, -20.01, 0.23, 7.41, 2.212, 0),
        (-62.0, -24.12, 0.28, 9.4, 1.96, 0),
        (-63.44, -18.02, 0.18, 7.25, 2.26, 0),
        (-34.0, 19.73, 0.18, 7.72, 2.282, 0),
        (-11.7, 8.02, 0.13, 1.51, 1.74, 1),
        (-16.7, 12.3, 0.153, 1.42, 1.53, 0),
    ]
    for v in a:
        yield from spruce(rng, *v)
    for j in range(11):
        yield from spruce(
            rng,
            -31.4 + sin(j * 2.32) * 0.812,
            2.9 + j * 0.564,
            0.178,
            rng.uniform(1.14, 1.547),
            rng.uniform(1.057, 1.245),
            0,
        )
    for i in range(21):
        yield from spruce(
            rng,
            rng.uniform(57.0, 67.0),
            -17.0 + i * 1.33,
            -0.04,
            rng.uniform(5.168, 9.176),
            rng.uniform(1.451, 2.69),
            0,
        )


def banks(rng):
    for z in [
        (-16.12, 6.66, 0.292, 15.4, 3.96, 0.873, 0.137),
        (-13.1, 7.288, 0.223, 8.0, 4.41, 0.39, 0.115),
        (-18.9, 4.566, 0.331, 7.57, 1.31, 1.692, 0.096),
        (-22.0, -11.4, 0.282, 15.428, 5.28, 1.604, 0.606),
        (-16.54, -13.962, 0.28, 12.896, 3.697, 0.085, 0.614),
        (-17.31, -12.33, 0.446, 5.46, 2.87, 1.1, 0.626),
        (-12.599, 10.3, 0.437, 7.544, 4.0, 0.882, 0.203),
        (-28.0, 17.0, 0.781, 10.71, 4.272, 0.532, 0.22),
        (-41.6, -4.11, 0.66, 32.0, 4.0, 1.537, 0.081),
        (42.0, -9.0, 0.534, 23.0, 3.42, -0.105, 0.127),
        (-35.0, 1.514, 0.341, 12.3, 9.0, 1.309, 0.136),
        (-45.8, -13.0, 0.285, 16.6, 6.908, 0.15, 0.437),
        (-46.0, 5.0, 0.708, 27.3, 2.83, 1.73, 0.105),
        (-42.1, 7.1, 0.321, 17.55, 8.9, 0.188, 0.061),
    ]:
        yield from drift(rng, *z)


def winter(rig, mats):
    rng = np.random.default_rng(2195)
    emit(rig, mats, "Light breaks • bare branches", grove(rng), True)
    emit(rig, mats, "Light breaks • evergreens", conifers(rng), True)
    emit(rig, mats, "Ploughed snow", banks(rng), True)


def check():
    for k in [grove, conifers, banks]:
        rng = np.random.default_rng(2195)
        count = 0
        for v, f, tag in k(rng):
            assert np.isfinite(v).all()
            count += len(f)
        print(k.__name__, count)


if __name__ == "__main__":
    check()
