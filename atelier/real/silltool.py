"""Joint at the lower door skins, the raised cladding lip and the undercut.
Use the same 3D arch edge for the lip, the rocker shell and the wheel house.
"""

from sides import *
from strakes import step as stepRail


def mold(x, label, default):
    return np.full_like(x, float(os.getenv(label, default)), dtype="d")


def seal_height(x):
    return (
        (3.88 + 1.16 * step(1860.0, 2890.0, x)) * step(1314.0, 1492.0, x) * step(3470.0, 3355.0, x)
    )


def top_edge(x):
    return sillZ(x) + seal_height(x)


def face(x):
    z = top_edge(x)
    base = side(x, z)
    on = step(1308.0, 1441.0, x) * step(3477.0, 3374.0, x)
    y0 = 0.58 * stepRail(x)[:, 1] + 0.42 * (yBroad(x) - 40.7)
    y = linear(base[:, 1], y0 + mold(x, "SILL_BREADTH", 7.02), on)
    return z, base, y


def make(x, a, b, joint):
    z, v, y = face(x)
    # Separate the door edge from the leading corner by a dark, rounded gutter.
    seam = [
        v,
        v - 0.63 * Y - 0.44 * Z,
        v - 1.46 * Y - 0.83 * Z,
        v - 4.48 * Y - 1.82 * Z,
        v - 4.61 * Y - 3.76 * Z,
    ]

    def node(w, h):
        return xyz(x, y + w, z + h)

    end = step(1475.0, 1325.0, x) + step(3285.0, 3465.0, x)
    bottom = floor(x) + end * 3.6 - (8.13 + 2.27 * step(2850.0, 3331.0, x)) * (1.0 - end)
    drop = z - bottom
    # Fair the small turned edge, the flatter visible section and the
    # undercut in one rail. The shadowed face becomes almost horizontal.
    ys = [
        (-6.27, 4.01),
        (-3.35, 4.15),
        (-1.96, 4.29),
        (-1.13, 4.52),
        (-0.49, 4.93),
        (-0.15, 5.41),
        (-0.023, 5.845),
        (-0.012, 6.224),
        (-0.14, 6.87),
        (-0.48, 7.74),
        (-0.95, 8.82),
    ]
    curve = [node(w, -h) for w, h in ys]
    length = drop - 8.82
    D = mold(x, "SILL_TURN", 0.74)
    # Increasing roll-under through the sill, approximated as a circular
    # sweep in side elevation plus a short lower radius.
    slope = mold(x, "SILL_ANGLE", 0.533)
    accel = mold(x, "SILL_CURVE", 0.262)
    for t in [
        0.034,
        0.081,
        0.14,
        0.23,
        0.34,
        0.45,
        0.56,
        0.67,
        0.77,
        0.86,
        0.926,
        0.960,
        0.982,
        0.996,
        1.0,
    ]:
        run = length * (slope * t + accel * t * t) + D * (
            7.46 * step(0.78, 1.14, t) + 5.9 * (1.0 - sqrt(1.0 - step(0.92, 1.0, t) ** 2))
        )
        curve.append(node(-0.95 - run, -8.82 - t * length))
    Q = np.stack([seam[-1], mix(seam[-1], curve[0], 0.51), *curve], 1)
    # Individually close the front and rear cap to the surveyed tyre cutout.
    for j, proj, t in [(0, arches[0], a), (-1, arches[1], b)]:
        d = np.abs(x - x[j])
        grid = ls(164, 1.0 if j == 0 else 0.0, t)
        edge = proj.curve(grid)
        target = edge[0, 2] + (Q[j, :, 2] - bottom[j]) * (z[j] - edge[0, 2]) / drop[j]
        rim = proj.curve(np.interp(target, edge[:, 2], grid))
        rim[0] = Q[j, 0]
        # The raised lip carries farther through the cap than the undercut.
        e = step(163.0 if j == 0 else 141.0, 0.0, d)
        u = step(104.0, 0.0, d)
        w = linear(e[:, None], u[:, None], step(24.0, 56.0, z[j] - Q[j, :, 2])[None, :])
        Q += w[:, :, None] * (rim - Q[j])[None]
    # Curved seam cut from the end-cap to the rocker.
    d = x - joint
    weight = step(155.0, 12.0, abs(d))
    Q[:, :, 0] += col(weight) * (
        -0.43 + 0.074 * (col(z) - Q[:, :, 2]) + 0.057 * (col(y) - Q[:, :, 1])
    )
    cut = 1.07 * step(3.0, 1.37, abs(d)) + 1.68 * step(1.57, 1.03, abs(d))
    Q -= np.array([0.0, 0.879, 0.421]) * cut[:, None, None]
    return np.stack(seam, 1), Q


def end_press(v):
    x, y, z = split(v)
    d = sillZ(x) - z
    e = step(1400.0, 1308.0, x) * step(1180.0, 1285.0, x) + step(3379.0, 3471.0, x) * step(
        3600.0, 3487.0, x
    )
    e *= step(591.0, 813.0, abs(y))
    roll = step(-0.44, 0.101, d / 74.0)
    taper = step(-0.12, 1.124, d / 74.0)
    squeeze = step(0.55, 1.13, d / 74.0)
    return v + xyz(
        0.0, -np.sign(y) * e * (1.74 * roll + 21.1 * taper), e * (4.35 * roll + 3.25 * squeeze)
    )


def caps(items):
    # Local flange press at the bottom of the two wheel openings.
    # Use the same transformation on each edge and the exposed liner.
    # Transport the shading normals using the inverse transpose.
    for part in items:
        v = part.v
        x, y, z = split(v)
        mask = (
            (((x > 1180.0) & (x < 1400.0)) | ((x > 3379.0) & (x < 3600.0)))
            & (z < 324.0)
            & (abs(y) > 591.0)
        )
        if not mask.any():
            continue
        q = v[mask].astype("d")
        a, b, c = [(end_press(q + 0.047 * e) - end_press(q - 0.047 * e)) / 0.094 for e in [X, Y, Z]]
        assert min(dot(a, cross(b, c))) > 0.612
        n = part.n[mask]
        part.n[mask] = unit(
            n[:, 0:1] * cross(b, c) + n[:, 1:2] * cross(c, a) + n[:, 2:3] * cross(a, b)
        )
        v[mask] = end_press(q)
