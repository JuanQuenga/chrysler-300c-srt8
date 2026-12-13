"""Front wing from the headlamp to the A-post. The top of the cut is a broad
flare over a narrow sheared lip. Side shape and the bumper share an exact boundary."""

from fair import *
from sides import arches, nominal, corner, cheek, top, crown, frontFloor, FR

A0 = arches[0]


def arch_tangent(q, tan):
    # A shallow return which gets steeper towards the top of the wheel.
    dx, dz = split(tan)
    return (
        -0.061 * dz
        + dx * (0.025 - 0.143 * step(527.0, 760.0, q[..., 2]))
        - step(724, 476, q[..., 0]) * (0.043 + 0.159 * step(658.0, 230.0, q[..., 2]))
    )


def arch_width(q, tan):
    return 31.75 + 2.06 * step(510, 760, q[..., 2])


def ledge(q, tan, d):
    a = arch_tangent(q, tan)
    d0 = arch_width(q, tan)
    return q[..., 1] + a * d + 1.18 * (1 - np.exp(-d.clip(0) / 1.37)) - 0.00042 * d * d


def arch_ribs(s):
    # Wings are pressed in two overlapping draws. In an arch-normal section
    # the second arris from the lip rounds off below the flatter door swage.
    ts = ls(257)
    a = A0.curve(ts)
    v = unit(A0.curve(ts, 1)[:, [0, 2]])
    dx, dz = split(v)
    # Profile radii derived from the apparent thickness in the photographs.
    K = np.array(
        [
            #  t   fall in 75 mm  start slope  end slope
            [0.0, 34.0, 0.39, 0.483],
            [0.10, 37.0, 0.45, 0.53],
            [0.19, 42.2, 0.51, 0.61],
            [0.25, 46.6, 0.55, 0.695],
            [0.295, 46.56, 0.628, 0.755],
            [0.33, 50.8, 0.59, 0.884],
            [0.36, 57.0, 0.51, 1.115],
            [0.40, 61.1, 0.411, 1.427],
            [0.45, 62.9, 0.369, 1.768],
            [0.49, 61.8, 0.353, 1.81],
            [0.53, 57.2, 0.34, 1.678],
            [0.57, 50.4, 0.321, 1.26],
            [0.604, 43.7, 0.307, 0.932],
            [0.633, 37.4, 0.273, 0.658],
            [0.68, 26.7, 0.232, 0.386],
            [0.716, 19.6, 0.181, 0.246],
            [0.754, 12.8, 0.166, 0.172],
            [0.805, 6.4, 0.115, 0.066],
            [0.88, 4.3, 0.065, 0.038],
            [1, 2.0, 0.038, 0.023],
        ]
    )
    q = CubicSpline(K[:, 0], K[:, 1:], bc_type="natural")(ts)
    fall, m0, m1 = split(q)
    flat = arch_width(a, v)
    y0 = ledge(a, v, flat)
    reach = fn(
        [
            [0, 112],
            [0.2, 109],
            [0.286, 102.9],
            [0.352, 102.8],
            [0.39, 105.3],
            [0.432, 109.5],
            [0.49, 113.7],
            [0.538, 114.2],
            [0.597, 110.4],
            [0.656, 107.1],
            [0.776, 101.0],
            [1.0, 109.0],
        ]
    )(ts)
    span = reach - flat
    for l, rate, weight in [
        (0.0, 0.851, 32.2),
        (0.10, 0.99, 12.0),
        (0.79, 1.0, 18.0),
        (0.971, 1.0, 36.0),
        (1.029, 0.913, 14.0),
    ]:
        d = flat + l * span
        x, z = split(A0.at(ts, d))
        k = step(0.22, 0.285, ts) * step(0.795, 0.721, ts)
        slope = (
            fall / np.maximum(1.0, span) * 6.0 * l * (1 - l)
            + m0 * (1.0 - 4 * l + 3 * l * l)
            + m1 * l * (3 * l - 2.0)
        )
        if l == 0:
            slope *= 0.694
        s.slope(x, z, -dz, dx, -slope * rate, k * weight, "flare section")
    k = step(0.27, 0.376, ts) * step(0.701, 0.577, ts)
    for off, amp, w in [
        (-10.0, 0.934, 24.0),
        (-3.0, 1.025, 38.0),
        (2.0, 1.0, 43.0),
        (13.0, 0.712, 31.0),
    ]:
        d = reach + off
        x, z = split(A0.at(ts, d))
        weight = step(0.296, 0.385, ts) * step(0.682, 0.575, ts)
        s.slope(x, z, -dz, dx, -m1 * amp, weight * w, "rolled shoulder")
    for D, w in [
        (3.0, 16.0),
        (18.0, 8.0),
        (31.6, 21.0),
        (35.7, 9.0),
        (40.0, 4.1),
        (48.0, 2.4),
        (61.0, 1.66),
        (76.0, 1.35),
        (89.0, 1.48),
        (100.0, 1.46),
        (108.0, 1.1),
        (114.0, 0.74),
        (125.0, 0.28),
    ]:
        d = np.full(len(ts), D)
        x, z = split(A0.at(ts, d))
        r = (d - flat) / span
        u = r.clip(0.0, 1.0)
        val = y0 - fall * (3.0 - 2.0 * u) * u * u - span * u * (1.0 - u) * (m0 * (1.0 - u) - m1 * u)
        val -= np.maximum(0.0, d - reach) * m1 * (0.35 + 0.33 * k)
        y = np.where(r > 0, val, ledge(a, v, d))
        weight = w * step(0.0, 29.0, top(x)[:, 2] - z) * step(269, 355, x)
        weight *= 1.0 - step(0.733, 0.861, ts) * step(58.0, 109.0, d) * 0.83
        s.through(x, z, y, weight, "pressed " + str(D))


def wing_patch(verbose=False):
    s = Surface((217.0, 1612.0, 118.0, 1020.0), 10.4)

    def smooth(u, v, x, z):
        # More fairness in the lead-in between the two compound radii.
        front = step(623.0, 341.0, x) * step(549.0, 682.0, z) * step(851.0, 777.0, z)
        turn = step(333.0, 296.0, x) * step(641.0, 722.0, z)
        return 1.0 + (front * 4.21 + turn * 1.47) * (0.34 if u + v == 2 else 1.0)

    s.adjust = smooth
    arch_ribs(s)
    x = ls(181, FR, 1548)
    a = top(x)
    y, h = split(a[:, 1:])
    for d, w in [(0.0, 23.0), (6.0, 3.54), (15.0, 1.12), (32.0, 0.24)]:
        z = h - d
        val = nominal(x, z)[:, 1] + (3.3 * step(384.0, 696.0, x) * step(1167.0, 876.0, x)) * step(
            0.0, 21.0, d
        )
        s.through(x, z, val, w, "hood " + str(d))
    # Follow the fairing of the lower bumper and the outer curvature of the headlight.
    z = ls(106, 151.0, 780.0)
    for dx, w in [(0, 22.0), (-11.0, 3.0), (9.0, 1.8)]:
        u = FR + dx
        y = cheek(corner(z)[:, 0] + dx, z)
        s.through(u, z, y, w * step(712.01, 665.0, z) if dx else w, "bumper " + str(dx))
    # Waist crease toward the jamb. These continue to the steep arch
    # land, where we drop them. The crossover is visible in eight angles.
    x = ls(88, 1020, 1585)
    h = crown(x)[:, 2]
    for d, w in [
        (-91.0, 0.87),
        (-55.0, 1.29),
        (-32.0, 2.42),
        (-15.0, 2.84),
        (-6.0, 4.65),
        (0.0, 6.0),
        (9.0, 3.32),
        (22.0, 1.89),
        (44.0, 1.01),
        (69.0, 0.71),
    ]:
        z = h + d
        dist = A0.nearest(uv(x, z))[-1]
        sidew = step(102.0, 134.0, dist)
        s.through(
            x, z, nominal(x, z)[:, 1] + 1.0 * step(1330, 1100, x), w * sidew, "swage " + str(d)
        )
    # Body-side plane and door edge.
    u, v = np.meshgrid(ls(68, 285.0, 1595.0), ls(46, 154.0, 991.0))
    x = u.ravel()
    z = v.ravel()
    _, _, _, d = A0.nearest(uv(x, z))
    h = top(x)[:, 2]
    soft = step(39, 165, d) * step(1.0, 27.0, h - z)
    w = soft * (0.047 + step(1230.0, 1455.0, x) * 1.44)
    w += step(0, 18.0, h - z) * step(93.0, 151.0, d) * step(1390.0, 1510.0, x) * 2.0
    s.through(x, z, nominal(x, z)[:, 1], w, "anchor")
    # Plumb surface behind the marker blade, forward bumper leadout.
    x = ls(17, 269.0, 392.0)
    for k in [0, 1, 2]:
        z = 490.5 + 39.0 * k
        width = corner(z)[1] + (x - 269.0) * 0.449 + 0.00131 * (x - 269.0) ** 2
        s.through(x, z, width, 1.28 * step(389.0, 322.0, x), "marker")
    # Lead to the headlight lens. The front and rear elbows are where
    # the longitudinal and radial press lines on the part cross.
    for d, w in [
        (-92, 0.24),
        (-56, 0.34),
        (-34, 0.86),
        (-14, 1.04),
        (-4, 1.33),
        (4.0, 1.55),
        (21.0, 0.78),
        (39.0, 0.47),
    ]:
        x = ls(74, 298, 627)
        z = crown(x)[:, 2] + d
        dist = A0.nearest(uv(x, z))[-1]
        weight = w * step(100.0, 139.0, dist) * step(589.0, 518.0, x) * step(320.0, 392.0, x)
        val = nominal(x, z)[:, 1] + 6.53 * step(300.0, 384.0, x) * step(596.0, 431.0, x)
        s.through(x, z, val, weight, "front swage")
    # A continuous radius behind the final corner of the headlamp.
    for z0 in [688.0, 705.0, 724.0, 741.0, 755.0, 769.0]:
        r = step(688, 755, z0)
        u = ls(26, 278.0, 414.0)
        o = 294.0 + 0.54 * (z0 - 726.0)
        g = 0.47 + 0.96 * np.exp(-(((u - o) / 28.0) ** 2)) * r
        s.slope(u, z0, 1.0, 0.0, g, 5.6 * step(370.0, 322.0, u) * step(729.0, 689.0, z0), "draw")
    # The front half tangent follows the turn of the lamp cut. The profile
    # has a short return immediately at the black lamp bezel.
    for u, w in [
        (270.0, 11.0),
        (275.0, 16.0),
        (280.0, 15.0),
        (288.0, 10.0),
        (296.0, 8.0),
        (310.0, 7.0),
        (326.0, 4.4),
        (351.0, 3.0),
    ]:
        z = ls(31, 672.0, 768.0)
        r = step(669.0, 752.0, z)
        k = 0.483 + 0.95 * r + 0.59 * step(699.0, 734.0, z) * step(770.0, 744.0, z)
        V = 0.54 + (k - 0.54) * (1.0 - step(299.0, 380.0, u)) ** 2
        s.slope(u, z, 1.0, 0.0, V, w * step(684.0, 729.0, z), "lamp roll")
    s.solve(1.14, 1.24, 3.02)
    from foremeasure import observations

    first = len(s.gradients)
    for it in range(4):
        del s.gradients[first:]
        observations(s, s.patch)
        s.solve(1.175, 1.29, 3.86, verbose and it == 3)
    return s


@lru_cache(maxsize=1)
def data():
    path = A / "wing-offset.npz"
    if not path.is_file():
        wing_patch().save(path)
    return retrieve(path)


def narrow(t, d, q, tan):
    # Fine coining immediately above the narrow land, completed after the
    # large-area structural solve. The radius of the edge is much smaller
    # than the pitches in the least-bend surface.
    u = np.maximum(0.0, d - 32.5)
    region = step(0.128, 0.247, t) * step(0.72, 0.455, t)
    scale = fn(
        [
            [0.0, 0.0],
            [0.212, 0.58],
            [0.285, 1.0],
            [0.346, 0.935],
            [0.418, 0.737],
            [0.515, 0.527],
            [0.59, 0.39],
            [0.7, 0.19],
            [1.0, 0.0],
        ]
    )(t)
    roll = (1.0 - np.exp(-u / 2.91)) * u * np.exp(-u / 15.7)
    value = -0.428 * roll * scale * region
    # The fine line seen in the arc of light under the hood edge represents
    # a second draw into the upper fender. It is strongest above the wheel.
    j = fn(
        [
            [0.0, 108.0],
            [0.246, 103.0],
            [0.301, 101.0],
            [0.356, 102.8],
            [0.407, 106.5],
            [0.45, 111.4],
            [0.498, 114.2],
            [0.554, 114.1],
            [0.611, 111.0],
            [0.691, 107.0],
            [0.76, 102.0],
            [1.0, 111.0],
        ]
    )(t)
    h = d - j
    k = step(0.169, 0.277, t) * step(0.756, 0.613, t)
    env = 3.22 + 1.26 * step(0.302, 0.431, t) * step(0.655, 0.546, t) - 2.58 * step(0.557, 0.67, t)
    w = 15.3 + 2.7 * step(0.39, 0.56, t)
    profile = 1.0 - np.exp(-np.maximum(0.0, np.hypot(h, 4.7) - 4.7) * 0.125)
    value -= env * k * np.exp(-((h / w) ** 2) * 0.43) * (1.0 - 0.34 * profile)
    return value


def wing(x, z, y):
    # Match the sewn edges exactly, including rolled lips and hood reveal.
    a, t, tan, d = A0.nearest(uv(x, z))
    h = top(x)[..., 2]
    p = data()(uv(x, z))
    p = linear(p, ledge(a, tan, d), 1.0 - step(28.6, 35.3, d))
    p += narrow(t, d, a, tan) * step(269.0, 383.0, x) * step(1.0, 34.0, h - z)
    # At the top and the vertical front edge, use short tangent corrections.
    r = step(23.0, 0.0, h - z)
    mask = r > 0
    if np.any(mask):
        delta = top(x[mask])[:, 1] - data()(uv(x[mask], h[mask]))
        p[mask] += r[mask] * delta
    e = step(21.0, 0.0, x - 269.0)
    mask = e > 0
    if np.any(mask):
        delta = corner(z[mask])[:, 1] - data()(uv(269.0, z[mask]))
        p[mask] += e[mask] * delta * step(0.0, 4.0, h[mask] - z[mask])
    # The hard waist ridge continues out of the door behind the swollen arch.
    blend = step(1280.0, 1455.0, x) * step(73.0, 155.0, d)
    return linear(p, y, blend)


if __name__ == "__main__":
    s = wing_patch(True)
    s.save(A / "wing-offset.npz")
