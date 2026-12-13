"""Rear fascia return, parking sensors, plate well, valance and exhaust.
The height of the lamp footing, bumper corner and hood of the license recess are
independent constraints. All adjacent panels sample the same cross sections.
"""

from forge import *
from sheet import *
from draft import issue
from stern import lamp, deckjoint, aft
from sides import side, aftFloor, RR
from fascia import band
from valance import (
    location,
    face,
    face_q,
    normal_at,
    top_push,
    hook_z,
    low_curve,
    U,
    MOL,
    RIDGE,
    tail_cuts,
)


def shelf(s):
    # A shallow curved land on the rear cover at the scribed level of the
    # lower lamp arris. This line continues under the boot lid.
    t = clip((s - 626.0) / (U - 626.0))
    a = xyz(4880.14 - 54.14 * (s / 626.0) ** 2, s, 733.0)
    return np.where(col(s < 626.0), a, lamp(t, 0.0))


from valance import top_mark, signed_return, edge_projection


def trim_land(s):
    # Two tool lines triangulated independently in lipfit.py. The narrow one
    # turns up under the fold of the rear lens. The full joint turns under its
    # much farther forward outside corner.
    return 692.24 - 1.3 * step(161.0, 567.0, s) - 4.38 * step(668.0, 855.0, s)


def leading(s):
    return (
        706.94
        - 1.32 * step(220.0, 650.0, s)
        - 2.18 * step(651.0, 818.0, s)
        + 4.87 * step(825.0, 881.0, s)
    )


def rise(s):
    return step(919.0, 868.0, s)


def edge_ray(s):
    return unit(normal_at(s, 651.0) * xyz(1, 1, 0))


def bumper_skin(s, z):
    # Convert the height coordinate to the world height of each station.
    h = trim_land(s)
    base = location(s, z)
    n = edge_ray(s)
    w = rise(s)
    x = base[..., 2]
    # Correct for the shoulder roll out of the neutral cross section. A
    # shallow bead persists only on the inner part of the return.
    taper = (1.69 + 2.63 * step(630.0, 759.0, s) + 0.69 * step(744.0, 838.0, s)) * step(
        671.0, 703.0, x
    )
    taper += 1.34 * step(820.0, 875.0, s) * step(677.0, 697.0, x)
    d = top_push(s, z) - w * taper
    # Carved reveal between the broad vertical face and the ridge above it.
    b = signed_return(s, x - h, 883.5, 24.81)
    inside = step(-0.25, 4.74, b)
    d += 2.19 * inside - 1.36 * gauss((b - 0.14) / 1.29) - 0.38 * gauss((b + 1.03) / 3.37)
    d += 0.83 * inside * gauss((b - 7.0) / 9.0)
    d -= 0.8 * step(898.0, 946.0, s) * step(657.0, 687.0, x)
    d *= 1.0 - step(958.0, 964.0, s) * step(678.0, 712.0, x)
    return base + col(d) * n


def to_param(s, h):
    z = h
    for _ in range(4):
        z = z + h - height(s, z)
    return z


from valance import height


def top_section(s):
    p = shelf(s)
    n = edge_ray(s)
    rows = [face(s, MOL)]
    for z in [
        634.41,
        634.84,
        635.27,
        635.76,
        636.25,
        636.84,
        637.55,
        638.71,
        640.01,
        641.31,
        642.6,
        643.93,
        645.1,
        647.0,
        649.0,
        652.0,
        655.0,
        658.0,
        660.0,
        662.0,
        664.0,
        666.0,
        668.0,
        670.0,
        672.0,
        674.0,
        676.0,
        678.0,
        680.0,
    ]:
        rows.append(bumper_skin(s, z))
    # The world-space pitch of the upper strip is shallower than the joint underneath it.
    start = height(s, 680.0)
    end = leading(s) - 4.53
    for t in ls(35)[1:]:
        rows.append(bumper_skin(s, to_param(s, linear(start, end, t))))
    b = rows[-1]
    # The rolled lip projects just under the two-bar lens, returns to its
    # footing, and merges with the quarter panel outside that fold.
    k = step(883.0, 851.0, s)
    w = step(619.0, 627.0, s)
    j = step(904.0, 863.0, s)
    R = w * j
    shift = step(624.0, 614.0, s)
    q = p + col(6.41 * k + 1.78 * j - 38.0 * shift) * X + col(1.42 * R * k) * Y
    q += col(-22.38 + 6.71 * R + 5.11 * (1.0 - j)) * Z
    # The shallow ramp has short blend radii at either edge.
    span = norm((q - b) * [1.0, 1.0, 0.0])
    reach = (1.0 + 4.5 * step(0.0, 43.0, span)) * step(3.0, 23.0, span)
    for fraction, dz in [
        (0.013, 1.11),
        (0.061, 2.12),
        (0.149, 2.96),
        (0.302, 3.68),
        (0.512, 4.15),
        (0.75, 4.41),
        (1.0, 4.53),
    ]:
        row = b - col(reach * fraction) * n + Z * dz
        rows.append(row)
    foot = rows[-1]

    def onto(t):
        a = mix(foot, q, t)
        a[..., 2] += min(t * 12.0, 1.0) * k * (1.0 - t) * (0.51 - 0.92 * t)
        return a

    for t in [0.032, 0.089, 0.18, 0.303, 0.5, 0.7, 0.84, 0.92, 0.96, 0.982, 1.0]:
        rows.append(onto(t))
    seal = p + col(2.47 * k + 0.32 * j - 44.82 * shift) * X
    seal[..., 2] = 710.8 + 17.84 * w
    line_n = unit(xyz(k + 0.11, step(668.0, 908.0, s), 0.0))
    for t, h in [
        (0.081, 0.117),
        (0.168, 0.171),
        (0.299, 0.213),
        (0.536, 0.266),
        (0.77, 0.287),
        (0.896, 0.268),
        (0.966, 0.214),
        (1.0, 0.0),
    ]:
        row = mix(q, seal, t) + col(h * j * w) * line_n
        rows.append(row)
    near = seal - col(0.74 * j + 1.47) * n + Z * 0.59
    stop = p - col(1.1 * w) * X
    stop[..., 0] -= 44.75 * shift
    stop[..., 2] = linear(724.0, 733.0, w)
    rows.extend([near, mix(near, stop, 0.6), stop])
    q = np.stack(rows, 1)
    blend = step(912.0, U, s)[:, None] ** 3 * step(699.0, 722.0, q[..., 2])
    from bumpergap import joint

    return joint(s, mix(q, aft(q[..., 2]), blend), p, n)


def low_section(s):
    q = [location(s, RIDGE)]
    for z in [
        379.0,
        377.0,
        375.0,
        373.0,
        371.0,
        370.0,
        369.0,
        367.0,
        365.0,
        364.0,
        362.8,
        361.7,
        360.37,
    ]:
        q.append(location(s, z))
    b = low_curve(s)
    for t in [0.045, 0.11, 0.205, 0.33, 0.49, 0.63, 0.76, 0.895, 0.96, 1.0]:
        q.append(location(s, linear(360.37, b, t)))
    n = unit(normal_at(s, b + 1.2) * [1, 1, 0])
    d = abs(s - 522.0)
    k = step(116.0, 72.0, d)
    # The exposed radius turns under the bumper. Seen in the overhead rack
    # photograph it shadows the broad mounting flange behind the two outlets.
    a = q[-1]
    w = step(398.0, 471.0, s) * (1.0 - step(578.0, 688.0, s))
    n = unit(mix(n, X, w))
    n = unit(mix(n, Y, step(888.0, 964.0, s)))
    drop = 14.17 * step(775.0, 615.0, s) * (1.0 - step(127.0, 65.0, d))
    # First roll the edge locally around the outlet. This narrow radius catches
    # a thin bright line right at the edge of the painted cover.
    for j in range(5):
        f = (1.0, 0.718, 0.47, 0.215, 0.03)[j]
        q[-1 - j] += col(2.51 * f * k) * n
    a = q[-1]
    for t, prof in [
        (0.005, 0.019),
        (0.017, 0.053),
        (0.04, 0.11),
        (0.088, 0.183),
        (0.235, 0.41),
        (0.48, 0.716),
        (0.753, 0.92),
        (1.0, 1.0),
    ]:
        v = 49.14 * t * (1.0 - 0.314 * k)
        h = (
            -drop * prof
            + step(0.0, 1.0, t) * (3.87 * k + 0.36)
            - 1.12 * k * (1.0 - np.exp(-t * 63.0))
        )
        h -= step(721.0, 895.0, s) * 0.86 * step(0.0, 0.19, t)
        q.append(a - col(v) * n + col(h) * Z)
    result = np.stack(q, 1)
    # Lift the corner into a single arc at the hand-off to the flanks.
    result[..., 2] += (
        3.88 * gauss((result[..., 0] - 4661.0) / 96.0) * step(355.0, 303.0, result[..., 2])
    )
    return result


def panlip(m, low, s):
    # Main return under the center of the cover. Four black flange rivets.
    v = s <= 442.1
    p = low[v, -1]
    x, y, z = split(p)
    u = y * 1.008
    a = xyz(4811.36 - 0.000134 * u * u, u, 306.3 + 0.000019 * u * u)
    # Round the outside corners of this flange before the muffler cutouts.
    a[:, 0] += 29.12 * (step(403.0, 469.0, u) ** 2)
    q = [p]
    for t, r in [(0.135, 0.012), (0.326, 0.21), (0.62, 0.764), (0.907, 0.993), (1.0, 1.0)]:
        mid = mix(p, a, t)
        mid[:, 2] = linear(z, a[:, 2], r)
        q.append(mid)
    lip = m.grid("red", np.stack(q, 1), -Z)
    lip.n[: len(q), 1] = 0.0
    m.band("return", a, 1.85 * Z, X)
    for h in (151.69, 399.95):
        q = xyz(4822.4 - 0.00014 * h * h, h, 306.1 + 0.000019 * h * h)
        m.spin(
            "matte",
            q,
            -Z,
            [
                (8.0, -3.0),
                (9.0, 0.12),
                (8.42, 1.79),
                (6.31, 2.41),
                (4.0, 2.62),
                (3.0, 2.18),
                (0.25, 2.03),
            ],
            24,
            -Z,
        )
        m.cylinder("black", q - 2.13 * Z, -Z, 3.0, 1.76, 12, 0.32)
    # The return on each corner curls in towards the passenger compartment.
    v = s >= 602.1
    p = low[v, -1]
    ext = p - col(33.67 + 38.4 * step(646.0, 778.0, s[v])) * unit(
        mix(X, Y, step(611.0, 886.0, s[v]))
    )
    ext[:, 2] += 12.96 * step(905.0, 728.0, s[v]) + 1.9
    ext[:, 1] += 18.7 * step(728.0, 584.0, s[v]) + 34.83 * step(835.0, 964.0, s[v])
    m.bridge("return", p, ext, -Z)
    # The inner edge at the exhaust aperture returns up to a black liner.
    v = (s >= 442.1) & (s <= 602.1)
    p = low[v, -1]
    a, b = low[np.flatnonzero(s <= 442.1)[-1], -1], low[np.flatnonzero(s >= 602.1)[0], -1]
    p = np.vstack([a, p, b])
    m.band("matte", p, Z * 3.5 - X * 3.16, -Z)


def cornerfloor(m):
    x = ls(93, 4352.83, 4586.0)
    v = side(x, aftFloor(x))
    mask = step(4566.0, 4471.0, x)
    r = []
    for t in (0.0, 0.036, 0.104, 0.265, 0.43, 0.67, 0.85, 1.0):
        r.append(
            v
            - col((87.0 + 4.99 * mask) * t) * Y
            + col(-0.86 * step(0.0, 0.14, t) + 2.35 * step(0.37, 0.96, t)) * Z
        )
    m.grid("return", np.stack(r, 1), -Z)


def plate_outline():
    # The sides of the well are slightly inclined. Round the four tool radii.
    t = rounds(631.64, 182.7, 7.17, 10) + [0.0, 541.91]
    t[:, 0] *= 1.0 - 0.0756 * clip((632.6 - t[:, 1]) / 182.7)
    return splitline(t, 8, True)


def plate_ring(t, w):
    return face_q(offset_line(t, w, True))


def guides():
    t = ls(192, 0, U)
    q = top_section(t)
    k = low_section(t)
    s = ls(120)
    edge = face_q(plate_outline())
    a = np.array([[4914.0, 521.0, 298.0]]) + flatloop([0, 0, 0], Y, Z, oval(53, 53, 41))
    return {
        (75, 250, 247): [q[:, 0], q[:, 11], q[:, -1], k[:, 0], k[:, -1], a],
        (249, 210, 37): [edge, k[:, 5], q[:, -4]],
    }


if __name__ == "__main__":
    issue(guides(), [9, 7, 23, 22, 6, 11], dst="rearbar", maxsize=(519, 270), cols=2, zoom=1.7)


def middle(m):
    # A single trimmed skin has a deep radiused plate pocket that can be seen from the side.
    a = ls(185, -U, U)
    h = ls(30, RIDGE, MOL)
    rim = polyline(uv(a, RIDGE), uv(U, h), uv(a[::-1], MOL), uv(-U, h[::-1]))
    plate = plate_outline()
    points = [offset_line(plate, -w, True) for w in (2.0, 5.0, 9.0)]
    u = ls(307, -606.0, 606.0)
    for z in [
        -16.0,
        -13.0,
        -12.0,
        -11.51,
        -10.83,
        -9.34,
        -7.8,
        -6.41,
        -4.91,
        -3.61,
        -2.42,
        -1.28,
        -0.55,
        0.08,
        0.74,
        1.41,
        2.32,
        3.85,
        5.84,
        9.06,
        14.4,
    ]:
        points.append(uv(u, 450.1 + 0.0000223 * u * u + z))
    sheet(m, "red", face_q, rim, [plate], points, 10.0, X)
    outer = face_q(plate)
    inner = plate.copy()
    # Corners, the two fastener centres and the socket locations surveyed in platefit.py.
    inner[:, 0] *= linear(0.921, 0.852, (inner[:, 1] - 450.56) / 182.7)
    inner[:, 1] = linear(462.43, 630.58, (inner[:, 1] - 450.56) / 182.7)
    from pocketfield import skin

    wall_path = os.getenv("INSET_WALL")
    press = np.load(WORK / (wall_path + ".npy") if wall_path else A / "plate-bed.npy")

    def wall(u, v):
        a = skin(u, v, press)
        # The panel around the fasteners has a long, shallow sink, easiest to
        # see in the curved horizon reflected directly behind the car.
        u, v = np.broadcast_arrays(u, v)
        g = step(621.0, 587.0, v) * step(463.0, 488.0, v) * step(261.0, 203.0, abs(u))
        dy = abs(u)

        def bell(x, r):
            return gauss((dy - x) / r)

        bow = gauss((v - 513.0 - 21.0 * cos(u * 0.014)) / 31.0)
        amplitude = float(os.getenv("WELL_RISE", "1."))
        a[..., 0] += (
            amplitude
            * g
            * (
                0.199 * bell(103.0, 43.0)
                - 0.186 * bell(48.0, 18.0)
                + 0.147 * bell(151.0, 12.0)
                - 0.419 * bow
                - 0.209 * bell(192.0, 41.0)
                + 0.086 * cos(u * 0.058) * sin(v * 0.079)
            )
        )
        return a

    b = wall(*split(inner))
    w = offset_line(inner, 4.16, True)
    c = wall(*split(w))
    p = plate_ring(plate, 0.74) - X * 0.25
    q = plate_ring(plate, 1.78) - X * 1.16
    r = plate_ring(plate, 2.68) - X * 3.19
    # An opening through the overhang admits each lamp from inside the cover.
    cap = (plate[:, 1] > 633.2) & (abs(plate[:, 0]) < 222.0)
    r[:, 2] = linear(
        r[:, 2], 630.58, step(255.0, 226.0, abs(plate[:, 0])) * step(630.0, 633.0, plate[:, 1])
    )
    roll = [
        outer,
        p,
        q,
        r,
        mix(r, b, 0.24),
        mix(r, b, 0.82),
        b + X * 2.23,
        mix(b, c, 0.37) + X * 0.35,
        mix(b, c, 0.76) + X * 0.075,
        c,
    ]
    part = band(m, "red", roll, True, X)
    use = np.ones((len(outer), len(roll) - 1), bool)
    use[cap & np.roll(cap, -1), 3:6] = False
    part.f = part.f[use.ravel()]
    i, j = np.flatnonzero(cap)[[0, -1]]
    curve = np.array(roll[3:7])[:, :, :2]
    ceiling = polyline(curve[0, i : j + 1], curve[:, j], curve[-1, j : i - 1 : -1], curve[::-1, i])
    slot = rounds(33.6, 53.0, 3.3, 5) + [4954.41, 126.85]
    wells = [slot, slot * [1, -1]]
    sheet(m, "red", lambda t: xyz(*split(t), 630.58), ceiling, wells, density=9.0, hint=-Z)
    seat = []
    for sign in [-1.0, 1.0]:
        p = uv(89.15 * sign, 602.93)
        for d in [6.0, 9.0, 12.0, 15.0, 20.0, 26.0]:
            theta = ls(round(1.09 * d) + 8, 0, 2 * pi, True)
            seat.append(p + d * uv(cos(theta), sin(theta)))
    with m.group("Plate recess"):
        sheet(m, "red", lambda t: wall(*split(t)), w, points=seat, density=4.79, hint=X)
    with m.group("Rear plate fittings"):
        with m.mirror(False):
            a = wall(89.15, 602.93)
            n = unit(X + 0.233 * Z)
            # Dark washer and short zinc-plated screw, cross recessed.
            m.cylinder("return", a - X * 1.44, n, 9.44, 3.31, 29, 0.82)
            m.cylinder("matte", a + X * 0.88, n, 8.36, 3.19, 32, 0.97)
            m.cylinder("darksteel", a + X * 2.79, n, 6.94, 3.98, 26, 0.81)
            m.cylinder("darksteel", a + X * 6.36, n, 5.49, 3.26, 6, 0.54)
            m.cylinder("steel", a + X * 9.21, n, 4.34, 0.61, 14, 0.13)
            for e in [-1, 1]:
                m.block(
                    "gap", a + X * 9.75 + Z * 2.23, [6.13, 1.54, 0.53], 0.138, n, Y if e > 0 else Z
                )
            well_lamp(m, slot)


def well_lamp(m, slot):
    # Recessed fluted acrylic lens, black rear shield and two mounting ears.
    p = np.array([4954.41, 126.85, 630.58])
    mouth = xyz(*split(slot), 630.58)
    m.band("return", mouth, Z * 2.4, Y)
    m.band("matte", mouth + Z * 2.01, Z * 17.0, Y)
    m.disk("darksteel", mouth + Z * 19.01, -Z)
    m.block("matte", p + [-26.3, 0.0, -5.83], [19.71, 61.57, 13.33], 1.27, k=3)
    m.block("matte", p + [-29.1, 0.0, -11.8], [13.76, 61.57, 6.43], 0.61, k=3)

    def loop(sizex, sizey, r, z, x=0.0):
        return flatloop(p + [x, 0.0, z], X, Y, rounds(sizex, sizey, r, 6))

    band(
        m,
        "crystal",
        [
            loop(36.7, 59.3, 4.53, -0.09),
            loop(36.7, 59.3, 4.53, -1.7),
            loop(35.4, 58.7, 4.03, -2.53),
            loop(33.35, 53.1, 3.82, -3.42),
            loop(31.47, 51.4, 3.4, -3.41),
        ],
        True,
        -Z,
    )
    pane = loop(31.48, 51.42, 3.4, -3.4)
    m.disk("fogGlass", pane, -Z)
    for i in [-1.0, 1.0]:
        a = p + Y * (40.22 * i)
        ear = np.array(
            [
                [18.0, -13.0],
                [18.0, 10.0],
                [14.0, 11.0],
                [-0.3, 9.0],
                [-3.4, 7.9],
                [-15.4, -10.0],
                [-15.61, -13.0],
            ]
        )
        c = flatloop(a, X, Y * i, ear) - Z * 1.97
        m.lid("crystal", c, -Z)
        m.band("steel", c, Z * 2.09, i * Y, True)
        m.cylinder("darksteel", a - Z * 1.72, -Z, 6.61, 1.72, 18, 0.63)
        m.cylinder("matte", a - Z * 3.37, -Z, 3.83, 0.5, 6)
        m.cylinder("darksteel", a - Z * 3.48, -Z, 3.11, 0.61, 6)
        m.block("frost", p + [i * 11.33, 0.0, 1.4], [7.11, 52.17, 7.53], 0.73, k=4)
        for x in (9.15, 11.29, 13.47):
            m.tube(
                "fogGlass",
                np.stack([p + [i * x, y, -2.56] for y in (-24.0, 24.0)]),
                0.85,
                8,
                axis=X,
            )
    for y in ls(30, -24.0, 24.0):
        m.tube("fogGlass", np.stack([p + [x, y, -2.35] for x in (-7.6, 7.6)]), 0.68, 7, axis=Y)
    m.cylinder("matte", p + Z * 19.1, -Z, 13.53, 7.0, 24, 1.0)
    m.ball("bulbGlass", p + [0.0, 0.0, 7.6], [7.85, 10.9, 8.31])
    m.ball("frost", p + [0.0, 0.0, 8.3], [6.5, 7.73, 6.92], 12, 8)


def sensors(m):
    for u, h in [(364.0, 605.46), (691.02, 604.06)]:
        a = face(u, h)
        n = normal_at(u, h)
        m.spin(
            "shade",
            a,
            n,
            [(10.72, -2.7), (10.71, 0.3), (10.61, 0.63), (10.2, 0.76), (9.51, 0.64), (9.23, -1.22)],
            35,
            n,
        )
        m.spin(
            "red",
            a,
            n,
            [
                (9.81, -0.21),
                (9.53, 0.68),
                (9.1, 1.04),
                (8.41, 1.22),
                (7.61, 1.29),
                (6.0, 1.32),
                (0.1, 1.39),
            ],
            36,
            n,
        )
        m.spin(
            "red",
            a,
            n,
            [(11.63, -0.61), (11.51, 0.1), (11.16, 0.48), (10.84, 0.41), (10.65, -0.07)],
            44,
            n,
        )


def build(m):
    s = seq(
        ls(177, 0.0, U),
        ls(81, 409.0, 631.0),
        ls(17, 611.0, 640.0),
        ls(101, 791.0, 867.0),
        ls(115, 867.0, U),
        [
            614.0,
            615.9,
            617.0,
            618.0,
            619.0,
            622.0,
            623.7,
            624.0,
            625.0,
            626.0,
            626.72,
            627.5,
            628.0,
            629.0,
        ],
    )
    top = top_section(s)
    cut = seq(ls(251, 0.0, U), ls(111, 425.1, 619.7), [442.1, 602.1])
    low = low_section(cut)
    with m.group("Rear bumper"):
        middle(m)
        with m.mirror(False):
            n = normal_at(s, 520)
            p = m.grid("red", top[:, :-6], n + Z * 0.25)
            p.n[: top.shape[1] - 6, 1] = 0.0
            m.grid("return", top[:, -7:-4], X + Z)
            m.grid("gap", top[:, -5:], X + Z)
            # Cool shaded seam under the thin edge and at the turned-up end of the trim.
            h = hook_z(s)
            q = bumper_skin(s, h) + edge_ray(s) * 0.29
            m.tube("return", q, 0.69, 7, axis=X)
            u = top[s > 626.0, -1]
            m.tube(
                "gap", u[np.r_[True, norm(np.diff(u, axis=0)) > 1.96]] - X * 0.52, 1.14, 8, axis=X
            )
            a = m.grid("red", low, normal_at(cut, 342.0) - Z * 0.5)
            a.n[: low.shape[1], 1] = 0.0
            panlip(m, low, cut)
            cornerfloor(m)
    with m.mirror():
        with m.group("Park assist"):
            sensors(m)
    for sgn in (-1, 1):
        with m.group("Rolled exhaust " + ("RH" if sgn > 0 else "LH")):
            tail_cuts(m, sgn)


if __name__ == "__main__":
    from quick import read_model
    import stern

    m = read_model("nose")
    stern.build(m)
    build(m)
    m.audit()
    m.save(WORK / "tail.pkl")
