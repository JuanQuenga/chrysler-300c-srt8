"""Molded return below the fog-lamp apertures and over the chin spoiler.
Local sections run down from the lower fascia to the underside of the splitter.
The outside end of each groove feathers into the end-cap at the wheel arch.
"""

from forge import *


def param(k, x):
    return float(os.getenv(k, str(x)))


def rolled(sect, u):
    q = sect.copy()
    w = abs(u)
    sg = np.sign(u)
    # Approximate direction of the *plan* normal at the ledge. A second
    # curvature along the front edge is introduced by the tool below.
    tilt = 0.51 * step(0, 727, w) + 0.19 * step(406, 745, w) + 0.71 * step(625, 849, w)
    n = unit(xyz(-1.0, sg * tilt, 0.0))
    # Use a straight closing edge in the return. Reducing the heights of
    # all control sections independently makes the inside return fold over.
    outer = step(592.0, 747.0, w)
    grade = step(303.1, 326.0, w) * step(877.0, 841.0, w)
    lip = q[..., 16, :]
    p = q[..., 9, :]
    high = p[..., 2] - lip[..., 2]
    # There is a very small eye in the lower chamfer beside the fog lamp.
    # Its bright upper face tapers away before the arch extension begins.
    d = param("VENT_LAND", 6.9) * (1.0 - 0.884 * outer) * (0.81 + 0.19 * step(456.0, 258.0, w))

    def point(k, r, z):
        v = lip + col(r) * n + col(z) * Z
        xi = clip(z / high)
        # Blend the upper half of each return into the face of the bumper
        # while smoothing the rapid change of slope at the channel edge.
        t0 = mix(lip, p, xi)
        along = unit(cross(n, Z))
        v += col(dot(t0 - v, along)) * along
        h = step(632.0, 809.0, w)
        c = col(h) * (t0 - v)
        c[..., 2] = 0.0
        v += c
        q[..., k, :] = mix(sect[..., k, :], v, grade)

    depth = np.minimum(6.821, 0.391 * high)
    a = 1.0 - outer
    point(12, -d * 1.32, depth * 1.55)
    point(13, -d * 1.29, depth * 1.178)
    point(14, -d * 0.923, depth)
    point(15, -d * 0.184, depth * 0.554)
    for j, t in [(10, 0.152), (11, 0.374)]:
        v = mix(q[..., 9, :], q[..., 12, :], t)
        v -= col(0.265 * a) * n
        q[..., j, :] = mix(sect[..., j, :], v, grade)
    # A shallow continuous crown across the lower upper surface instead of
    # two nearly coincident controls on otherwise opposite sides of a ridge.
    tip = step(301.0, 274.0, w)
    q[..., 14, :] += col(tip) * (-1.21 * Z - 1.07 * n)
    q[..., 15, :] -= col(tip) * (0.7 * Z + 0.87 * n)
    # Exterior flange blending into the corner.
    for j in (15, 16, 17):
        k = 1.0 if j == 17 else 0.63 if j == 16 else 0.34
        m = mix(q[..., 14, :], q[..., 18, :], k)
        m += col((1.0 - k) * k) * 2.31 * n
        q[..., j, :] = mix(q[..., j, :], m, 0.63 * step(626.0, 746.0, w) * step(874.0, 841.0, w))
    # Stagger the transverse controls only as far as the ledge can
    # accommodate. Hold the approach to the top face of the splitter
    # monotonic while the sidewall of the slot turns the corner.
    local = step(264.0, 289.0, w) * step(383.0, 349.0, w)
    for j, reach in [(12, 3.12), (13, 5.6), (14, 6.63), (15, 4.03), (16, 0.64)]:
        shift = sg * reach * step(267.0, 295.0, w) * step(352.0, 303.0, w)
        q[..., j, 1] = linear(q[..., j, 1], q[..., 17, 1] + shift, local)
    # Preserve a minimum return through the joggle. Coordinates here run
    # in the x direction of the inlet, where the nominal tool withdraws.
    blend = step(279.0, 293.0, w) * step(342.0, 332.0, w)
    for j, gap in [(14, 2.13), (13, 1.7), (12, 0.65)]:
        here = q[..., j, 0]
        low = q[..., j + 1, 0] + gap
        fix = 0.5 * (low - here + np.hypot(low - here, 0.42))
        q[..., j, 0] = here + blend * fix
    return q
