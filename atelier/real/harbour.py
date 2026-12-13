"""Stamped high-beam reflectors. Common optical axes for both sides.

All strips are sections of a parent paraboloid around the filament.
Wide central strips are crossed by a ladder of nearly flat steps. Narrow
outer flutes turn more rapidly near the edge and die out at the lip.
"""

from forge import *


def env(k, d):
    return float(os.getenv(k, str(d)))


def bottom(m, y, z, r, h):
    # First and last stations are taken from the circular opening.
    # A single separate carrier folds down around the exterior.
    pitch = np.array(
        [
            -1.0,
            -0.944,
            -0.863,
            -0.762,
            -0.636,
            -0.506,
            -0.377,
            -0.251,
            -0.132,
            0.123,
            0.249,
            0.391,
            0.512,
            0.636,
            0.762,
            0.859,
            0.941,
            1.0,
        ]
    )
    heights = np.array(
        [
            -r + 0.14,
            -r + 2.5,
            -r + 8.1,
            -r + 14.26,
            -r + 21.0,
            -r + 29.0,
            -r + 36.7,
            -r + 45.9,
            -r + 53.2,
            -r + 61.0,
            6.0,
            h - 0.24,
        ]
    )
    ncol = len(pitch) - 1
    # Form the beam pattern in the raised flats around the socket.
    f = env("FLENGTH", 24.5)
    xb = env("BULB_X", 284.0)
    centre = env("FOCAL_Z", -19.86)
    roll = env("LAMP_CURL", 0.11)
    kick = env("LAMP_KICK", 1.0)

    def face(w, t, yi, zj, j, k):
        # Parent surface and tangent approximation in the inner field.
        fr = xb + f - (w * w + (t - centre) ** 2) / (4 * f)
        tangent = fr + (0.775 * (w - yi) ** 2 + 0.917 * (t - zj) ** 2) / (4 * f)
        x = linear(tangent, fr, step(38.0, 60.0, abs(w)) * 0.71)
        # Small steering differences between successive reflector elements.
        # Taper the flats near the skirt to meet the original rim plan.
        v = t - zj
        after = step(67.0, 46.0, abs(w))
        tilt = 0.112 * sin(k * 2.73 + 0.637 * j) + 0.051 * cos(1.395 * j + 0.63 * k) + 0.033
        angle = 0.034 * sin(j * 1.63) + 0.025 * cos(0.847 * k - 0.714 * j)
        x += kick * after * (tilt * v + angle * (w - yi))
        radial = norm(uv(w, t))
        base = 258.89 + 0.259 * w - 0.191 * t + 8.95
        return linear(x, base, 0.81 * step(53.0, 67.0, radial))

    # Each disjoint rectangle is backed by a second, continuous bowl.
    # This allows for the narrow molded breaks between facets at the beam axis.
    sy, sz = params(ls(47, -1.0, 1.0), ls(65, -r + 0.004, h))
    w = sy * np.sqrt(np.maximum(0.01, r * r - sz * sz))
    p = xyz(face(w, sz, w, sz, 0, 0) + 4.3, y + w, z + sz)
    m.grid("relay", p, -X)
    for j in range(ncol):
        a = pitch[j]
        b = pitch[j + 1]
        prev = None
        for k in range(len(heights) - 1):
            c, d = heights[k : k + 2]
            hi = step(68.0, 49.0, abs(c))
            u, t = params(ls(7), ls(7, c, d))
            edge = np.sqrt(np.maximum(0.01, r * r - t * t))
            w = edge * linear(a, b, u)
            yi = (a + b) * 0.5 * np.sqrt(max(0.01, r * r - ((c + d) * 0.5) ** 2))
            zj = (c + d) * 0.5
            x = face(w, t, yi, zj, j, k)
            # Residual curvature within one flute. No rings converge on the bulb.
            x -= roll * hi * 4.0 * u * (1.0 - u) * (0.89 + 1.38 * (abs(yi) / r) ** 2)
            x += 0.11 * step(47.0, 62.0, abs(yi)) * np.sin(3.2 * t)
            p = xyz(x, w + y, z + t)
            m.grid("brightFlats", p, -X)
            # Stepped returns folded behind each facet, no duplicate sheets.
            if k:
                m.band("relay", p[:, 0], X * 5.0, Z)
            if k < len(heights) - 2:
                m.band("relay", p[:, -1], X * 5.0, -Z)
            if j:
                m.band("relay", p[0], X * 5.0, Y)
            if j < ncol - 1:
                m.band("relay", p[-1], X * 5.0, -Y)
            prev = p[:, -1]
    # Fine horizontal splines gather under the oscillating flats on one side.
    # They are milled into the solid reflector, behind the front diffuser.
    s, t = params(ls(49, -1.0, 1.0), ls(21, -r + 0.012, h - 0.015))
    w = s * np.sqrt(r * r - t * t)
    x = 258.89 + 0.259 * w - 0.191 * t + 6.47
    b = xyz(x, y + w, z + t)
    for a in [b[0], b[-1]]:
        inner = xyz(
            face(a[:, 1] - y, a[:, 2] - z, a[:, 1] - y, a[:, 2] - z, 1, 1) + 6.0, a[:, 1], a[:, 2]
        )
        m.bridge("reflector", a, inner, Y if a[0, 1] < y else -Y)


def upper(m, y, z, r, h):
    # Amber light is reflected in the plated upper chamber, behind a
    # round bulb shield suspended by a single rib.
    n = 18
    for j in range(n):
        u, t = params(ls(8), ls(24, h + 0.031, r - 0.05))
        s = (j + u) * 2.0 / n - 1.0
        w = s * np.sqrt(r * r - t * t)
        f = env("TURN_FOCUS", 23.45)
        x = 266.4 + f - (w * w + (t - 42.6) ** 2) / (4.0 * f)
        base = 258.89 + 0.259 * w - 0.191 * t + 7.26
        fld = step(43.0, 64.73, norm(uv(w, t)))
        x = linear(x, base, 0.91 * fld)
        x -= (
            0.209 * 4.0 * u * (1.0 - u) * (1.0 - 0.94 * fld)
            + 0.14 * sin(t * 0.335 + j * 0.2)
            + 0.027 * w
        )
        p = xyz(x, w + y, z + t)
        m.grid(
            "upperChamber" if j in (0, 2, 3, 4, 5, 7, 10, 11, 13, 14, 16, 17) else "relay", p, -X
        )
        if j:
            m.tube("relay", p[0], 0.297, 5, axis=Y)


def bridge(m, wrap):
    # Two short tapered return ribs beneath the V between the two bowls.
    # A short row of teeth is cast into the forward face of the lower rib.
    width = ls(39, 548.2, 608.7)
    t = (width - 548.2) / 60.5
    p = wrap(width, 642.18 + 2.37 * sin(pi * t) + 0.4 * t, 44.28 - 5.26 * t)
    u = np.maximum(0.0, np.minimum(1.0, (width - 548.2) / 19.0))
    e = p + col(u) * Z * 5.1 + X * 1.85
    m.grid(
        "opticalChassis",
        np.stack(
            [e + Z * 3.5 + X * 7.8, e, p, p - Z * 1.84 + X * 1.05, p - Z * 2.87 + X * 7.35], 1
        ),
        -X,
    )
    for q in [e, p]:
        m.tube("relay", q, 0.441, 7, axis=X)
    for a, b in list(zip(p, e))[7:-3]:
        m.tube("reflector", np.stack([a, b]) - 0.24 * X, 0.316, 5, axis=X)
