"""Loft shared by the real car measurements and both moving mirror housings."""

from forge import *


def axes(t):
    az = t[3]
    tilt = t[8]
    across = np.array([sin(az), cos(az), 0.0])
    axis = unit(cross(across, Z) * cos(tilt) + sin(tilt) * Z)
    vertical = cross(axis, across)
    return np.stack([axis, across, vertical])


def surface(t, angle, u):
    (
        cx,
        cy,
        cz,
        az,
        w,
        h,
        dx,
        slope,
        tilt,
        narrow,
        k1,
        k2,
        k3,
        k4,
        arch,
        offY,
        offZ,
        cut,
        asym,
        roll,
    ) = t[:20]
    # Smooth crown, biased toward the glass side. The lower outer corner has
    # a larger radius than the upper inner corner.
    s = sin(angle)
    c = cos(angle)
    a = power(c, (k1 + cut * c + asym * s))
    b = power(s, (k2 + cut * c + asym * s))
    d = power(sin(u), k3)
    g = power(cos(u), k4)
    x = -dx * d
    y = offY * d + w * a * g
    z = (
        offZ * d
        + g * (slope * w * a + h * (b * (1.0 + narrow * a) + arch * (0.37 - a * a)))
        + roll * d * g * w * a
    )
    if len(t) > 20:
        stations = t[20:32]
        fn = CubicSpline(
            np.linspace(0.0, 2.0 * pi, len(stations) + 1),
            np.r_[stations, stations[0]],
            bc_type="periodic",
        )
        out = fn(np.arctan2(b, a)) * g**2
        y = y + out * a
        z = z + out * b
    return xyz(x, y, z) @ axes(t) + t[:3]


def each(t, sgn):
    k = t[:20].copy()
    if len(t) > 20:
        k[[0, 1, 2, 3, 7, 8]] += sgn * t[20:26]
    return np.r_[k, t[26:]] if len(t) > 26 else k
