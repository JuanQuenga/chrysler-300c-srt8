"""Alternate display pose for the six photographs of a second US-market 300C SRT8.
Only mounting hardware, paint, lamp/plate state and wheel pose change. All body
pressings, their joins and the glass remain the same as on the red car.
"""

from quick import *
from alignment import setup
from finishes import mat
import sys

steering = (29.0, 24.25)
clocking = (-157.91, 42.87)


def colors():
    mat("red", "Deep Water Blue pearl", "204174", 0.493, 0.228, 0.94, 0.038)
    mat("return", "Blue edge paint", "12284b", 0.43, 0.281, 0.51, 0.127)
    mat("shade", "Recessed blue paint", "08162f", 0.32, 0.365, 0.25, 0.156)
    mat("gap", "Panel joint", "0d1019", 0.08, 0.46)
    mat("trim", "Black appliqué", "101116", 0.2, 0.23, 0.68, 0.1)


def plaque(m):
    # Model designation on a fictional display plate used for the blue car only.
    from emblem import flat, emboss, lettering

    a = unit([1.0, 0.0, 0.151])
    f = flat(np.array([4932.6, 0.0, 543.2]), a)
    with m.group("Display plate"):
        r = rounds(304.8, 152.4, 9.7, 10)
        emboss(m, "plateWhite", f, r, 0.0, back=-1.92, sides="zinc")
        m.tube("zinc", f(r, 0), 1.37, 7, True, axis=X)
        m.tube("plateWhite", f(rounds(298.0, 146.0, 7.5, 10), 0.36), 1.82, 7, True, axis=X)
        x = ls(91, -146.0, 146.0)

        def tint(k, y, h, d):
            p = uv(x, y)
            q = uv(x, h)
            m.grid(k, np.stack([f(p, d), f(q, d)], 1), X)

        tint("sail", 26.0, 49.0 - 6.0 * cos(x * 0.035), 0.14)
        tint(
            "pine",
            32.0 + 2.36 * sin(x * 0.114),
            46.0 + 3.88 * sin(x * 0.053) + 1.23 * cos(x * 0.131),
            0.28,
        )
        tint("skyblue", -68.0, -43.0 + 3.5 * cos(x * 0.066) - 1.9 * sin(x * 0.231), 0.18)
        lettering(m, "ink", f, "MICHIGAN", 126, 15.0, 0.67, 0.0, (0, 58))
        lettering(m, "ink", f, "SRT  810", 238, 73.0, 2.2, 0.0, (0, -5))
        lettering(m, "white", f, "GREAT LAKES", 129, 11.0, 0.84, 0.21, (0, -58))
        emboss(m, "amber", f, rounds(32.3, 26.8, 2.9, 4) + [125.0, 54.0], 0.91)
        for y in [-90.1, 90.1]:
            for h in [-60.2, 60.2]:
                p = rounds(24.0, 11.9, 5.0, 5) + [y, h]
                emboss(m, "matte", f, p, 0.44)


def survey(data=None):
    return json.loads((Path(data) if data else A / "press-pose.json").read_text())


def attitude(p):
    # Attitude of the blue car relative to the ground. The different front
    # and rear clearances are equivalent to about two tenths of a degree.
    from wheelmatch import spec

    f = np.asarray(spec(0)) + p[:3]
    r = np.asarray(spec(1)) + p[5:8]
    q = (p[7] - p[2]) / (r[0] - f[0])
    R = rot(Y, q)
    T = f - R @ f - p[2] * Z
    return R, T


def pose(s, r, p=None):
    from wheelmatch import spec

    if p is None:
        p = np.array(survey()["steer"])
    R, T = attitude(p)
    off = p[5:8].copy() if r else p[:3].copy()
    if not r and s < 0:
        # Only the passenger side has a clear machined lip in the photographs.
        # At the opposite lock only the tire is exposed. Fit the projected
        # tread envelope at eight heights in the head-on photograph.
        off[:2] = [26.13, -11.47]
    O = (np.asarray(spec(r)) + off) * [1.0, s, 1.0]
    a = 0.0 if r else (p[3] if s > 0 else steering[0])
    b = s * p[8] if r else (p[4] if s > 0 else 1.25)
    return R @ O + T, R @ rot(Z, np.deg2rad(a)) @ rot(X, np.deg2rad(b))


def calibrate(J=None):
    from scipy.spatial.transform import Rotation

    s = survey(J)
    p = np.asarray(s["steer"])
    R, T = attitude(p)
    out = {}
    for n, row in s["cameras"].items():
        c = np.asarray(row, float)
        a = rotation(c) @ R.T
        c[:3] = Rotation.from_matrix(a).as_rotvec()
        c[3:6] -= a @ T
        out[int(n)] = c
    return out


def parked(src, phase=clocking, data=None):
    from corners import PARK
    import rubber

    m = read_model(src)
    m.items = [
        p
        for p in m.items
        if p.group != "Front plate plinth"
        and not p.group.startswith(("Stepped tread", "Eagle sidewall"))
    ]
    plaque(m)
    config = np.array(survey(data)["steer"])
    H, L = attitude(config)
    for p in m.items:
        if not p.group.endswith((" front LH", " front RH", " rear LH", " rear RH")):
            p.transform(H, L)
    for s, n in [(1, "RH"), (-1, "LH")]:
        for r in range(2):
            o, M = setup(s, r)
            O, A = pose(s, r, config)
            label = (" rear " if r else " front ") + n
            for p in m.items:
                if not p.group.endswith(label):
                    continue
                W = A
                if s > 0 and p.group.startswith(
                    ("Alcoa forging", "Balance weights", "Wheel medallion")
                ):
                    W = W @ rot(Y, np.deg2rad(phase[r] - PARK[s, r][0]))
                T = W @ M.T
                p.transform(T, O - T @ o)
            # Make a fresh footprint on the concrete after the wheels are turned.
            frame = A @ np.column_stack([-s * X, Z, Y * s])
            start = len(m.items)
            with m.move(frame, O):
                az = {(-1, 0): 217.0, (-1, 1): 297.1, (1, 0): 98.9, (1, 1): 277.35}[s, r]
                rubber.build(m, np.deg2rad(az), O[2], 2, frame[2])
            for part in m.items[start:]:
                part.group += label
    return m


if __name__ == "__main__":
    parked(sys.argv[1]).save(WORK / (sys.argv[2] + ".pkl"))
