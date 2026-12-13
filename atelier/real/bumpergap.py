"""The upper roll and recessed return of the rear cover.
The two lofts are trimmed from a common profile through the junction of the
acrylic cover, end of the quarter, and upper bumper corner.
"""

from forge import *
from sheet import Crease

# Positive d runs down from the split. d=0 lies behind both rolled lips.
a = np.array(
    [
        0.0,
        0.92,
        1.18,
        1.44,
        1.63,
        1.86,
        2.13,
        2.48,
        2.93,
        3.44,
        4.12,
        4.91,
        5.95,
        7.22,
        8.91,
        11.0,
        13.81,
        17.2,
        21.83,
        28.8,
    ]
)
b = np.array(
    [
        -3.48,
        -3.48,
        -3.31,
        -2.94,
        -2.22,
        -1.26,
        -0.55,
        0.09,
        0.619,
        0.994,
        1.327,
        1.511,
        1.573,
        1.54,
        1.38,
        1.12,
        0.763,
        0.412,
        0.094,
        0.0,
    ]
)
# The lower surface rolls up immediately under the shadow. The upper painted
# panel turns inward with a noticeably smaller radius.
profile = PchipInterpolator(a, b)


def offset(d):
    return profile(np.clip(d, 0.0, a[-1]))


class BackSeam(Crease):
    def __init__(self, p):
        super().__init__(p, 3.29, 1.74, 3.48)
        self.base = PchipInterpolator(p[:, 0], p[:, 1])

    def guides(self):
        v = super().guides()
        x = ls(109, self.points[0, 0], self.points[-1, 0])
        return v[: len(self.offset) + 1] + [uv(x, self.base(x) - h) for h in a[1:]]

    def __call__(self, q):
        # The positive side is cut here. The bumper below the split has its own bead.
        x, z = split(q)
        return np.zeros_like(x)

    def project(self, q, p):
        x, z = split(q)
        sel = (
            (x >= self.points[0, 0] - 0.02)
            & (z <= self.base(x) + self.offset[-1])
            & (z >= self.base(x) - a[-1])
        )
        d = self.base(x[sel]) - z[sel]
        weight = step(self.points[0, 0] + 0.02, self.points[0, 0] + 15.0, x[sel])
        val = np.where(d >= 0.0, offset(d), -self.profile((-d).clip(0.0, self.offset[-1])))
        p[sel, 1] += weight * val
        return p


def joint(s, raw, p, n):
    # Interpolate from old section to the rolled rim only along the small landing
    # immediately below the two slots. Lower creases are left untouched.
    q = raw[:, :-11].copy()
    edge = q[:, -1].copy()
    mc = step(617.0, 632.0, s)
    turn = step(825.0, 895.0, s)
    land = step(925.0, 964.0, s)
    t = unit(xyz(1.0 - turn, turn + step(636.0, 833.0, s) * 0.44, 0.0))
    cap = p.copy()
    cap[:, 0] += 2.83 * (1.0 - turn) - 44.6 * (1.0 - mc)
    cap[:, 2] = linear(711.0, 733.0, mc)
    # Station of the small corner is common to both the lens and cover.
    cap = mix(cap, raw[:, -1], land)
    # Small vertical sightline correction to avoid a continuous seam when the
    # narrow end of the cover passes from under the rear lens to the side lens.
    amp = step(631.0, 649.0, s)
    # d is to the crease on the painted side, then the seal under the lamp.
    heights = linear(4.92, 0.0, turn) + 0.92 * gauss((s - 876.0) / 31.0)
    result = [q]
    for distance in (
        11.0,
        8.72,
        7.18,
        6.08,
        5.28,
        4.85,
        4.17,
        3.51,
        2.97,
        2.53,
        2.18,
        1.91,
        1.67,
        1.43,
        1.15,
        0.824,
        0.48,
        0.0,
    ):
        # Apply the exact physical radii at the outboard joint. A shallower seat
        # below the strips broadens the shadow behind the lamp perimeter.
        shrink = linear(1.0, 0.853, 1.0 - turn)
        z = 733.0 - heights - distance * shrink
        blend = clip((z - edge[:, 2]) / np.maximum(0.001, 733.0 - heights - edge[:, 2]))
        pt = mix(edge, cap, blend)
        k = distance + np.zeros_like(s)
        amt = offset(k) * linear(0.69, 1.0, turn) - 0.26 * (1.0 - turn)
        j = step(14.0, 8.2, distance)
        pt += t * col(amt * j)
        pt[:, 2] = z
        # Preserve the existing fine interpolation under the trunk.
        v = 0.983 * (1.0 - distance / 12.12)
        qp = raw[:, -12:]
        b = ls(qp.shape[1])
        ix = int(min(len(b) - 2, np.floor(v * (len(b) - 1))))
        pt = mix(mix(qp[:, ix], qp[:, ix + 1], (v - b[ix]) / (b[ix + 1] - b[ix])), pt, amp)
        result.append(pt[:, None, :])
    result.append(raw[:, -1:])
    return np.concatenate(result, 1)
