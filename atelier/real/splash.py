"""The two liner positions use different clip patterns, traced on shots 60 & 61."""

from forge import *
from flanks import arches


def local(j, t):
    a = arches[j]
    p = a.curve(t)
    d = unit(a.curve(t, 1)[..., [0, 2]])
    lift = xyz(d[..., 1], 0, -d[..., 0])
    return p, lift


def build(m):
    start = len(m.items)
    for j in [0, 1]:
        # Measured clip positions in the arch parameter, from the vertical leg
        # at the left side of the car through the high point to the rear seam.
        with m.group("Rear splash shield" if j else "Front splash shield"):
            with m.mirror():
                a = arches[j]
                for t, d in (
                    [(0.059, 11.0), (0.145, 15.0), (0.251, 17.0), (0.906, 15.0), (0.961, 9.0)]
                    if not j
                    else [(0.012, 17.0), (0.041, 14.0), (0.78, 14.6), (0.865, 10.0), (0.95, 8.0)]
                ):
                    p, rad = local(j, t)
                    mid = p - Y * d + 1.24 * rad
                    out = unit(rad + 0.13 * Y)
                    m.cylinder("black", mid - 2.1 * out, out, 7.02, 3.7, 24, 0.8)
                    m.cylinder("trim", mid + 0.71 * out, out, 5.78, 1.65, 21, 0.68)
                    m.cylinder("darksteel", mid + 1.81 * out, out, 3.79, 1.67, 6, 0.34)
                    m.cylinder("black", mid + 3.38 * out, out, 1.84, 0.21, 6, 0.09)
                # Rounded edge inside the black plastic and cross ribs in the vertical leg.
                for t0, t1, w in (
                    [(0.0, 0.31, 13.0), (0.85, 1.0, 12.3)]
                    if not j
                    else [(0.0, 0.11, 18.0), (0.7, 1.0, 4.85)]
                ):
                    t = ls(71, t0, t1)
                    p, rad = local(j, t)
                    z = p - rad * 0.76 - Y * w
                    m.grid(
                        "liner",
                        np.stack(
                            [
                                z,
                                z - Y * 1.23 + rad * 2.0,
                                z + rad * 1.95 - 4 * Y,
                                p - 26 * Y + rad * 2.41,
                                p - 33.0 * Y - rad * 10.6,
                                p - 44.0 * Y - rad * 14.0,
                            ],
                            1,
                        ),
                        rad + 0.37 * Y,
                    )
                    m.tube("black", p - rad * 0.1 - Y * w, 0.96, 5, axis=Y)
                cuts = [0.1, 0.136, 0.184, 0.894, 0.926] if not j else [0.84, 0.882, 0.914, 0.944]
                for t in cuts:
                    p, rad = local(j, ls(5, t - 0.0038, t + 0.0038))
                    width = step(0.0, 0.65, sin(ls(5, 0, pi)))
                    q = (
                        p[:, None]
                        - Y * ls(9, 38.0, 184.0)[None, :, None]
                        - rad[:, None] * col(18.8 - col(width) * 3.82 * sin(ls(9, 0.0, pi)))
                    )
                    m.grid("seal", q, rad)
                # Short section of flexible liner ahead of the rear tires.
                if j:
                    p, rad = local(j, 0.0)
                    d = ls(11, 7.0, 237.0)
                    q = p - Y * d[:, None] + Z * 13.0 - X * 17.1
                    bottom = (
                        p - Y * d[:, None] - Z * col(34.7 - 4.23 * step(164, 234, d)) - X * 0.78
                    )
                    m.grid(
                        "liner",
                        np.stack(
                            [
                                q,
                                mix(q, bottom, 0.41) + 4 * X,
                                bottom,
                                bottom - 2.68 * X,
                                q - 4.2 * X,
                            ],
                            1,
                        ),
                        X,
                    )
                    m.tube("black", bottom, 1.58, 6, axis=X)
    from silltool import caps

    caps(m.items[start:])
