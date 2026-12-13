"""The storefront is seen in full in two frames, and in paint in a third.
Recover transverse and longitudinal tangents from the registered straight lines.
"""

from diecut import *
from threadpoolctl import threadpool_limits


def wall_lines():
    # Positions of outer posts, window sill, door jambs and horizontal rails.
    # The car is photographed indoors in a different state of suspension.
    return [
        (95, "windowR", 0.91),
        (95, "windowL", 0.9),
        (95, "windowSill", 1.48),
        (95, "sign", 0.74),
        (95, "chair", 0.43),
        (95, "doorL", 0.68),
        (95, "doorR", 1.11),
        (95, "brick", 0.82),
    ]


def refit(s, patch, gain=1.0, diag=False, store=False):
    def sheet(p):
        return xyz(p[:, 0], patch(p), p[:, 1])

    out = {}
    for i, name, k in wall_lines():
        pix = dense(i, name, 41)
        p, q, n = intersection(i, pix, sheet)
        a, b, r, w = condition(i, name, p, q, *jac(p, sheet))
        x, z = split(p)
        weight = (
            step(4525.0, 4442.0, x)
            * step(4137.0, 4207.0, x)
            * step(943.0, 925.0, z)
            * step(760.0, 859.0, z)
        )
        # Keep a wider margin from the highly curved wheel-arch impression.
        d = S.arches[1].nearest(p)[-1]
        weight *= step(113.0, 165.0, d) * step(4586.0, 4512.0, x)
        if name == "brick":
            weight = step(730.0, 796.0, z) * step(942.0, 912.0, z)
        from optics import project

        weight *= step(2.0, 0.5, norm(project(C[i], q) - pix))
        w0 = w * weight * k * 60.0 * gain / (1.0 + np.abs(r) * 5.3)
        target = r - a * n[:, 0] / n[:, 1] - b * n[:, 2] / n[:, 1]
        if store:
            out[name] = np.c_[q, pix, r, w0]
        if diag:
            k = w0 > 3.22
            if np.sum(k):
                print(
                    "reflect",
                    name,
                    "n",
                    k.sum(),
                    "RMS",
                    np.sqrt(np.mean(r[k] ** 2)).round(4),
                    "range",
                    np.percentile(r[k], [5, 95]).round(4),
                )
        if s is not None:
            s.slope(x, z, a, b, target, w0, "paint " + name)
    if store:
        return out


def smooth(s):
    # One reflection should bend continuously across the panel. Increase
    # the bending penalty far from the flare, preserving the small lip radius.
    def local(u, v, x, z):
        d = np.hypot(x - 3911.0, z - 366.0) - 398.0
        w = (
            step(4040.0, 4270.0, x)
            * step(4595.0, 4538.0, x)
            * step(730.0, 832.0, z)
            * step(993.0, 937.0, z)
        )
        w *= step(85.0, 155.0, d)
        return 1.0 + w * (1.37 if u + v == 2 else 4.21)

    s.adjust = local


def horizon(s):
    # At the shoulder the reflected wall extends across the top of the wheel.
    x = ls(140, 3935.0, 4555.0)
    v = step(4028.0, 4220.0, x) * step(4566.0, 4490.0, x)
    for d, k, weight in [
        (-10, -0.159, 41.0),
        (-18, -0.154, 46.0),
        (-28, -0.145, 43.0),
        (-39, -0.134, 37.0),
        (-61, -0.115, 28.0),
        (-98, -0.084, 13.0),
    ]:
        z = S.crown(x)[:, 2] + d
        f = v * step(115.0, 179.0, S.arches[1].nearest(uv(x, z))[-1])
        s.slope(x, z, 0.0, 1.0, k, weight * f, "window bearing")
        s.slope(
            x,
            z,
            1.0,
            0.0,
            -0.058 - 0.041 * step(4138.0, 4539.0, x),
            weight * f * 0.56,
            "window rake",
        )


if __name__ == "__main__":
    import quarters

    d = quarters.data()
    print("Current")
    refit(None, d, diag=True)
