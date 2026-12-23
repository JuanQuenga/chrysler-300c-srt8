"""Final die compensation for the nose and the two front wings.

The same coordinate change is applied to the mating flanges and the gaps, to
ensure that each seam still has coincident edges. The Jacobian transports the
actual normal field, including the baked radius on each rolled or hemmed edge.
"""

from forge import *
from sides import hedge
from quick import read_model
from functools import lru_cache

surface_groups = (
    "Front fascia",
    "Front wing",
    "Rocker cladding",
    "Arch returns",
    "Front splash shield",
    "Hood",
    "Grille support",
    "Headlamp",
    "Brake inlet",
    "Fog lamp",
)


def lens_adjustment(p):
    # Gaussian control field from lamptrace.fit, fitted to the paint-to-lens
    # transition in the walkaround. Hold the surround, hood and fender together.
    x, y, z = split(p)
    y = abs(y)
    mask = (x > 100.0) & (x < 505.0) & (y > 337.0) & (y < 936.0) & (z > 542.0) & (z < 913.0)
    f = np.zeros_like(p)
    a, b, c = x[mask], y[mask], z[mask]
    controls = np.array(
        [
            [427, 714, 69, 131],
            [420, 638, 75, 65],
            [430, 772, 66, 52],
            [532, 636, 84, 62],
            [564, 783, 106, 59],
            [667, 793, 72, 83],
            [687, 612, 84, 64],
            [750, 665, 70, 48],
            [765, 683, 68, 64],
            [742, 752, 70, 71],
            [719, 781, 87, 47],
            [740, 718, 83, 84],
        ]
    )
    response = np.array(
        [
            [5.5, -3.7, 0.0],
            [-2.1, -0.1, 0.2],
            [1.4, 3.4, -1.7],
            [-0.1, -0.1, -1.7],
            [-0.5, 0.0, -1.4],
            [0.8, 1.2, 1.1],
            [-3.7, -1.0, 0.7],
            [-5.2, -3.9, 4.6],
            [-6.7, -1.3, -0.9],
            [15.7, 0.8, -1.1],
            [-4.3, -3.4, -2.2],
            [-2.4, 0.7, 0.8],
        ]
    )
    pol = np.stack([gauss((b - j) / w) * gauss((c - k) / h) for j, k, w, h in controls], -1)
    weight = (
        step(100.0, 167.0, a)
        * smoother(505.0, 304.0, a)
        * step(337.0, 412.0, b)
        * step(936.0, 821.0, b)
        * step(542.0, 611.0, c)
        * step(913.0, 805.0, c)
    )
    f[mask] = col(weight) * (pol @ response)
    f[..., 1] *= np.sign(p[..., 1])
    return f


def uncompensated(p):
    x, y, z = split(p)
    a = abs(y)
    # In the silhouette from either side of the front, the skin below the
    # marker turns out more quickly than the nose. Hold the lamp and the
    # upper surface of the marker. Preserve the center line and basket.
    r = step(82.0, 194.0, x) * step(405.0, 226.0, x)
    lip = step(588.0, 746.0, a)
    yd = (14.85 * step(281.0, 443.0, z) - 11.93 * step(563.0, 688.0, z)) * r * lip
    # A relieved step hides underneath the wraparound trim. The outer
    # carrier seats onto this narrow land without cutting into the paint.
    yd -= (
        11.6
        * step(161.0, 254.0, x)
        * step(387.0, 305.0, x)
        * step(419.0, 493.0, z)
        * step(684.0, 560.0, z)
        * lip
    )
    yd += 2.27 * step(368.0, 417.0, x) * step(544.0, 467.0, x) * gauss((z - 463.0) / 101.0) * lip
    yd += 4.61 * gauss((x - 256.0) / 108.0) * gauss((z - 609.0) / 95.0) * step(640.0, 745.0, a)
    yd -= 1.61 * gauss((x - 268.0) / 116.0) * step(311.0, 175.0, z) * lip
    # Little change at the hem tangent, flaring out at its lower turn.
    center = step(175.0, 447.0, x) * step(1327.0, 671.0, x)
    relief = step(199.0, 526.0, z) * 0.46 + 0.54 * step(451.0, 653.0, z)
    u = x.clip(269.0, 1428.0)
    yh, h = split(hedge(u))
    d = a - yh
    wing = step(-0.5, 91.0, d) * step(160.0, 338.0, z)
    yd += center * (5.8 + 3.33 * step(571.0, 686.0, z)) * relief * wing
    yd += (
        step(295.0, 431.0, x)
        * step(1267.0, 942.0, x)
        * step(868.0, 926.0, a)
        * 2.03
        * step(837.0, 690.0, z)
    )
    # The top face between the shut line and the flare is shallower than
    # the first loft. Raise it without moving the measured hood edge.
    st = step(260.0, 362.0, x) * step(973.0, 411.0, x)
    st *= step(h - 149.0, h - 45.0, z)
    dist = np.maximum(d, 0.0)
    ramp = (1.0 - np.exp(-dist / 63.1)) * smoother(212.0, 77.0, dist)
    zd = (18.85 + 1.51 * gauss((x - 402.0) / 91.0)) * st * ramp
    # Roll the leading end of the blade as it wraps around to the front tire.
    xd = 2.7 * gauss((a - 576.0) / 162.0) * step(329.0, 186.0, z) * step(178.0, 98.0, x)
    new = p + xyz(xd, np.sign(y) * yd, zd)
    return new + lens_adjustment(new)


def sweep(p):
    """Ease the shared edge at the bumper corner back by two millimetres.

    The face under the lamp has to round into the fender over about 100 mm. The
    change starts and ends behind the guard strip and at the foot of the lens.
    """
    x, y, z = split(p)
    amount = 2.2 * step(492.0, 556.0, z) * step(686.0, 636.0, z)
    amount = amount * gauss((x - 266.0) / 27.0) * step(728.0, 768.0, abs(y))
    return p - Y * col(amount * np.sign(y))


def corr(p):
    from wrapdie import correct

    return sweep(correct(uncompensated(p)))


def selected(m):
    for q in m.items:
        if q.group.startswith(surface_groups):
            f = (q.v[:, 0] < 1410.0) & (abs(q.v[:, 1]) > 275.0)
            if f.any():
                yield q, f


def adjust(m, fn=corr):
    if getattr(m, "foreform", False):
        raise ValueError("already formed")
    items = list(selected(m))
    if not items:
        return
    p = np.concatenate([q.v[f] for q, f in items]).astype("d")
    n = np.concatenate([q.n[f] for q, f in items]).astype("d")
    out = fn(p)
    a, b, c = [(fn(p + 0.04 * v) - fn(p - 0.04 * v)) / 0.08 for v in [X, Y, Z]]
    jac = dot(a, cross(b, c))
    if np.min(jac) < 0.3:
        raise ValueError("punch folded", np.min(jac), p[np.argmin(jac)])
    g = unit(n[:, :1] * cross(b, c) + n[:, 1:2] * cross(c, a) + n[:, 2:] * cross(a, b))
    start = 0
    for q, f in items:
        end = start + np.count_nonzero(f)
        q.v[f] = out[start:end]
        q.n[f] = g[start:end]
        start = end
    if fn is corr:
        from headglass import form

        form(m)
    m.foreform = True


if __name__ == "__main__":
    m = read_model(sys.argv[1])
    adjust(m)
    V = np.vstack([q.v[f] for q, f in selected(m)])
    print("front max y", V[np.argmax(V[:, 1])])
    m.save(WORK / (sys.argv[2] + ".pkl"))
