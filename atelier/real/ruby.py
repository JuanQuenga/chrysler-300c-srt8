"""2010 North American clusters. Real cover edges couple to three body panels."""

from forge import *
from sheet import *
from lamps import lamp
from fascia import band
from stern import tx, lens_shoulder, deck, REVEAL

SLITS = [(752.0, 776.9), (798.1, 821.7)]
OUT = [0.069, 0.709]


def surface(u, h, r=0):
    q = lamp(u, (h - 733.0) / 330.0)
    if np.isscalar(r) and not r:
        return q
    n = unit(normal(lamp, u, (h - 733.0) / 330.0))
    return q - col(r) * n


def cap(u, v):
    # Parametrise by the measured width of the lens instead of the knot of its
    # optics. This keeps the outer vertex of the triangular patch well behaved.
    u, v = np.broadcast_arrays(u, v)
    L = lamp(u, 1.0)
    t = (L[..., 1] - 665.5) / (lamp(1.0, 1.0)[1] - 665.5)
    a = lens_shoulder(t)
    r = deck(1.0, linear(REVEAL, 1.0, v)) - mix(deck(1.0, REVEAL), lamp(0.0, 1.0), v)
    return mix(a, L, v) + r * col(1 - t) + Z * col((1 - t) * (v - v * v) * 0.8)


def caplamp(m, grid):
    # Polycarbonate returns around the top corner. Small, visibly rounded
    # exterior bevel and inner fillet meet the vertical cover at its last ring.
    u = grid[grid < 0.981]
    v = seq(ls(15, 0.0, 1.0), [0.006, 0.015, 0.029, 0.043, 0.947, 0.982, 0.994])
    a, b = params(u, v)
    h = cap(a, b)
    # Reveal at the deck lid and in the edge of the quarter.
    j = step(0.087, 0.0, a)
    t = step(0.069, 0.0, b)
    h += col(step(0.61, 0.0, a) * 2.71) * (Y - 0.066 * X)
    h += col((1.0 - a) * 1.86) * X
    h -= col(1.47 * j + 1.39 * t + 0.51 * step(0.85, 1.0, a)) * Z
    f = lamp(u, 1.0)
    n = normal(lamp, u, 1.0)
    e = step(0.02, 0, u) + step(0.981, 1, u)
    o = f - n * col(1.12 * (1.0 + e))
    i = f - n * col(2.68 + 0.76 * e)
    # Rounded end starts 2.3 mm in from the front face. Inset increases at
    # the corner shared with the trunk. Keep this below the rolled joint.
    T = unit(np.c_[n[:, :2], np.zeros(len(n))])
    inner = h - 1.89 * Z
    for q, d, L, r, mat in [(h, o, 1.21, 2.46, "tailRed"), (inner, i, -0.42, 1.41, "tailLiner")]:
        start = d + L * Z - T * r
        q += step(0.0, 1.0, b)[..., None] * (start - q[:, -1])[:, None]
        hint = Z if mat == "tailRed" else -Z
        m.grid(mat, q, hint)
        w = ls(7, 0.0, pi / 2)
        turn = d[:, None] + col((1.0 - sin(w))) * col(-r) * T[:, None] + col(cos(w)) * Z * L
        if L <= 0:
            turn = mix(start[:, None], d[:, None], ls(6))
        m.grid(mat, turn, hint)
    m.bridge("tailRed", h[:, 0], inner[:, 0], -X)
    m.bridge("tailRed", h[0], inner[0], -Y)
    m.bridge("tailRed", h[-1], inner[-1], Y)
    # Red acrylic flange, stepped on three sides around the reflective insert.
    backing = h - Z * col(6.8 + 2.5 * step(0.5, 0.22, a + b))
    m.grid("ruby", backing, Z)
    m.band("ruby", backing[:, 0], -6.0 * Z, -X)
    m.band("ruby", backing[0], -6.0 * Z, -Y)
    m.tube("rubyEdge", cap(ls(18, 0.064, 0.851), 0.114) - 3.8 * Z, 1.19, 8)
    m.tube("rubyEdge", cap(0.126, ls(18, 0.086, 0.927)) - 4.1 * Z, 1.0, 7)
    # Top window in the backing above the parabolic bowl.
    profile = np.array(
        [
            [4644.3, 671.0, 1062.8],
            [4679.0, 674.0, 1062.1],
            [4685.0, 678.0, 1061.7],
            [4686.0, 682.0, 1061.1],
            [4677.0, 694.0, 1059.7],
            [4651.0, 714.0, 1058.5],
            [4645.0, 714.0, 1059.0],
            [4644.0, 708.0, 1059.3],
        ]
    )
    m.tube("rubyFoil", subdiv(profile, closed=True, k=2), 1.18, 8, closed=True, axis=Z)


def hood(m):
    # One continuous cover, in which the two clear sections have no air gap.
    a = seq(
        ls(67), ls(15, 0.747, 0.795), ls(57, 0.052, 0.718), OUT, [0.006, 0.015, 0.024, 0.98, 0.992]
    )
    b = seq(
        ls(63, 733, 1063),
        ls(32, 1016.0, 1063.0),
        ls(17, 942, 960),
        [734.8, 737.0, 741.0, 777.0, 805.0, 941.0, 951.0, 957.0, 1061.0, 1059.0],
        np.ravel(SLITS),
    )
    for j, (h0, h1) in enumerate(
        [(733, SLITS[0][0]), SLITS[0], (SLITS[0][1], SLITS[1][0]), SLITS[1], (SLITS[1][1], 1063)]
    ):
        for k, (u0, u1) in enumerate([(0.0, OUT[0]), OUT, (OUT[1], 1.0)]):
            s, t = params(a[(a >= u0) & (a <= u1)], b[(b >= h0) & (b <= h1)])
            v = (t - 733.0) / 330.0
            q = lamp(s, v)
            n = normal(lamp, s, v)
            z = step(0.02, 0, s) + step(0.981, 1, s) + step(741.0, 733.0, t) + step(1056, 1063, t)
            clear = j in (1, 3) and k == 1
            p = m.grid("tailColorless" if clear else "tailRed", q - n * col(1.12 * z), X + Y, N=n)
            m.grid("tailLiner", q - n * col(1.92 + 0.76 * z), -X - Y, N=-n)
    u, v = params(a, (b - 733.0) / 330.0)
    q = lamp(u, v)
    n = normal(lamp, u, v)
    rim = np.concatenate([q[:, 0], q[-1, 1:], q[-2::-1, -1], q[0, -2:0:-1]])
    N = np.concatenate([n[:, 0], n[-1, 1:], n[-2::-1, -1], n[0, -2:0:-1]])
    caplamp(m, a)
    # Fold the seal back under the cap instead of outlining the lens in black.
    z = step(1058.0, 1060.9, rim[:, 2])
    rim = rim - col(z) * (14.64 * N + 1.52 * Z)
    # The outer seal seats the acrylic on the housing. The back contracts all
    # the way into the body rather than extending beyond the lower lens corner.
    keep = np.where((norm(np.roll(rim, 1, axis=0) - rim) > 0.93))[0]
    m.tube("gap", rim[keep], (1.28 - z * 0.92)[keep], 8, closed=True)
    inner = unit(np.array([4719.0, 728.0, 892.0]) - rim)
    inside0 = rim + 3.1 * inner - N * 1.4

    # A crimped end cannot turn through a radius smaller than its section.
    # Round the inside flanges near the tight trunk corner before sweeping.
    def seal(p):
        q = p[keep].copy()
        for _ in range(3):
            j = col(step(1043.0, 1055.0, q[:, 2]) * step(694.0, 664.0, q[:, 1]))
            q += 0.237 * j * (np.roll(q, -1, axis=0) + np.roll(q, 1, axis=0) - 2.0 * q)
        return q

    m.tube("ruby", seal(inside0), 1.67, 7, closed=True)
    m.tube("reflectorCase", seal(rim + 5.7 * inner - N * 3.41), 1.57, 6, closed=True)

    def casing(r):
        return xyz(
            4614.0 - 0.135 * (r[..., 1] - 732.0) + 0.031 * (r[..., 2] - 893.0),
            710.0 + 0.413 * (r[..., 1] - 728.0),
            895.0 + 0.625 * (r[..., 2] - 895.0),
        )

    # Injection-moulded return on the edge, a red seal, then the bucket.
    inneredge = rim + inner * 6.25 - N * 4.4
    baseedge = casing(rim)
    band(m, "ruby", [rim - 0.4 * N, inside0, inneredge], True, inner)
    band(m, "reflectorCase", [inneredge, inneredge * 0.84 + 0.16 * baseedge, baseedge], True, inner)
    m.grid("black", casing(q), -X - Y)
    # The lights share a plated surround. The openings are real cutouts.
    from optics_rear import reflector_panel

    reflector_panel(m)
    for u in [0.032, 0.045, 0.725, 0.751]:
        h = ls(37, 743.0, 927.0 if u > 0.5 else 1042.0)
        m.tube("ruby", surface(u, h, 6.6), 1.1, 6, axis=X)
    # Recessed upper rim and the tiny breather in the top of the moulding
    u = ls(27, 0.098, 0.885)
    for h, d in [(1051.0, 15.5), (1056.0, 5.8)]:
        m.tube("rubyEdge" if h > 1052 else "hotFoil", surface(u, h, d), 0.451, 6)
    p = surface(0.403, 1054.7, 7.6)
    m.cylinder("darkCell", p, X, 2.03, 1.93, 16, 0.32)
    m.cylinder("ruby", p + 1.86 * X, X, 0.91, 0.16, 16)


def build(m):
    with m.mirror():
        with m.group("Tail lamp"):
            from optics_rear import surfaces

            hood(m)
            surfaces(m, SLITS, OUT)
    from moulding import legends

    for s, k in [(1, " RH"), (-1, " LH")]:
        with m.group("Tail lamp" + k):
            legends(m, s)


if __name__ == "__main__":
    from quick import read_model

    m = read_model("tail")
    build(m)
    m.audit()
    m.save(WORK / "lamps.pkl")
