"""Hood, folded leading edge, stepped upper bumper and cowl panels."""

from forge import *
from nose import (
    seam,
    hi,
    lo,
    grille,
    Gs,
    inside,
    shelf,
    bumper,
    FZ,
    G0k,
    HITOP,
    HILOW,
    nose_top,
    head,
    lampsight,
)
from sides import HEDGE, hedge, top, side, FR
from canopy import wind, sill
from draft import issue
from sheet import *
from forming import hood, section, cowl as aftHood, character, jet, valley, rise, lead


def hood_grid(t):
    # Align longitudinal strips with the pressed ridges so even sharp highlights stay fair.
    pos, w = valley(t)
    q = section(t)[2]
    a = pos - w * 1.13
    b = pos + w * 1.13
    rails = np.vstack(
        [
            np.broadcast_to(ls(21, 0, 35)[:, None], (21, len(t))),
            linear(35.0, a, ls(54)[1:-1, None]),
            linear(a, b, ls(45)[:, None]),
            linear(b, q - 12.0, ls(39)[1:-1, None]),
            q + ls(9, -12, 0)[:, None],
        ]
    )
    u = rails / q
    p = hood(u, t)
    N = normal(hood, u, t)
    # The surface uses an absolute lateral coordinate. At the mirror plane
    # use the exact symmetry normal, since the two finite samples coincide.
    T = hood(0.0, t + 0.00005) - hood(0.0, t - 0.00005)
    N[0] = unit(cross(Y, T))
    return u, p, N


from channel import rolled as hem, fair


def hoodjoin(m):
    t = segments(0.0, 1, 0.00518, 51, 0.137, 181, 0.87, 39, 1.0)
    u, p, N = hood_grid(t)
    q = p[:, 0]
    # Integrate the front hem into the first station itself. The outer arc
    # ends at the surface tangent, independent of subsequent mesh density.
    ns = -N[:, 1]
    f = p[:, 1] - q
    axis = unit(f - col(dot(f, ns)) * ns)
    reach = dot(axis, f) - 2.27
    a = ls(19, 0.0, pi / 2.0)
    dx = np.r_[-1.007, -1.003, -cos(a)]
    dz = np.r_[6.245, 4.963, 4.13 * (1.0 - sin(a))]
    shell = p[:, 1, None] + axis[:, None] * col(np.outer(reach, dx)) - ns[:, None] * col(dz)[None]
    p = np.concatenate([shell[:, :-1], p[:, 1:]], 1)
    v = gridnorm(p)
    v[:, shell.shape[1] - 1 :] = N[:, 1:]
    m.grid("red", p, Z, N=v)
    bottom = q + X * 3.6 - Z * 7.7
    m.bridge("return", p[:, 0], bottom, -X)
    m.tube("gap", p[-1], 1.65, 9, axis=Z)
    m.band("return", p[-1], -5.0 * Z)
    # Each rear corner turns inward before meeting the cowl.
    d = ls(42, 1269.0, 1428.0)
    a = hood(1.0, (d - 269.0) / 1159.0)
    b = top(d)
    f = mixgrid(a, b, ls(6))
    m.grid("red", f, Z)
    k = ls(29)
    c = ls(92)
    e = mixgrid(aftHood(c), wind(c, 0), k)
    # The fender runs behind this point. A short wing bridges to the foot
    # of the windscreen next to the concealed wiper recess.
    o = top(linear(1428.0, 1566.0, k))
    g = mixgrid(e[-1], o, ls(9))
    m.grid("red", g, Z)
    e[:, :, 2] -= np.outer((1 - c**4), sin(pi * k)) * 23.0
    m.grid("trim", e, Z)
    m.tube("gap", aftHood(c), 2.1, 9)
    # Washer jets
    pt = hood(*jet())
    m.ball("trim", pt + [0, 0, 1.6], [14.9, 9.52, 7.65], 26, 13)
    m.ball("matte", pt + [10.0, 0, 2.6], [4.4, 5.1, 3.5], 14, 8)


def nose_skirt(knots):
    # Three boundary curves meet around the pressed upper corners of the grille.
    g = grille(knots)
    a = G0k[5]
    b = G0k[8] - 0.014
    w1 = clip(knots / a)
    w2 = clip((knots - a) / (b - a))
    w3 = clip((knots - b) / (Gs - b))
    p = np.where(
        col(knots < a), seam(w1), np.where(col(knots < b), inside(1.0 - w2), shelf(0.0, 1.0 - w3))
    )
    return g, p


def hood_rail():
    a = G0k[5]
    b = G0k[8] - 0.014
    t = segments(0.0, 170, a, 59, b, 32, Gs)
    q, r = nose_skirt(t)
    v = ls(36)
    # Fair the rail over a frame of outer and inner edges. A single
    # surface runs continuously into the deep headlamp pocket.
    f = mixgrid(q, r, v)
    upper = step(a + 0.036, a - 0.088, t)
    late = step(b - 0.013, Gs, t)
    radius = linear(8.4, 4.41, upper) * step(Gs, Gs - 0.045, t)
    bend = xyz(-radius, 7.22 * (1 - upper) * (1 - late), upper * 5.63)
    f += bend[:, None, :] * col(sin(pi * v))[None, :, :]
    f[:, -1] = r
    f = fair(f, t, v)
    # Continue the pressed center spine onto the small bridge above the grille.
    f[0, :, 1] = 0.0
    y = f[..., 1]
    ridge = 1.0 - step(2.0, 17.0, y)
    tan = linear(1.0, 2.4, step(0.0, 0.54, v))
    f += unit(-0.9 * X + 0.435 * Z) * col(2.84 * ridge * (4 * v * (1 - v)))
    return q, r, t, v, f


def nose_cover(m):
    a = G0k[5]
    q, r, t, v, f = hood_rail()
    n = gridnorm(f)
    if n[0, 0, 0] > 0:
        n = -n
    kmax = np.searchsorted(t, a)
    ap = unit(f[: kmax + 1, -2] - f[: kmax + 1, -1])
    lip = hem(r[: kmax + 1], ap, n[: kmax + 1, -1], 1.0)
    window = f[: kmax + 1]
    # Radial lines vary from 76 to 105mm long. Drop to the flange before turning.
    window = np.concatenate([window[:, :-3], lip[:, ::-1]], axis=1)
    WN = gridnorm(window)
    p = m.grid("red", window, -X + 0.175 * Z, N=WN)
    p.n[: window.shape[1], 1] = 0.0
    p.n = unit(p.n)
    m.bridge("gap", lip[:, 0], r[: kmax + 1] + 3.6 * X - 7.7 * Z, Z)
    m.grid("red", f[kmax:], -X + 0.175 * Z)
    # Triangulate the concave end of the fold onto the lamp gasket.
    import mapbox_earcut

    cap = np.vstack([lip[-1], f[kmax, -4:]])
    u, values, basis = np.linalg.svd(cap - cap.mean(0), full_matrices=False)
    tri = mapbox_earcut.triangulate_float64(
        cap @ basis[:2].T, np.array([len(cap)], dtype="uint32")
    ).reshape(-1, 3)
    face = cap[tri]
    normal = unit(cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]))
    m.raw("return", face, np.repeat(normal, 3, axis=0), np.arange(face.size // 3).reshape(-1, 3), Y)
    m.tube("gap", q, 1.38, 7, axis=X)
    m.panel(
        "red",
        shelf,
        seq(ls(130), ls(31, 0.425, 0.515)),
        seq(ls(33), ls(11, 0.222, 0.302), ls(13, 0.575, 0.659)),
        -X + 0.63 * Z,
        True,
    )
    m.tube("gap", shelf(ls(82, 0.0, 0.8), 0), 0.98, 6, axis=Z)


def sight():
    a = ls(120)
    issue(
        {
            (61, 243, 225): lampsight() + [seam(a), hood(1, a), hood(0, a), hood(a, 1)],
            (253, 208, 52): [hood(0.565 + 0.157 * a + 0.045 * sin(a * pi), a)],
        },
        [19, 0, 17, 18, 20, 24],
        "hoodlines",
        (522, 235),
        2,
    )


def build(m):
    with m.mirror(False):
        with m.group("Hood"):
            hoodjoin(m)
        with m.group("Grille support"):
            nose_cover(m)


if __name__ == "__main__":
    from quick import read_model

    sight()
    m = read_model("canopy")
    build(m)
    m.audit()
    m.save(WORK / "hood.pkl")
