"""Raised insignia, type, reflectors and the trunk panel's high stop lamp."""

from forge import *
from sheet import *
from stern import tx
from brightwork import wing
from shapely.geometry import Polygon
from shapely import symmetric_difference_all, orient_polygons
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from math import radians


def emboss(m, mat, draw, outline, d=0.5, bevel=0.0, holes=(), back=None, sides=None, norm=None):
    # draw(p,depth) returns survey-space coordinates for a two-dimensional stencil.
    if back is None:
        back = 0.0
    p, f = tri(outline, holes, exclusion=0.001)
    q = draw(p, d)
    if norm is not None:
        N = np.broadcast_to(norm, q.shape)
    else:
        N = unit(draw(p, d + 0.01) - q)
    direction = np.sign(
        np.mean(dot(N[f[:, 0]], cross(q[f[:, 1]] - q[f[:, 0]], q[f[:, 2]] - q[f[:, 0]])))
    )
    if direction < 0:
        f = f[:, ::-1]
    m.raw(mat, q, N, f)
    if back == d:
        return
    for i, r in enumerate([outline] + list(holes)):
        a = draw(r, d)
        b = draw(r, back)
        normals = unit(cross(tangents(a, 0, True), a - b))
        iscw = np.sum(r[:, 0] * np.roll(r[:, 1], -1) - r[:, 1] * np.roll(r[:, 0], -1)) < 0
        if iscw != bool(i):
            normals = -normals
        m.bridge(sides or mat, a, b, normals, True)


@lru_cache(maxsize=128)
def glyphs(label, bold=True, italic=False, name="Liberation Sans", reduce=0.0037):
    font = FontProperties(
        family=name, weight="bold" if bold else "regular", style="italic" if italic else "normal"
    )
    path = TextPath((0.0, 0.0), label, prop=font, size=45)
    b = path.get_extents()
    ctr = (b.p0 + b.p1) / 2
    size = b.p1 - b.p0
    contours = [Polygon((s[:-1] - ctr) / size).buffer(0) for s in path.to_polygons() if len(s) > 3]
    if not contours:
        return []
    result = symmetric_difference_all(contours)
    out = []
    for p in result.geoms if result.geom_type == "MultiPolygon" else [result]:
        p = orient_polygons(p.simplify(reduce))
        if p.area > 1e-7:
            out.append(
                (np.array(p.exterior.coords[:-1]), [np.array(h.coords[:-1]) for h in p.interiors])
            )
    return out


def lettering(
    m,
    mat,
    draw,
    label,
    w,
    h,
    depth=0.35,
    base=0.0,
    center=(0.0, 0.0),
    bold=True,
    italic=False,
    name="Liberation Sans",
    reduce=0.0037,
    sides=None,
):
    def place(r):
        return r * [w, h] + center

    for a, b in glyphs(label, bold, italic, name, reduce):
        q = place(a)
        r = [place(h) for h in b]
        emboss(m, mat, draw, q, depth, holes=r, back=base, sides=sides)


def flat(p, n, up=Z):
    a, b, c = axes(n, up)

    def project(coords, d):
        return flatloop(p, a, b, coords) + c * d

    return project


S = np.array(
    [
        [20, 91],
        [34, 76],
        [128, 76],
        [136, 74],
        [135, 72],
        [95, 62],
        [84, 59],
        [76, 54],
        [75, 49],
        [79, 44],
        [85, 38],
        [100, 32],
        [120, 30],
        [253, 30],
        [242, 43],
        [232, 47],
        [164, 47],
        [153, 50],
        [154, 53],
        [185, 60],
        [199, 65],
        [208, 72],
        [209, 82],
        [204, 87],
        [195, 91],
        [182, 92],
    ]
)
R = np.array(
    [
        [213, 92],
        [265, 39],
        [276, 32],
        [285, 31],
        [392, 31],
        [411, 33],
        [419, 39],
        [418, 47],
        [396, 69],
        [378, 80],
        [354, 84],
        [350, 86],
        [382, 120],
        [342, 120],
        [292, 71],
        [346, 71],
        [369, 53],
        [366, 49],
        [311, 49],
        [304, 52],
        [265, 91],
        [259, 93],
    ]
)
T = np.array(
    [
        [423, 49],
        [437, 32],
        [608, 32],
        [594, 48],
        [586, 50],
        [544, 50],
        [503, 91],
        [496, 94],
        [451, 94],
        [492, 49],
    ]
)
eight = np.array(
    [
        [657, 109],
        [651, 105],
        [655, 97],
        [677, 76],
        [691, 72],
        [693, 60],
        [710, 44],
        [720, 41],
        [745, 37],
        [826, 37],
        [846, 41],
        [849, 47],
        [847, 53],
        [834, 67],
        [820, 73],
        [817, 82],
        [802, 100],
        [785, 108],
        [768, 110],
    ]
)
E0 = np.array(
    [[698, 96], [697, 90], [711, 81], [720, 79], [766, 79], [769, 83], [761, 92], [751, 96]]
)
E1 = np.array(
    [[729, 67], [730, 61], [742, 54], [750, 53], [792, 53], [795, 57], [791, 62], [783, 67]]
)


def badge(m):
    import tagart

    tagart.build(m)


def highstop(m):
    def mount(p, d):
        return tx(p[:, 0], 1073.15 + p[:, 1]) + unit(np.array([1.0, 0, 0.095])) * d

    r = splitline(rounds(221.0, 27.3, 8.5, 10), 5.5, True)
    emboss(m, "gap", mount, r, 1.36, back=-1.0)
    r = splitline(rounds(211.0, 22.8, 6.0, 10), 5.0, True)
    emboss(m, "wine", mount, r, 1.92, back=1.23)
    for k in range(17):
        u = (k - 8) * 11.46
        a = mount(np.array([[u, 0]]), 2.05)[0]
        x = unit([1.0, u * 0.00039, 0.096])
        m.spin(
            "darkCell",
            a,
            x,
            [(5.4, -1), (5.7, 0.4), (4.86, 2.0), (3.7, 2.5), (2.64, 1.68), (0.0, 0.0)],
            16,
            x,
        )
        m.cylinder("ruby", a, x, 2.15, 2.24, 16, 0.54)
    r = splitline(rounds(209.0, 22.0, 5.89, 10), 5.0, True)

    def lens(q):
        return mount(q, 5.08)

    sheet(m, "film", lens, r, density=3.0, hint=X)
    m.bridge("ruby", lens(r), mount(r, 1.85), X, True)
    # Columnar ribs on the inboard side of the translucent cover
    for u in ls(95, -99.1, 99.1):
        lo = 7.96 - 2.19 * step(89.0, 100.0, abs(u))
        pts = mount(np.array([[u, -lo], [u, lo]]), 4.64)
        m.tube("wine", pts, 0.32, 4, axis=X)
    m.tube("ruby", mount(r, 4.6), 0.82, 5, True, axis=X)


def build(m):
    with m.group("Chrysler rear badge"):
        wing(m, [4849.8, 0.0, 969.0], [1.0, 0.0, 0.335], rear=True)
    with m.group("SRT8 rear badge"):
        badge(m)
    with m.group("High mount stop lamp"):
        highstop(m)


if __name__ == "__main__":
    from quick import read_model

    m = read_model("lamps")
    build(m)
    m.audit()
    m.save(WORK / "rear.pkl")
