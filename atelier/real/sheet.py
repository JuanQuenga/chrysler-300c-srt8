"""Trimmed automotive panels on a shared parametric surface. Coordinates in mm."""

from forge import *
import triangle, shapely
from shapely.geometry import Polygon
from scipy.spatial import cKDTree


def uniq(P, spacing=0.03):
    p = np.asarray(P)
    return p[np.r_[True, norm(np.diff(p, axis=0)) > spacing]]


def polyline(*paths):
    p = uniq(np.vstack(paths))
    return p[:-1] if norm(p[-1] - p[0]) < 0.02 else p


def edge_indices(n):
    t = np.arange(n, dtype="i")
    return np.stack([t, np.roll(t, -1)], 1)


def tri(outer, inner=(), points=None, density=None, exclusion=0.45):
    holes = []
    paths = []
    segments = []
    offset = 0
    for i, row in enumerate([outer] + list(inner)):
        p = polyline(np.asarray(row, float))
        if len(p) < 3:
            raise ValueError("too few vertices")
        if i:
            m = Polygon(p).representative_point()
            holes.append([m.x, m.y])
        paths.append(p)
        segments.append(edge_indices(len(p)) + offset)
        offset += len(p)
    v = np.vstack(paths)
    if density is not None or points is not None:
        poly = Polygon(paths[0], paths[1:])
        if not poly.is_valid:
            raise ValueError(shapely.is_valid_reason(poly))
        samples = []
        if points is not None:
            samples.append(np.vstack(points))
        if density:
            x, y, X, Y = poly.bounds
            u, w = np.meshgrid(
                np.arange(x + density * 0.39, X, density),
                np.arange(y + density * 0.23, Y, density * 0.89),
            )
            u[::2] += density * 0.5
            samples.append(uv(u.ravel(), w.ravel()))
        allpts = np.vstack(samples)
        b = allpts[shapely.contains_xy(poly, allpts[:, 0], allpts[:, 1])]
        b = b[cKDTree(v).query(b)[0] > exclusion]
        if len(b):
            b = b[np.unique(np.round(b / exclusion).astype("i"), axis=0, return_index=True)[1]]
            v = np.vstack([v, b])
    data = {"vertices": np.asarray(v, "d"), "segments": np.vstack(segments)}
    if len(holes):
        data["holes"] = holes
    t = triangle.triangulate(data, "pQ")
    if "triangles" not in t:
        raise ValueError("degenerate domain")
    return t["vertices"], t["triangles"]


def surface_normal(field, p, e=0.04):
    a = field(p + [e, 0]) - field(p - [e, 0])
    b = field(p + [0, e]) - field(p - [0, e])
    return unit(cross(a, b))


def sheet(m, mat, field, outer, inner=(), points=None, density=None, hint=None, exclusion=0.45):
    P, F = tri(outer, inner, points, density, exclusion)
    return m.raw(mat, field(P), surface_normal(field, P), F, hint)


def offset_line(p, w, loop=False):
    t = tangents(p, 0, loop)
    return p + t[:, ::-1] * [-1, 1] * col(w)


def splitline(p, maxstep=5.5, loop=False):
    if loop:
        p = np.vstack([p, p[0]])
    n = np.maximum(1, np.ceil(norm(np.diff(p, axis=0)) / maxstep).astype(int))
    j = np.repeat(np.arange(len(n)), n)
    k = (np.arange(len(j)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)) / n[j]
    q = mix(p[j], p[j + 1], k)
    return q if loop else np.vstack([q, p[-1]])


class Crease:
    def __init__(self, p, w=3.65, rounding=1.8, depth=3, closed=False):
        self.points = p
        self.closed = closed
        self.k = ls(1 + max(len(p), int(norm(np.diff(p, axis=0)).sum() / 0.7)))
        self.F = cubic(
            np.vstack([p, p[0]]) if closed else p, bc="periodic" if closed else "natural"
        )
        self.tree = cKDTree(self.F(self.k))
        self.half = w / 2
        self.radius = rounding
        self.depth = depth
        self.offset = self.half + np.array(
            [-0.77, -0.408, -0.11, 0.09, 0.26, 0.54, 0.875, 1.22, 1.61, 2.14, 4.37]
        )
        self.profile = PchipInterpolator(
            np.r_[0.0, self.offset],
            np.r_[
                depth,
                depth,
                depth * 0.974,
                depth * 0.682,
                1.51,
                0.951,
                0.578,
                0.307,
                0.126,
                0.023,
                0.0,
                0.0,
            ],
        )

    def guides(self):
        # Extra rail vertices across the shoulder, where the sheet rolls into the belt.
        t = ls(1 + int(norm(np.diff(self.points, axis=0)).sum() / 3.405), loop=self.closed)
        p = self.F(t)
        tangent = unit(self.F(t, 1))
        return [
            p + tangent[:, ::-1] * [-1.0, 1.0] * d for d in np.r_[0.0, self.offset, -self.offset]
        ]

    def distance(self, q):
        dist, index = self.tree.query(q, distance_upper_bound=8.5)
        ok = dist < 8.0
        t = self.k[index[ok]]
        dir = self.F(t, 1)
        d = q[ok] - self.F(t)
        uv = t + dot(dir, d) / dot(dir, dir)
        dist[ok] = norm(q[ok] - self.F(uv))
        return dist

    def __call__(self, q):
        d = self.distance(q)
        return self.profile(np.minimum(d, self.offset[-1]))


def grooved(m, mat, field, P, F, creases, hint=None, order=None):
    def pnormal(v):
        normal = surface_normal(field, v)
        return normal * (1 if dot(np.mean(normal, axis=0), hint) > 0 else -1)

    def evaluate(pts):
        normal = pnormal(pts)
        cut = np.zeros(len(pts))
        for groove in creases:
            cut = np.maximum(cut, groove(pts))
        return field(pts) - normal * cut[:, None]

    # Process only the vertices surrounding each reveal
    sel = np.zeros(len(P), bool)
    for groove in creases:
        sel |= groove.distance(P) < 7
    v = field(P)
    n = surface_normal(field, P)
    if sel.any():
        v[sel] = evaluate(P[sel])
        n[sel] = surface_normal(evaluate, P[sel], 0.042)
    gaps = np.zeros(len(F), bool)
    Q = np.mean(P[F], axis=1)
    for groove in creases:
        gaps |= groove.distance(Q) < groove.half - 0.11
    if order is None:
        order = lambda q: np.zeros(len(q), dtype=int)
    g = order(Q)
    for i in np.unique(g):
        for mask, material in [((g == i) & ~gaps, mat), ((g == i) & gaps, "gap")]:
            if not np.any(mask):
                continue
            idx, faces = np.unique(F[mask], return_inverse=True)
            with m.group(str(i) if i else m.g):
                m.raw(material, v[idx], n[idx], faces.reshape(-1, 3).astype("i"), hint)


def tracked_domain(outer, points, creases, density=13.0):
    """Constrain all panel offsets in a noded straight-line graph before triangulating.
    A small triangle cannot wander across a door gap or cut into the quarter return.
    """
    ring = polyline(outer)
    poly = Polygon(ring)
    if not poly.is_valid:
        raise ValueError(shapely.is_valid_reason(poly))
    lines = [poly.exterior]
    for c in creases:
        for path in c.guides():
            if c.closed:
                path = np.vstack([path, path[:1]])
            else:
                d = unit(path[[0, -1]] - path[[1, -2]])
                path = np.vstack([path[0] + d[0] * 26, path, path[-1] + d[1] * 26])
            lines.append(shapely.LineString(path))
    # Node the untrimmed rails first. This inserts matching vertices on the
    # boundary even for cuts which end part way along an existing edge.
    split = shapely.node(shapely.MultiLineString(lines))
    es = []
    for line in split.geoms:
        q = np.array(line.coords)
        es.append(np.stack([q[:-1], q[1:]], axis=1))
    e = np.concatenate(es)
    mid = e.mean(1)
    e = e[shapely.contains_xy(poly.buffer(0.001), mid[:, 0], mid[:, 1])]
    # Vertices close to a through-end are welded once, preserving connectivity.
    p, idc, idx = np.unique(
        np.round(e.reshape(-1, 2), 5), axis=0, return_index=True, return_inverse=True
    )
    v = e.reshape(-1, 2)[idc]
    u = idx.reshape((-1, 2))
    u = u[u[:, 0] != u[:, 1]]
    vtree = cKDTree(v)
    x0, z0, x1, z1 = poly.bounds
    x, z = np.meshgrid(
        np.arange(x0 + density * 0.39, x1, density),
        np.arange(z0 + density * 0.23, z1, density * 0.866),
    )
    x[::2] += density * 0.5
    b = np.vstack(points + [uv(x.ravel(), z.ravel())])
    b = b[shapely.contains_xy(poly, b[:, 0], b[:, 1])]
    for c in creases:
        b = b[c.distance(b) > 6.86]
    b = b[vtree.query(b)[0] > 0.34]
    b = b[np.unique(np.round(b / 0.37).astype("i"), axis=0, return_index=True)[1]]
    r = triangle.triangulate({"vertices": np.vstack([v, b]), "segments": u.astype("i")}, "pQ")
    if "triangles" not in r:
        raise ValueError("domain could not be triangulated")
    return r["vertices"], r["triangles"]
