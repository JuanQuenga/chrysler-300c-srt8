"""Allocate extra camera samples along narrow, geometrically predicted
specular highlights. An initial deterministic survey finds places where
a single pixel can span a large range of reflected directions. The second
pass is still Cycles, using the same scene, camera, lights and materials.
No comparison photograph or reference mask participates in either pass.
"""

from quick import *
from scipy.ndimage import label, find_objects, maximum_filter
from optics import depth
import argparse

# Body paint, clear covers, and brightwork that will return a sharp sun.
keys = set(
    "red headLens lens tailColorless tailRed chrome bright beltChrome alloy markerCover glass rglass sun surround mirror".split()
)


class Sites:
    def __init__(self, src, materials=keys):
        model = read_model(src)
        scene = list(model.scene())
        self.shadow = Tracer([part for part in scene if library[part[1]].alpha > 0.6], shade=False)
        self.glass = Tracer([part for part in scene if part[1] in ("glass", "rglass", "sun")])
        self.faces = []
        for name, mat, v, f, n, d in scene:
            if mat not in materials:
                continue
            self.faces.append((name, mat, v, f, n))

    def points(self, c, solar):
        o = position(c).astype("f")
        result = []
        kind = []
        for name, mat, v, f, n in self.faces:
            # Bound the half-vector mismatch component by component. This generous
            # pass includes solutions inside a triangle even with dark vertices.
            tol = 0.009 if mat == "red" else 0.006
            H = unit(unit(o - v) + solar)
            if mat == "red" and name.startswith(("Deck lid", "Hood")):
                # A ray may also reach the sun after a second reflection in a screen.
                # Sample the true glass normals at the hit. No prescribed glint pixels.
                towards = unit(o - v)
                r = 2 * col(dot(towards, n)) * n - towards
                yes = (
                    (dot(towards, n) > 0.02)
                    & (r[:, 2] > 0.03)
                    & (r[:, 2] < 0.68)
                    & (depth(c, v) > 70.0)
                )
                I = np.flatnonzero(yes)
                if len(I):
                    raysout = self.glass.scene.run(
                        v[I].copy(), r[I].copy(), query="INTERSECT", output=1
                    )
                    for layer in np.unique(raysout["geomID"]):
                        if layer < 0:
                            continue
                        k = raysout["geomID"] == layer
                        jy = I[k]
                        a1 = raysout["u"][k, None]
                        a2 = raysout["v"][k, None]
                        va, vb, vc = self.glass.tris[layer][raysout["primID"][k]].T
                        N = self.glass.norm[layer]
                        g = unit(N[va] * (1.0 - a1 - a2) + N[vb] * a1 + N[vc] * a2)
                        vec = r[jy] - 2 * col(dot(g, r[jy])) * g
                        u = jy[norm(vec - solar) < 0.052]
                        if len(u):
                            result.append(v[u])
                            kind.extend(["Double reflection"] * len(u))
            a = n - H
            if np.any(np.min(a, axis=0) > tol) or np.any(np.max(a, axis=0) < -tol):
                continue
            i, j, k = f.T
            x, y, z = a[i], a[j], a[k]
            use = (np.minimum(np.minimum(x, y), z).max(1) <= tol) & (
                np.maximum(np.maximum(x, y), z).min(1) >= -tol
            )
            if not np.any(use):
                continue
            s = f[use]
            # Closest vector to zero on the normal triangle, with barycentric
            # clipping for glancing solutions just outside a facet.
            ia, ib, ic = s.T
            x, y, z = a[ia], a[ib] - a[ia], a[ic] - a[ia]
            xx = dot(x, y)
            yx = dot(x, z)
            yy = dot(y, y)
            zy = dot(y, z)
            zz = dot(z, z)
            den = np.maximum(yy * zz - zy * zy, 1.0e-18)
            p = clip((zy * yx - zz * xx) / den)
            q = clip((-yx - zy * p) / np.maximum(zz, 1.0e-16))
            p = clip((-xx - zy * q) / np.maximum(yy, 1.0e-16))
            total = np.maximum(p + q, 1.0)
            p /= total
            q /= total
            loc = v[ia] * col(1.0 - p - q) + v[ib] * col(p) + v[ic] * col(q)
            err = norm(x + col(p) * y + col(q) * z)
            accepted = (err < tol) & (depth(c, loc) > 40.0) & (dot(unit(o - loc), H[ia]) > 0.05)
            if not accepted.any():
                continue
            result.append(loc[accepted])
            kind.extend([name.split(" · ")[0]] * int(accepted.sum()))
        if not result:
            return np.zeros((0, 2)), []
        p = np.vstack(result)
        v = unit(o - p)
        first = self.shadow.scene.run(o + np.zeros_like(p), -v, query="DISTANCE")
        direct = self.shadow.scene.run(
            p + solar * 0.88, np.broadcast_to(solar, p.shape).copy(), query="DISTANCE"
        )
        vis = (first > norm(o - p) - 3.28) & (direct > 39000.0)
        return project(c, p[vis], nodist=True), np.asarray(kind)[vis]

    def clusters(self, c, solar, limit=23):
        uv, names = self.points(c, solar)
        if not len(uv):
            return []
        uv = np.rint(uv).astype(int)
        ids = (uv.min(1) > 0) & (uv[:, 0] < 1440) & (uv[:, 1] < 1080)
        u, v = uv[ids].T
        mask = np.zeros((1080, 1440), np.uint8)
        mask[v, u] = 1
        r = 8
        outlines = cv2.dilate(mask, np.ones((2 * r + 1, 2 * r + 1), "uint8"))
        components, _ = label(outlines)
        obj = find_objects(components)
        found = []
        for j, (y, x) in enumerate(obj):
            num = np.count_nonzero(components[v, u] == j + 1)
            group = sorted(set(names[ids][components[v, u] == j + 1]))
            box = [x.start, y.start, x.stop, y.stop]
            found.append((num, box, group))
        return [(b, group, n) for n, b, group in sorted(found, reverse=True)[:limit]]


def detect(src, ids, save=True, materials=keys):
    d = Sites(src, materials)
    sun = unit(
        np.array(
            [float(os.getenv("SUN_X", "-1.892")), float(os.getenv("SUN_Y", "-.874")), 1.0], "f"
        )
    )
    out = {}
    for i in ids:
        z = d.clusters(C[i], sun)
        out[i] = z
        print(
            i,
            len(z),
            sum((b[2] - b[0]) * (b[3] - b[1]) for b, _, _ in z),
            "px²",
            [(str(k[0])[:13], n, b) for b, k, n in z[:8]],
            flush=True,
        )
    if save:
        (WORK / (src + "-solar.json")).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("ids", nargs="*", type=int)
    p.add_argument("--paint", action="store_true")
    args = p.parse_args()
    detect(args.src, args.ids or range(27), True, {"red"} if args.paint else keys)
