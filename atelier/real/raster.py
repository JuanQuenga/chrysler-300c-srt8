"""Unlit geometry and calibrated ray depth. Renderer accepts GLB or millimetre-space PLY."""

from optics import *
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
import trimesh as tm, sys, time
from threadpoolctl import threadpool_limits

cv2.setNumThreads(3)


class Tracer:
    def __init__(self, source, include=None, shade=True):
        self.scene = EmbreeScene()
        self.refs = []
        self.groups = []
        self.norm = []
        self.tris = []
        self.mat = []
        self.objects = []
        if isinstance(source, (str, Path)):
            if str(source).endswith(".ply"):
                self.add(tm.load(source, process=False), name="scan", shade=shade)
            else:
                sys.path.insert(0, "atelier")
                from geometry_io import read

                for name, color, v, f, n, p in read(source):
                    if include and not include(name, color):
                        continue
                    self.add_arrays(v, f, n if shade else None, name, color, p)
        else:
            for name, color, v, f, n, p in source:
                self.add_arrays(v, f, n if shade else None, name, color, p)

    def add(self, m, name="item", shade=True):
        self.add_arrays(
            m.vertices.astype("f"),
            m.faces.astype("i"),
            m.vertex_normals.astype("f") if shade else None,
            name,
            "gray",
            ([0.7, 0.7, 0.7, 1], 0, 0.38),
        )

    def add_arrays(self, v, f, n, name, color, p):
        self.refs.append(
            TriangleMesh(self.scene, np.ascontiguousarray(v, "f"), np.ascontiguousarray(f, "i"))
        )
        self.groups.append(name)
        self.mat.append(color)
        self.norm.append(n)
        self.tris.append(f)
        self.objects.append(p)

    def trace(self, c, w=1440, h=1080, box=None, normals=False, sub=1):
        if box is None:
            box = (0, 0, w, h)
        x, y, X, Y = box
        yy, xx = np.mgrid[y:Y, x:X].astype("f")
        u = np.stack(((xx + 0.5) * 1440 / w - 0.5, (yy + 0.5) * 1080 / h - 0.5), axis=-1)
        dirs = np.ascontiguousarray(rays(c, u).reshape(-1, 3), "f")
        origin = np.broadcast_to(position(c), dirs.shape).astype("f")
        if not normals:
            z = self.scene.run(origin, dirs, query="DISTANCE").reshape(yy.shape)
            z[z > 1e5] = np.nan
            return z
        out = self.scene.run(origin, dirs, query="INTERSECT", output=1)
        geom = out["geomID"]
        i = np.where(geom >= 0)[0]
        N = out["Ng"][i]
        if self.norm[0] is not None:
            for g in np.unique(geom[i]):
                sel = np.flatnonzero(geom[i] == g)
                s = i[sel]
                f = self.tris[g][out["primID"][s]]
                a = out["u"][s, None]
                b = out["v"][s, None]
                nn = self.norm[g]
                N[sel] = nn[f[:, 0]] * (1 - a - b) + nn[f[:, 1]] * a + nn[f[:, 2]] * b
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)
        N[(N * dirs[i]).sum(-1) > 0] *= -1.0
        normals = np.zeros((xx.size, 3), "f")
        normals[i] = N
        z = out["tfar"].reshape(yy.shape)
        z[z > 1e5] = np.nan
        return z, normals.reshape((*yy.shape, 3)), geom.reshape(yy.shape)

    def clay(self, c, w=960, h=720, rgb=(171, 173, 177)):
        z, n, g = self.trace(c, w, h, normals=True)
        ok = np.isfinite(z)
        view = rotation(c)
        nn = n @ view.T
        light = nn @ np.array([-0.39, -0.794, -0.466])
        env = 0.55 - 0.24 * n[..., 2] * -1 + 0.17 * (-nn[..., 2])
        spec = 0.17 * np.maximum(0, nn @ np.array([-0.22, -0.488, -0.84])) ** 30
        p = np.clip(0.21 + 0.28 * env + 0.60 * np.maximum(light, -0.24) + spec, 0, 1.5)
        img = np.clip(np.array(rgb)[None, None, :] * p[:, :, None] ** 0.68, 0, 255).astype("uint8")
        img[~ok] = [239, 240, 241]
        return img, z


def plate(source, out, key="fit-cameras", ids=(0, 4, 7, 9, 19, 23)):
    T = Tracer(source)
    C = load_cameras(key)
    src = []
    from board import crop, shot

    for i in ids:
        im, z = T.clay(C[i], 1080, 810)
        box = np.array(crop(i)) * 0.75
        u, v, X, Y = box.astype(int)
        p = im[v:Y, u:X]
        a = min(480 / p.shape[1], 238 / p.shape[0])
        q = cv2.resize(p, None, fx=a, fy=a, interpolation=cv2.INTER_AREA)
        bg = np.full((245, 490, 3), [239, 240, 241], "uint8")
        h, w = q.shape[:2]
        bg[(245 - h) // 2 : (245 - h) // 2 + h, (490 - w) // 2 : (490 - w) // 2 + w] = q
        src.append(bg)
    cv2.imwrite(
        str(out), np.vstack([np.hstack(src[i : i + 2]) for i in range(0, len(src), 2)])[..., ::-1]
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        plate(sys.argv[1], sys.argv[2])
