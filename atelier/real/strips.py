"""Analytic antialiasing of a very narrow ceiling source in clear coat.
Fresnel at the air/paint interface, direct specular bounce only. All
other paths are integrated by Cycles. Positions are in RED-car mm.
"""

import ctypes as ct, subprocess, os, time
from quick import *
from optics import A, WORK
from functools import lru_cache


def save_stage(rig, large, path):
    from shoot import b

    b.context.view_layer.update()
    M = rot(Z, 0.0 if large else -np.arctan(0.496))
    lights = []
    geom = []
    indices = []
    offset = 0
    for obj in rig.all_objects:
        if obj.type != "MESH" or obj.hide_render or not obj.visible_glossy:
            continue
        me = obj.data
        v = np.empty((len(me.vertices), 3), "f")
        me.vertices.foreach_get("co", v.ravel())
        t = np.asarray(obj.matrix_world)
        v = (v @ t[:3, :3].T + t[:3, 3]) * 1000.0
        if obj.name.startswith(("Bank Fixture", "Bank Tube")):
            q = (v @ M).reshape(-1, 24, 3)
            if len(q):
                for p in q:
                    box = np.r_[p.min(0), p.max(0)]
                    if ((box[3:] - box[:3]) <= 0.0).any():
                        raise ValueError("zero-area strip")
                    lights.append(box)
        f = np.empty((len(me.loop_triangles), 3), "i")
        me.loop_triangles.foreach_get("vertices", f.ravel())
        geom.append(v.astype("f"))
        indices.append(f + offset)
        offset += len(v)
    np.savez(path, v=np.vstack(geom), f=np.vstack(indices), lamps=np.array(lights), basis=M)
    print("Stage", len(geom), len(lights), offset, path, flush=True)


@lru_cache(1)
def native():
    src = Path(__file__).with_name("stripray.cc")
    out = WORK / "stripray.so"
    if not out.exists() or src.stat().st_mtime > out.stat().st_mtime:
        temp = out.with_name("stripray." + str(os.getpid()) + ".so")
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-fPIC", "-shared", str(src), "-o", str(temp)], check=True
        )
        os.replace(temp, out)
    lib = ct.CDLL(str(out.resolve()))
    f = lib.strips
    ptr = ct.c_void_p
    k = ct.c_int
    f.argtypes = [ptr, k, ptr, ptr, k, ptr, k, ptr, ptr, ptr, ct.c_long]
    f.restype = ct.c_long
    return f


def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data_as(ct.c_void_p)


def spec(c, lamp, geo, M, size, bounds):
    v, n, faces = geo
    p = np.ascontiguousarray(v @ M, "d")
    n = np.ascontiguousarray(n @ M, "d")
    f = np.ascontiguousarray(faces, "i")
    r = np.ascontiguousarray(np.vstack([position(c), rotation(c)]) @ M, "d")
    info = np.ascontiguousarray(
        [
            c[6] * size / 1440.0,
            (c[9] + 0.5) * size / 1440.0 - 0.5,
            (c[10] + 0.5) * size / 1440.0 - 0.5,
            *bounds,
        ],
        "d",
    )
    args = [ptr(lamp), len(lamp), ptr(p), ptr(n), len(p), ptr(f), len(f), ptr(r), ptr(info)]
    x = np.empty((150000, 13), "f")
    h = native()(*args, ptr(x), len(x))
    if h > len(x):
        x = np.empty((h, 13), "f")
        m = native()(*args, ptr(x), len(x))
        assert m == h
    return x[:h].copy()


class Throw:
    def __init__(self, src, path):
        with np.load(path) as d:
            self.frame = d["basis"].copy()
            self.lamps = np.ascontiguousarray(d["lamps"], "d")
            self.actors = quickscene(src, True)
            self.trace = Tracer(self.actors, shade=False)
            self.trace.add_arrays(d["v"], d["f"], None, "showroom", "room", None)

    def transport(self, i, size, box=None, only=None, log=0):
        c = C[i]
        t = time.time()
        eye = position(c).astype("f")
        # Geometrical coverage of the clear coat as seen through the pinhole.
        # The camera's radial distortion is applied in film.process.
        bounds = (
            [-0.5, -0.5, size - 0.5, round(size * 0.75) - 0.5]
            if box is None
            else (np.array(box) * size / 1440.0).tolist()
        )
        coll = []
        for k, (label, key, v, f, n, _) in enumerate(self.actors):
            if key != "red" or (only and not label.startswith(only)):
                continue
            vals = spec(c, self.lamps, (v, n, f), self.frame, size, bounds)
            if len(vals) < 1:
                continue
            coll.append(np.c_[vals, np.full(len(vals), k, "f")])
        if not coll:
            return np.empty((0, 14), "f")
        vals = np.vstack(coll)
        M = self.frame.astype("f").T
        p = vals[:, 5:8] @ M
        v = vals[:, 8:11] @ M
        dist = vals[:, 11]
        o = np.broadcast_to(eye, p.shape)
        d = unit(p - o)
        total = len(vals)
        # Occlusion test both legs. Ray offsets are submillimetre.
        front = self.trace.scene.run(o.copy(), np.ascontiguousarray(d, "f"), query="DISTANCE")
        ok = (abs(front - norm(p - o)) <= 0.113) & (vals[:, 3] > 0.001)
        y, x = vals[:, 1], vals[:, 0]
        ok &= (x >= 0.0) & (x < size) & (y >= 0.0) & (y < round(size * 0.75))
        visible = np.flatnonzero(ok)
        nxt = self.trace.scene.run(
            (p[visible] + 0.041 * v[visible]).copy(), v[visible].copy(), query="DISTANCE"
        )
        keep = nxt >= (dist[visible] - 0.43)
        if log:
            print(
                "Candidates, visible, illuminated",
                total,
                len(visible),
                sum(keep),
                "seconds",
                round(time.time() - t, 3),
                flush=True,
            )
        return vals[visible[keep]]


def irradiance(h, w, spec=1.0, limit=None, spread=0.38):
    y, x = h[:, 1].astype(int), h[:, 0].astype(int)
    c = h[:, 3].clip(0.0, 1.0)
    # Unpolarized dielectric, IOR of the Brilliant Black outer clear.
    ior = 1.514
    transmitted = np.sqrt(1.0 - (1.0 - c * c) / ior**2)
    s = (c - ior * transmitted) / (c + ior * transmitted)
    p = (c * ior - transmitted) / (c * ior + transmitted)
    fres = 0.5 * (s * s + p * p)
    fract = h[:, 2].clip(0.0, 1.0)
    if limit:
        fract *= step(limit, 0.24 * limit, h[:, 4] * 1440.0 / w)
    light = np.bincount(
        y * w + x, weights=spec * fract * fres, minlength=w * round(w * 0.75)
    ).reshape(-1, w)
    if spread:
        light = cv2.GaussianBlur(light, (0, 0), spread * w / 1440.0)
    return light.astype("f")


def exportstage():
    from shoot import options, setup, b

    args = options()
    sc = setup(args)[0]
    for co in sc.collection.children:
        print(co.name, len(co.all_objects), flush=True)
        if any(o.name.startswith(("Bank Fixture", "Bank Tube")) for o in co.all_objects):
            save_stage(co, min(args.views) >= 97, args.out)


if __name__ == "__main__":
    exportstage()


def apply_light(v, h, power, large, soft=0.394, limit=None):
    strength = 0.947 * (1.0 - 0.0134) * power
    color = np.array((0.98, 1.0, 0.969) if large else (0.912, 0.98, 1.0), "f")
    aux = irradiance(h, v.shape[1], spec=strength, spread=soft, limit=limit)
    return v + aux[:, :, None] * color


def bench(src, label, dst, i, power, soft=0.394, limit=None):
    import film
    from shoot import distort_frame
    from showroom import settings, develop

    base = WORK / dst
    base.mkdir(parents=True, exist_ok=True)
    v = film.linear(WORK / src / f"raw-{i:02}.exr")
    h = np.load(WORK / (label + str(i) + ".npy"))
    t = apply_light(v, h, power, i >= 97, soft=soft, limit=limit)
    s = t.shape[1] / 1440.0
    linear = t * 2 ** settings(i)
    pic = distort_frame(develop(linear, s, i), C[i])
    cv2.imwrite(
        str(base / f"{i:02}.png"), np.uint8((pic * 255.0 + 0.5).clip(0.0, 255.0))[..., ::-1]
    )


def stage_from_scene(args):
    from shoot import b
    import tempfile

    large = min(args.views) >= 97
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        path = Path(tmp) / "lights.npz"
        save_stage(b.data.collections["Illumination"], large, path)
        return Throw(args.src, path)


def integrate(stage, args, i, path):
    import film

    power = float(os.getenv("ANALYTIC_STRIPS", "0."))
    soft = float(os.getenv("STRIP_SOFT", ".47"))
    limit = float(os.getenv("STRIP_LIMIT", ".45"))
    h = stage.transport(i, args.size, args.clip, log=1)
    v = film.linear(path)
    pic = apply_light(v, h, power, i >= 97, soft, limit or None)
    if not cv2.imwrite(
        str(path), pic[..., ::-1].copy(), [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF]
    ):
        raise IOError(path)
