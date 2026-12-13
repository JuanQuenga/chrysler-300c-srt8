"""Vectorized millimetre-scale surface modelling and a GLB writer preserving normal fields.
All transformations are in Z-up survey space until the final serialisation.
"""

from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from dataclasses import dataclass
import os, json, struct, sys, pickle
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, RectBivariateSpline
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from finishes import library
from math import pi

A = Path("atelier/real")
WORK = A / "work"
X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
cross = np.cross
sin, cos, sqrt = np.sin, np.cos, np.sqrt


def norm(p):
    return np.linalg.norm(p, axis=-1)


def unit(p):
    return p / np.maximum(norm(p)[..., None], 1e-10)


def dot(a, b):
    return (a * b).sum(-1)


def col(u):
    return np.asarray(u)[..., None]


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def uv(u, v):
    return np.stack(np.broadcast_arrays(u, v), axis=-1)


def clip(a):
    return np.clip(a, 0.0, 1.0)


def linear(a, b, t):
    return a + (b - a) * t


def mix(a, b, t):
    return a + (b - a) * col(t)


def step(a, b, x):
    t = clip((x - a) / (b - a))
    return t * t * (3.0 - 2 * t)


def smoother(a, b, x):
    t = clip((x - a) / (b - a))
    return t * t * t * (10 + t * (-15 + 6 * t))


def wave(t):
    return t * t * (3.0 - 2 * t)


def gauss(x):
    return np.exp(-x * x)


def power(u, n):
    return np.sign(u) * abs(u) ** n


def arc(P):
    s = np.r_[0, np.cumsum(norm(np.diff(P, axis=0)))]
    return s / s[-1]


def cubic(P, k=None, bc="natural"):
    p = np.array(P, float)
    return CubicSpline(arc(p) if k is None else k, p, bc_type=bc)


def fn(P, monotone=False):
    t = np.array(P, float)
    return (
        PchipInterpolator(t[:, 0], t[:, 1])
        if monotone
        else CubicSpline(t[:, 0], t[:, 1], bc_type="natural")
    )


def ls(n, a=0.0, b=1.0, loop=False):
    return np.linspace(a, b, n, endpoint=not loop)


def seq(*vals):
    return np.unique(np.concatenate([np.atleast_1d(x) for x in vals]))


def segments(*args):
    # repeated triplets would duplicate internal endpoints, this form avoids them
    return np.r_[
        np.concatenate(
            [np.linspace(a, b, n + 1)[:-1] for a, n, b in zip(args[::2], args[1::2], args[2::2])]
        ),
        args[-1],
    ]


def subdiv(corners, closed=False, k=1):
    v = np.asarray(corners, float)
    for _ in range(k):
        a, b = (v, np.roll(v, -1, 0)) if closed else (v[:-1], v[1:])
        w = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], 1).reshape(-1, v.shape[1])
        v = w if closed else np.vstack([v[0], w, v[-1]])
    return v


def split(P):
    return np.moveaxis(P, -1, 0)


def sample(P, n=60, closed=False):
    return cubic(np.vstack([P, P[0]]) if closed else P, bc="periodic" if closed else "natural")(
        ls(n, loop=closed)
    )


def tangents(q, axis, loop=False):
    if loop:
        a = q - np.roll(q, 1, axis=axis)
        b = np.roll(q, -1, axis=axis) - q
        return unit(unit(a) + unit(b))
    else:
        v = np.diff(q, axis=axis)
        w = unit(v)
        u = np.moveaxis(w, axis, 0)
        return np.moveaxis(np.concatenate((u[:1], unit(u[:-1] + u[1:]), u[-1:])), 0, axis)


def gridnorm(q, loop=(False, False)):
    n = unit(cross(tangents(q, 0, loop[0]), tangents(q, 1, loop[1])))
    bad = norm(n) < 0.1
    if bad.any() and not bad.all():
        nn = cKDTree(np.argwhere(~bad)).query(np.argwhere(bad))[1]
        n[bad] = n[~bad][nn]
    return n


def rot(axis, a):
    return Rotation.from_rotvec(unit(axis) * a).as_matrix()


def axes(normal, along=None):
    n = unit(np.asarray(normal, float))
    if along is None:
        along = Z if abs(n[2]) < 0.9 else X
    e = unit(cross(along, n))
    return e, cross(n, e), n


def params(a, b):
    a = ls(a) if type(a) == int else np.asarray(a)
    b = ls(b) if type(b) == int else np.asarray(b)
    return np.broadcast_arrays(a[:, None], b[None, :])


def mixgrid(A, B, t):
    return mix(np.asarray(A)[:, None, :], np.asarray(B)[:, None, :], np.asarray(t)[None, :])


def bez(a, b, c, d, t):
    t = col(t)
    s = 1 - t
    return a * s**3 + 3 * b * t * s * s + 3 * c * t * t * s + d * t**3


def herm(a, b, da, db, t):
    t = col(t)
    v = t * t * (3 - 2 * t)
    return a * (1 - v) + b * v + t * (1 - t) * ((1 - t) * da - t * db)


def patch(start, end, left, right, u=None, v=None):
    p = np.asarray(start)
    q = np.asarray(end)
    r = np.asarray(left)
    s = np.asarray(right)
    if u is None:
        u = ls(len(p))
    if v is None:
        v = ls(len(r))
    a = mixgrid(p, q, v)
    return a + mixgrid(r - a[0], s - a[-1], u).swapaxes(0, 1)


def rounds(width, height, r, n=8, step=1):
    r = min(width / 2 - 0.001, height / 2 - 0.001, r)
    p = []
    for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        a = i * pi * 0.5 + ls(n, 0, pi * 0.5)
        p.append(uv((width / 2 - r) * sx + r * cos(a), (height / 2 - r) * sy + r * sin(a)))
    return np.concatenate(p)


def oval(rx, ry, n=80, power_=2, phase=0):
    a = ls(n, 0, np.pi * 2, True) + phase
    return uv(rx * power(cos(a), 2 / power_), ry * power(sin(a), 2 / power_))


def flatloop(center, u, v, shape):
    return np.asarray(center) + shape[:, :1] * np.asarray(u) + shape[:, 1:] * np.asarray(v)


def normal(fn, u, v, eps=0.00005):
    a = fn(u + eps, v) - fn(u - eps, v)
    b = fn(u, v + eps) - fn(u, v - eps)
    return unit(cross(a, b))


@lru_cache(maxsize=768)
def topo(n, m, lu, lv):
    ids = np.arange(n * m, dtype="i").reshape(n, m)
    if lu:
        ids = np.concatenate([ids, ids[:1]], 0)
    if lv:
        ids = np.concatenate([ids, ids[:, :1]], 1)
    return np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1).reshape(-1, 4)


def as_tri(q):
    if q.shape[1] == 3:
        return q
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 0)


def clean_faces(p, F):
    i, j, k = F[:, :3].T
    c = cross(p[j] - p[i], p[k] - p[i])
    return (c * c).sum(-1) > 2.5e-12


@dataclass
class Part:
    group: str
    mat: str
    v: np.ndarray
    n: np.ndarray
    f: np.ndarray

    def copy(self):
        return Part(self.group, self.mat, self.v.copy(), self.n.copy(), self.f)

    def orient(self, hint):
        if hint is not None:
            if np.isscalar(hint):
                flip = hint < 0
            else:
                flip = np.sum(self.n.reshape(-1, 3) * np.asarray(hint).reshape(-1, 3)) < 0
            if flip:
                self.flip()
        return self

    def flip(self):
        self.f = self.f[:, ::-1]
        self.n *= -1
        return self

    def transform(self, M=None, T=None):
        if M is not None:
            self.v = self.v @ M.T
            self.n = unit(self.n @ np.linalg.inv(M))
            if np.linalg.det(M) < 0:
                self.f = self.f[:, ::-1]
        if T is not None:
            self.v += T
        return self


class Model:
    def __init__(self):
        self.g = "Body"
        self.items = []

    @contextmanager
    def group(self, name):
        old = self.g
        self.g = name
        try:
            yield self
        finally:
            self.g = old

    @contextmanager
    def mirror(self, side=True):
        a = len(self.items)
        yield self
        for p in self.items[a:]:
            q = p.copy().transform(np.diag([1.0, -1.0, 1.0]))
            if side:
                p.group += " RH"
                q.group += " LH"
            self.items.append(q)

    @contextmanager
    def move(self, M=None, T=None):
        start = len(self.items)
        yield self
        for p in self.items[start:]:
            p.transform(M, T)

    def raw(self, mat, v, n, f, hint=None):
        p = Part(
            self.g,
            mat,
            np.asarray(v).reshape(-1, 3).astype("f"),
            np.asarray(n).reshape(-1, 3).astype("f"),
            np.asarray(f, dtype="i"),
        ).orient(hint)
        if not np.all(np.isfinite(p.v)) or not np.all(np.isfinite(p.n)):
            raise ValueError("Non-finite in " + p.group)
        self.items.append(p)
        return p

    def grid(self, mat, q, hint=None, loop=(False, False), N=None):
        q = np.asarray(q, dtype=float)
        if hint is not None and np.shape(hint) == (len(q), 3):
            hint = np.broadcast_to(np.asarray(hint)[:, None, :], q.shape)
        n = N if N is not None else gridnorm(q, loop)
        if N is not None:
            n = np.broadcast_to(n, q.shape)
            if (n * gridnorm(q, loop)).sum() < 0:
                n = -n
        return self.raw(mat, q, n, topo(*q.shape[:2], *loop), hint)

    def panel(self, mat, f, u, v, hint=None, smooth=False):
        u, v = params(u, v)
        return self.grid(mat, f(u, v), hint, N=normal(f, u, v) if smooth else None)

    def bridge(self, mat, a, b, hint=None, closed=False):
        return self.grid(mat, np.stack([a, b], 1), hint, (closed, False))

    def band(self, mat, path, offset, hint=None, closed=False):
        return self.bridge(mat, path, path + offset, hint, closed)

    def tube(self, mat, path, r, k=8, closed=False, axis=None, cap=False):
        p = np.asarray(path, float)
        tangent = tangents(p, 0, closed)
        if axis is None:
            # Parallel transport avoids rotation where a curve passes the chosen pole.
            if closed:
                axis = unit(cross(p - np.mean(p, 0), tangent).mean(0))
            else:
                if np.max(np.abs(tangent).min(0)) < 1e-5:
                    axis = Z
                else:
                    axis = np.eye(3)[np.argmin(np.max(np.abs(tangent), axis=0))]
        a = unit(cross(tangent, axis))
        b = cross(tangent, a)
        ang = ls(k, 0, 2 * pi, True)
        rad = a[:, None, :] * cos(ang)[None, :, None] + b[:, None, :] * sin(ang)[None, :, None]
        q = p[:, None] + rad * np.asarray(r).reshape(-1, 1, 1)
        obj = self.grid(mat, q, rad, (closed, True), N=rad)
        if cap and not closed:
            self.disk(mat, q[0], -tangent[0])
            self.disk(mat, q[-1], tangent[-1])
        return obj

    def lid(self, mat, rim, hint):
        # A concave aperture cannot be closed by a triangle fan. Work in the
        # local tangent plane so even the return underneath the core is covered.
        from sheet import tri

        p = np.asarray(rim)
        u, v, n = axes(hint)
        vertices, f = tri(p @ np.stack([u, v], 1))
        if len(vertices) != len(p):
            raise ValueError("Self-intersecting rim " + self.g)
        a, b, c = p[f].transpose(1, 0, 2)
        if np.mean(cross(b - a, c - a) @ n) < 0:
            f = f[:, ::-1]
        return self.raw(mat, p, np.broadcast_to(n, p.shape), f)

    def disk(self, mat, rim, hint=None, center=None, N=None):
        if center is None:
            center = np.mean(rim, 0)
        count = len(rim)
        j = np.arange(count, dtype="i")
        f = np.stack([j * 0 + count, j, (j + 1) % count], 1)
        p = np.vstack([rim, center])
        n = unit(cross(rim - center, np.roll(rim, -1, 0) - center).mean(axis=0))
        return self.raw(mat, p, np.broadcast_to(n, p.shape) if N is None else N, f, hint)

    def spin(
        self,
        mat,
        center,
        normal,
        section,
        segments=64,
        hint=None,
        start=0,
        end=2 * pi,
        along=None,
        phase=0,
        closed=False,
    ):
        e, f, n = axes(normal, along)
        loop = abs(end - start - 2 * pi) < 1e-6
        a = ls(segments, start, end, loop) + phase
        r, t = np.asarray(section).T
        u = cos(a)[:, None] * e + sin(a)[:, None] * f
        return self.grid(
            mat,
            np.asarray(center) + u[:, None] * r[None, :, None] + n * t[None, :, None],
            hint,
            (loop, closed),
        )

    def cylinder(self, mat, p, axis, r, h, k=40, bevel=0, cap=True):
        n = unit(np.array(axis, float))
        a, b, _ = axes(n)
        u = flatloop(p, a, b, oval(r - bevel, r - bevel, k))
        sec = (
            [[r, 0], [r, h]]
            if bevel == 0
            else [
                [r - bevel, 0],
                [r - 0.27 * bevel, 0.27 * bevel],
                [r, bevel],
                [r, h - bevel],
                [r - 0.27 * bevel, h - 0.27 * bevel],
                [r - bevel, h],
            ]
        )
        self.spin(mat, p, n, sec, k)
        if cap:
            self.disk(mat, u, -n)
            self.disk(mat, u + n * h, n)

    def block(self, mat, p, size, rounding=0, axis=Z, up=None, k=5):
        a, b, c = axes(axis, up)
        if up is None and np.linalg.norm(axis - Z) < 0.001:
            a, b = X, Y
        w, h, d = size
        r = min(rounding, min(w, h, d) * 0.499)
        if r:
            s = [
                [-d / 2, 0.87],
                [-d / 2 + 0.21 * r, 0.388],
                [-d / 2 + 0.53 * r, 0.12],
                [-d / 2 + r, 0],
                [d / 2 - r, 0],
                [d / 2 - 0.53 * r, 0.12],
                [d / 2 - 0.21 * r, 0.388],
                [d / 2, 0.87],
            ]
            ring = np.array(
                [
                    flatloop(
                        p + c * z,
                        a,
                        b,
                        rounds(w - 2 * r * fac, h - 2 * r * fac, max(0.0001, r - r * fac), k),
                    )
                    for z, fac in s
                ]
            )
            self.grid(mat, ring, -1, (False, True))
            self.disk(mat, ring[0], -c)
            self.disk(mat, ring[-1], c)
        else:
            u = flatloop(
                p - c * d * 0.5, a, b, np.array([[w, h], [-w, h], [-w, -h], [w, -h]]) * 0.5
            )
            for i in range(4):
                self.band(mat, u[[i, (i + 1) % 4]], c * d)
            self.disk(mat, u, -c)
            self.disk(mat, u + c * d, c)

    def ball(self, mat, center, radii, n=24, k=12, frame=None):
        a, b = params(ls(n, 0, 2 * pi, True), ls(k, -pi / 2, pi / 2))
        dir = xyz(cos(a) * cos(b), sin(a) * cos(b), sin(b))
        q = dir * radii
        n = unit(dir / radii)
        if frame is not None:
            q = q @ frame.T
            n = n @ frame.T
        self.grid(mat, center + q, n, (True, False), N=n)

    def merged(self, triangles=True):
        groups = defaultdict(list)
        for p in self.items:
            groups[p.group, p.mat, 3 if triangles else p.f.shape[-1]].append(p)
        for (name, mat, degree), items in groups.items():
            p = np.vstack([i.v for i in items]).astype("f")
            n = np.vstack([i.n for i in items]).astype("f")
            offsets = np.cumsum([0] + [len(i.v) for i in items[:-1]])
            f = np.vstack(
                [(as_tri(i.f) if triangles else i.f) + off for i, off in zip(items, offsets)]
            ).astype("i")
            if triangles:
                f = f[clean_faces(p, f)]
            if len(f):
                yield name, mat, p, f, n

    def scene(self):
        for name, mat, v, f, n in self.merged():
            m = library[mat]
            yield name + " · " + m.name, mat, v, f, n, (list(m.rgb) + [m.alpha], m.metal, m.rough)

    def save(self, dest):
        with open(dest, "wb") as fp:
            pickle.dump(self, fp, protocol=5)

    def audit(self):
        mn, mx = [], []
        facets = 0
        for name, mat, v, f, n in self.merged():
            mn.append(v.min(0))
            mx.append(v.max(0))
            facets += len(f)
        lo = np.min(mn, 0)
        hi = np.max(mx, 0)
        print(
            "Parts",
            len(self.items),
            "groups",
            len(mn),
            "triangles",
            facets,
            "bounds",
            lo.round(2),
            hi.round(2),
            "size",
            (hi - lo).round(2),
        )

    def glb(self, dest, access=None):
        glb(self, dest, access)


def glb(model, dest, access=None):
    doc = {
        "asset": {
            "version": "2.0",
            "generator": "2010 Chrysler 300C SRT8 • measured photo reconstruction",
            "copyright": "© 2026 Juan Quenga • CC BY 4.0 • https://github.com/JuanQuenga/chrysler-300c-srt8",
            "extras": {
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "revision": "Round 9",
                "units": "metres",
                "axleOriginX": 0.863,
            },
        },
        "scene": 0,
        "scenes": [{"name": "Chrysler 300C SRT8", "nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "bufferViews": [],
        "accessors": [],
        "extensionsUsed": ["KHR_materials_clearcoat", "KHR_materials_ior"],
    }
    buf = bytearray()
    matlist = {}
    folders = {}

    def chunk(data, target=None):
        view = len(doc["bufferViews"])
        record = {"buffer": 0, "byteOffset": len(buf), "byteLength": len(data)}
        if target:
            record["target"] = target
        doc["bufferViews"].append(record)
        buf.extend(data)
        buf.extend(bytes(-len(buf) % 4))
        return view

    if access is not None:
        # A one-dimensional linear lookup packs interpolated per-vertex ambient
        # visibility into standard glTF occlusion storage. Never a color texture.
        import io
        from PIL import Image

        f = io.BytesIO()
        Image.fromarray(
            np.broadcast_to(np.arange(256, dtype="uint8")[None, :, None], (4, 256, 3))
        ).save(f, "PNG")
        doc["images"] = [
            {"bufferView": chunk(f.getvalue()), "mimeType": "image/png", "name": "Visibility ramp"}
        ]
        doc["textures"] = [{"source": 0, "sampler": 0, "name": "Indirect light visibility"}]
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}]

    def access_uv(k, idx):
        value = access[k][idx]
        a = np.column_stack(
            [(np.clip(value, 0.0, 1.0) * 255.0 + 0.5) / 256.0, np.full(len(value), 0.5)]
        )
        vals = np.rint(a * 65535).astype("<u2")
        view = chunk(vals.tobytes(), 34962)
        doc["accessors"].append(
            {
                "bufferView": view,
                "componentType": 5123,
                "normalized": True,
                "count": len(a),
                "type": "VEC2",
            }
        )
        return len(doc["accessors"]) - 1

    def acc(a, index=False):
        small = index and a.max() < 65535
        data = a.astype(("<u2" if small else "<u4") if index else "<f4").tobytes()
        view = chunk(data, 34963 if index else 34962)
        attr = {
            "bufferView": view,
            "componentType": (5123 if small else 5125) if index else 5126,
            "count": a.size if index else len(a),
            "type": "SCALAR" if index else "VEC3",
        }
        if not index:
            attr.update(
                {"min": a.astype("f").min(0).tolist(), "max": a.astype("f").max(0).tolist()}
            )
        id = len(doc["accessors"])
        doc["accessors"].append(attr)
        return id

    for label, mat, v, f, n, props in model.scene():
        group = label.rsplit(" · ", 1)[0]
        if mat not in matlist:
            md = library[mat]
            m = len(matlist)
            matlist[mat] = m
            obj = {
                "name": md.name,
                "extras": {"finish": mat},
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*md.rgb, md.alpha],
                    "roughnessFactor": md.rough,
                    "metallicFactor": md.metal,
                },
                "doubleSided": bool(md.two or md.alpha == 1),
            }
            if md.alpha < 1:
                obj["alphaMode"] = "BLEND"
            obj["extensions"] = {
                "KHR_materials_clearcoat": {
                    "clearcoatFactor": md.coat,
                    "clearcoatRoughnessFactor": md.coatRough,
                },
                "KHR_materials_ior": {"ior": md.ior},
            }
            if access is not None and md.alpha == 1.0:
                obj["occlusionTexture"] = {"index": 0, "strength": 0.942}
            doc["materials"].append(obj)
        if group not in folders:
            folders[group] = len(doc["nodes"])
            doc["scenes"][0]["nodes"].append(folders[group])
            doc["nodes"].append({"name": group, "children": []})
        idx = np.unique(f)
        lut = np.empty(len(v), dtype=np.int32)
        lut[idx] = np.arange(len(idx))
        f = lut[f]
        v = v[idx]
        n = n[idx]
        v = v[:, [0, 2, 1]] * np.array([0.001, 0.001, -0.001], "f")
        n = n[:, [0, 2, 1]] * np.array([1, 1, -1], "f")
        bad = norm(n) < 0.7
        if bad.any():
            n[bad] = [0.0, 1.0, 0.0]
        obj = {
            "name": label,
            "primitives": [
                {
                    "attributes": {"POSITION": acc(v), "NORMAL": acc(unit(n))},
                    "indices": acc(f, True),
                    "material": matlist[mat],
                }
            ],
        }
        if access is not None and library[mat].alpha == 1.0:
            obj["primitives"][0]["attributes"]["TEXCOORD_0"] = access_uv(label, idx)
        doc["nodes"][folders[group]]["children"].append(len(doc["nodes"]))
        doc["nodes"].append({"name": label, "mesh": len(doc["meshes"])})
        doc["meshes"].append(obj)
    doc["buffers"] = [{"byteLength": len(buf)}]
    j = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf8")
    j += b" " * (-len(j) % 4)
    with open(dest, "wb") as fp:
        fp.write(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(buf)))
        fp.write(struct.pack("<I4s", len(j), b"JSON"))
        fp.write(j)
        fp.write(struct.pack("<I4s", len(buf), b"BIN\x00"))
        fp.write(buf)
