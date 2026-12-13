"""Read COLMAP matches. Triangulate with the car bundle as initialization."""

from optics import *
from collections import defaultdict
import sqlite3


def sift():
    db = sqlite3.connect(WORK / "sfm/camera.db")
    names = {n: int(p[:2]) for n, p in db.execute("select image_id,name from images")}
    points = {
        names[n]: np.frombuffer(b, "f").reshape(r, t)[:, :2].astype(float) - 0.5
        for n, r, t, b in db.execute("select * from keypoints")
    }
    pairs = {}
    for code, n, _, buf in db.execute("select * from matches"):
        i, j = divmod(code, 2**31 - 1)
        i = names[i]
        j = names[j]
        if not n:
            continue
        v = np.frombuffer(buf, "uint32").reshape(n, 2)
        if i > j:
            i, j = j, i
            v = v[:, ::-1]
        pairs[(i, j)] = (points[i][v[:, 0]], points[j][v[:, 1]])
    db.close()
    return pairs


def dot(a, b):
    return np.sum(a * b, -1)


def normalize(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1.0e-8)


def intersection(x, r, y, s):
    v = y - x
    ab = dot(r, s)
    ar = dot(v, r)
    bs = dot(v, s)
    aa = dot(r, r)
    bb = dot(s, s)
    denom = (aa * bb - ab * ab).clip(1.0e-12)
    a = (ar * bb - bs * ab) / denom
    b = (ar * ab - bs * aa) / denom
    A = x + r * a[:, None]
    B = y + s * b[:, None]
    Q = (A * b[:, None] ** 2 + B * a[:, None] ** 2) / (a[:, None] ** 2 + b[:, None] ** 2).clip(
        1.0e-6
    )
    return Q, a, b


def analyze(C, i, j, u, v):
    c = C[i]
    d = C[j]
    P, t, w = intersection(position(c), rays(c, u), position(d), rays(d, v))
    error = np.sqrt(
        np.sum((project(c, P) - u) ** 2, axis=1) + np.sum((project(d, P) - v) ** 2, axis=1)
    )
    R = rotation(c) @ rotation(d).T
    angle = np.arccos((R[2, 2]).clip(-1, 1)) * 180 / np.pi
    car = (
        (P[:, 0] > -175)
        & (P[:, 0] < 5200)
        & (abs(P[:, 1]) < 1120)
        & (P[:, 2] > -95)
        & (P[:, 2] < 1650)
    )
    ok = (t > 1300) & (w > 1300) & (t < 60000) & (w < 60000) & (angle < 85)
    return P, error, ok, car


def collect(C, matches, cap=9):
    scene = []
    objects = []
    pixels = []
    for (i, j), (u, v) in matches.items():
        P, err, ok, car = analyze(C, i, j, u, v)
        good = (err < cap) & ok
        if good.sum() >= 8:
            a = car & good
            print(
                "%02d %02d" % (i, j),
                "inlier",
                good.sum(),
                "car",
                a.sum(),
                "median %.1f" % np.median(err[good]),
                "car median %.1f" % np.median(err[a]) if a.sum() else "",
            )
            objects.extend(P[a])
            scene.extend(P[good])
            pixels.append(
                np.c_[np.full(good.sum(), i), np.full(good.sum(), j), u[good], v[good], car[good]]
            )
    print("totals", len(scene), len(objects))
    return np.vstack(pixels), np.array(scene), np.array(objects)


def ply(P, path, rgb=None):
    import trimesh

    rgb = np.array(rgb, dtype="uint8") if rgb is not None else [150, 85, 79]
    trimesh.points.PointCloud(P, colors=rgb).export(path)


if __name__ == "__main__":
    C = load_cameras()
    M, world, obj = collect(C, sift(), 12)
    np.save(WORK / "ties.npy", M)
    ply(world, WORK / "observations.ply")
    ply(obj, WORK / "vehicle.ply")
