"""Measure where the current model exceeds or falls short of the photographed outer contour."""

from review import *
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from collections import Counter
import re


def trace_photo(i, folder="silhouettes"):
    return cv2.imread(str(WORK / f"{folder}/{i:02}.png"), 0) > 127


def measure(tr, i, folder="silhouettes", w=1440, fast=True):
    c = C[i]
    h = round(w * 0.75)
    scale = w / 1440.0
    bbox = np.round(np.array(crop(i, 89)) * scale).astype("i")
    z = tr.trace(c, w, h, bbox)
    mask = np.zeros((h, w), "uint8")
    x0, y0, x1, y1 = bbox
    mask[y0:y1, x0:x1] = np.isfinite(z)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    model = cv2.drawContours(mask * 0, contours, -1, 1, -1)
    if fast:
        actual = trace_photo(i, folder)
        part = score(cv2.resize(model, (1440, 1080), interpolation=0) > 0, actual)
    p = max(contours, key=cv2.contourArea)[:, 0].astype("f")
    px = (p + 0.5) / scale - 0.5
    photos = np.load(WORK / f"{folder}/{i:02}.npy")
    t = unit(
        gaussian_filter1d(
            np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0), 3.5 * scale, axis=0, mode="wrap"
        )
    )
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    query = px + n * 0.52 / scale
    ds, k = cKDTree(photos).query(query)
    pt = photos[k]
    proj = dot(pt - query, n)
    valid = (abs(proj) > 0.80 * ds) | (ds < 1.2)
    d = np.ascontiguousarray(rays(c, px), "f")
    o = np.array(np.broadcast_to(position(c), d.shape), "f")
    out = tr.scene.run(o, d, query="INTERSECT", output=1)
    g = out["geomID"]
    names = np.array([re.sub(" [LR]H$", "", s.split(" · ")[0]) for s in tr.groups])[g]
    v = o + d * out["tfar"][:, None]
    return dict(
        uv=px,
        edge=query,
        point=v,
        photo=pt,
        normal=n,
        dist=proj,
        names=names,
        valid=valid & (g >= 0),
    ), part


def check(src, out=None, ids=range(25), folder="silhouettes", w=1440):
    if str(src).endswith(".glb"):
        tr = Tracer(src, shade=False)
    elif src == "hull":
        tr = Tracer(WORK / "fit-hull.ply", shade=False)
    else:
        tr = Tracer(quickscene(src, True), shade=False)
    L = []
    rows = {}
    for i in ids:
        d, sc = measure(tr, i, folder, w)
        d["idx"] = np.full(len(d["valid"]), i)
        rows[i] = sc
        L.append(d)
        k = d["valid"] & (abs(d["dist"]) > 9)
        print(
            i, sc["iou"], sc["median"], sc["p90"], Counter(d["names"][k]).most_common(3), flush=True
        )
    if out is not None:
        D = {k: np.concatenate([d[k] for d in L]) for k in L[0]}
        np.savez_compressed(WORK / f"{out}-edges.npz", **D)
        (WORK / f"{out}-scores.json").write_text(json.dumps(rows, indent=2))


def results(name="r2"):
    return dict(np.load(WORK / f"{name}-edges.npz"))


def report(data, sel=True, detail=False):
    d = data
    base = sel & d["valid"]
    for key, count in Counter(d["names"][base]).most_common():
        if count < 18:
            continue
        mask = base & (d["names"] == key)
        s = d["dist"][mask]
        print(
            key,
            count,
            np.round(np.percentile(s, [10, 50, 90]), 1),
            np.round(np.median(d["point"][mask], axis=0)).astype(int),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
