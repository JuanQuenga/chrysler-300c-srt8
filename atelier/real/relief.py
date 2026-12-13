"""Compare depths and low-frequency form without fitting the networks to the mesh.
All distances in mm. Color maps are shared within a view.
"""

from optics import *
from marks import side as sign
from raster import Tracer
from quick import quickscene
from board import shot, crop
from pathlib import Path
from threadpoolctl import threadpool_limits
import sys, json, cv2
import sides

C = load_cameras("fit-cameras")
preds = ("multi", "pro", "any")
names = {
    "multi": "Depth Anything 3",
    "pro": "Apple Depth Pro",
    "any": "Depth Anything V2",
    "mesh": "Mesh",
}


def mapz(i, k):
    return np.load(WORK / "fitted" / k / f"{i:02}.npz")["z"]


def smooth(z, s):
    val = np.isfinite(z) & (z > 0)
    g = lambda t: cv2.GaussianBlur(np.asarray(t, dtype="f"), (0, 0), s)
    return np.where(val, g(np.where(val, z, 0)) / g(val).clip(0.0001), np.nan)


def trace(i, t, c):
    box = crop(i, 40)
    l, h, r, b = box
    z = np.full((1080, 1440), np.nan, "f")
    z[h:b, l:r] = t.trace(c, box=box)
    return z


def percent(x):
    if not len(x):
        return {}
    m = np.median(x)
    return {
        k: round(float(v), 1)
        for k, v in zip(
            ["bias", "medianAbs", "p90Abs", "robustSigma"],
            [m, *np.percentile(abs(x), [50, 90]), np.median(abs(x - m)) * 1.4826],
        )
    }


def read(i, dest):
    z = mapz(i, "multi")
    return {
        **{"multi": z},
        **{k: mapz(i, k) for k in ["pro", "any"]},
        "mesh": np.load(dest / f"{i:02}.npz")["z"],
    }


def full(d, src, ids):
    d.mkdir(exist_ok=True, parents=True)
    from photometry import masks

    tr = Tracer(src if src.endswith(".glb") else quickscene(src, True), shade=False)
    results = {}
    for i in ids:
        z = trace(i, tr, C[i])
        good = np.isfinite(z)
        mask = (cv2.imread(str(WORK / f"traces/{i:02}.png"), 0) > 120) & good
        ok = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5) > 9.0
        mk = {name: sel & ok for name, sel in masks(i)}
        np.savez_compressed(d / f"{i:02}.npz", z=z)
        stats = {}
        for k in preds:
            t = mapz(i, k)
            res = t - z
            stats[k] = {name: percent(res[sel]) for name, sel in dict(all=ok, **mk).items()}
        results[str(i)] = stats
        print(
            f"{i:02}",
            " ".join(
                [
                    f"{k} {stats[k]['all']['bias']:+6.1f} {stats[k]['all']['medianAbs']:5.1f}"
                    for k in preds
                ]
            ),
            flush=True,
        )
    json.dump(results, open(d / "summary.json", "w"), indent=1)


def door(ids=(2, 3, 4, 5, 6, 12, 13, 14, 15, 16)):
    # Evaluate nearby depths in vehicle space. Subtract the smooth reference section
    # evaluated at reconstructed X and Z. Estimate relative relief across height.
    x = np.r_[np.arange(1810.0, 2411, 20), np.arange(2750.0, 3221.0, 20)]
    levels = np.arange(220.0, 981, 20)
    zz, xx = np.meshgrid(levels, x, indexing="ij")
    base = sides.side(xx, zz, False)
    a = sides.side(x, 600.0, False)[:, 1]
    print("From the mid door, lateral depth loss at each height")
    columns = []
    for k in preds:
        results = []
        for i in ids:
            c = C[i]
            p = base * [1.0, sign(i), 1.0]
            uv = project(c, p)
            t = mapz(i, k)
            d = cv2.remap(t, uv.astype("f"), None, cv2.INTER_LINEAR)
            u = (position(c) + rays(c, uv) * d[:, :, None]) * [1.0, sign(i), 1.0]
            yrel = u[:, :, 1] - sides.yBroad(u[:, :, 0])
            yrel -= np.median(yrel[(levels >= 560) & (levels <= 660)], axis=0)
            results.append(yrel)
        results = np.array(results)
        rows = np.median(results, axis=2)
        columns += [
            np.c_[
                np.median(rows, axis=0),
                np.median(abs(rows - np.median(rows, axis=0)), axis=0) * 1.48,
            ]
        ]
        print(k, "x", *(f"{i:5d}" for i in ids))
        for j in [3, 5, 9, 15, 19, 24, 28, 32, 34, 37, 38]:
            print(f"{levels[j]:.0f}", "  ", *(f"{r:5.0f}" for r in rows[:, j]))
    out = np.c_[levels, np.median(base[:, :, 1] - a[None, :], axis=1), np.column_stack(columns)]
    print("Z    Model    Multi  MAD   Pro    MAD   V2   MAD")
    np.savetxt(sys.stdout, out[::2], fmt="%6.1f")
    return out


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "doors":
            door()
        else:
            full(WORK / sys.argv[1], sys.argv[2], list(map(int, sys.argv[3:])) or range(25))
