"""Triangulated SIFT points and multi-view depth registration that uses no model surfaces."""

from survey import *
from scipy.spatial import cKDTree
import sys


def ims(i, uv, q):
    u = np.clip(np.rint(uv[:, 0]).astype(int), 0, 1439)
    v = np.clip(np.rint(uv[:, 1]).astype(int), 0, 1079)
    return q[i][v, u]


def photo_points(C, cut=1.1):
    cloud = []
    pixels = []
    matches = sift()
    masks = {i: cv2.imread(str(WORK / f"profiles/{i:02}.png"), 0) > 100 for i in C}
    images = {i: cv2.imread(str(WORK / f"exterior/{i:02}.png"))[:, :, ::-1] for i in C}
    for (i, j), (u, v) in matches.items():
        if len(u) < 16:
            continue
        P, err, valid, car = analyze(C, i, j, u, v)
        r = normalize(rays(C[i], u))
        s = normalize(rays(C[j], v))
        ang = np.arccos(dot(r, s).clip(-1, 1)) * 180 / np.pi
        good = (err < cut) & valid & car & (ang > 4.0) & ims(i, u, masks) & ims(j, v, masks)
        if good.sum() < 4:
            continue
        a = ims(i, u, images)[good].astype(float)
        b = ims(j, v, images)[good].astype(float)
        cloud.append(np.c_[P[good], (a + b) * 0.5, ang[good], err[good]])
        pixels.append(np.c_[np.full(good.sum(), i), np.full(good.sum(), j), u[good], v[good]])
    pts = np.vstack(cloud)
    return pts, np.vstack(pixels)


def gather(xyz, uvid, C, i):
    sel = uvid[:, 0] == i
    sel2 = uvid[:, 1] == i
    p = np.vstack([xyz[sel, :3], xyz[sel2, :3]])
    uvobs = np.vstack([uvid[sel, 2:4], uvid[sel2, 4:6]])
    d = depth(C[i], p)
    return p, uvobs, d


def inverse_fit(z, g, weight=None, slope=True, soft=1.0):
    # Least absolute deviations with a soft floor at 1% of the inverse range
    w0 = weight if weight is not None else np.ones(len(z))
    rng = max(np.ptp(g) * 0.03, max(g) * 0.012) * soft
    D = np.c_[z, np.ones_like(z)] if slope else z[:, None]
    a = np.linalg.lstsq(D, g, rcond=None)[0]
    for _ in range(9):
        w = w0 / (1 + ((D @ a - g) / rng) ** 2) ** 0.55
        a = np.linalg.lstsq(D * w[:, None], g * w, rcond=None)[0]
    return (a[0], a[1] if slope else 0)


def da3(C, dd):
    # Exact conversion from the network's undistorted centered images to the photo pixel grid.
    h, w = dd["z"].shape[-2:]
    map_ = {}
    for ind, i in enumerate(dd["ids"]):
        i = int(i)
        c = C[i]
        yp, xp = np.mgrid[:1080, :1440]
        q = rays(c, np.stack([xp, yp], -1)) @ rotation(c).T
        uv = (q[:, :, :2] * dd["K"][ind, 0, 0] + np.array([w * 0.5 - 0.5, h * 0.5 - 0.5])).astype(
            "f"
        )
        a = cv2.remap(dd["z"][ind], uv, None, cv2.INTER_LINEAR)
        b = cv2.remap(dd["conf"][ind], uv, None, cv2.INTER_LINEAR)
        map_[i] = (a, b)
    return map_


def evaluate(C, p, u, f, fmt):
    if fmt == "multi":
        preds = da3(C, np.load(f))
    else:
        i = int(f.stem)
        preds = {i: (1 / np.load(f).clip(0.0005), np.ones((1080, 1440)))}
    report = []
    for i, (z, w) in preds.items():
        xyz, uv, d = gather(p, u, C, i)
        x, y = np.clip(np.round(uv).astype(int), [0, 0], [1439, 1079]).T
        take = (z[y, x] > 0.05) & (d > 1000)
        a = z[y, x][take]
        b = d[take] / 1000
        ww = w[y, x][take]
        aa, bb = inverse_fit(1 / a, 1 / b, np.minimum(1.0, ww / np.median(ww)))
        if aa <= 0:
            aa, bb = inverse_fit(1 / a, 1 / b, None, False)
        est = (aa / a + bb).clip(0.01) ** -1
        med = np.median(abs(est - b)) * 1000
        mad = np.quantile(abs(est - b), 0.80) * 1000
        report.append([int(i), len(b), round(med, 2), round(mad, 2), aa, bb, str(f)])
        path = WORK / "fitted" / fmt
        path.mkdir(parents=True, exist_ok=True)
        dest = path / f"{i:02}.npz"
        if fmt == "multi" and dest.exists() and float(np.load(dest)["med"]) < med:
            continue
        np.savez_compressed(
            dest,
            med=med,
            z=np.where(z > 0.01, 1000 / np.maximum(aa / z.clip(0.005) + bb, 0.04), 0).astype("f"),
            confidence=w.astype("f"),
        )
    return report


def main():
    C = load_cameras("fit-cameras")
    p, u = photo_points(C)
    print("cloud", p.shape)
    ply(p[:, :3], WORK / "triangulated.ply", p[:, 3:6])
    np.savez(WORK / "cloud.npz", points=p, pixels=u)
    if "maps" not in sys.argv:
        return
    log = {}
    for fmt in ["multi", "any", "pro"]:
        rows = []
        for f in sorted(
            Path("atelier/depth", fmt).glob("*.npz" if fmt == "multi" else "[0-2][0-9].npy")
        ):
            if fmt != "multi" and int(f.stem) > 24:
                continue
            print("evaluate", f, flush=True)
            rows.extend(evaluate(C, p, u, f, fmt))
        log[fmt] = rows
        json.dump(log, open(WORK / "fits.json", "w"), indent=1)


if __name__ == "__main__":
    main()
