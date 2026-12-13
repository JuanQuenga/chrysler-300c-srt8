"""Same-pixel material regions for the real photo and the Cycles render.
Only eroded mask interiors contribute. No color information is projected onto the mesh.
"""

from quick import *

sets = {
    "paint": ["red"],
    "tire": ["tire", "tread", "tireletter", "flutes"],
    "alloy": ["alloy", "recess", "steel", "chrome"],
    "glass": ["glass", "rglass", "sun"],
    "lamp": ["lens", "headLens", "headBack"],
    "tail": ["film", "redfilm"],
    "grille": ["grille", "blackwire", "gunmetal"],
    "black": ["frit", "black", "trim"],
}


def regions(model="r3", key="lit", ids=range(25)):
    dest = WORK / key
    dest.mkdir(exist_ok=True)
    tr = Tracer(quickscene(model, True), shade=False)
    cls = np.zeros(len(tr.mat) + 1, np.uint8)
    for j, k in enumerate(sets, 1):
        cls[np.isin(np.array(tr.mat + ["void"]), sets[k])] = j
    for i in ids:
        l, t, r, b = crop(i, 16)
        c = C[i]
        y, x = np.mgrid[t:b, l:r].astype("f")
        d = np.ascontiguousarray(rays(c, np.stack([x, y], -1)).reshape(-1, 3), "f")
        o = np.array(np.broadcast_to(position(c), d.shape), "f")
        g = tr.scene.run(o, d, query="INTERSECT", output=1)["geomID"]
        a = np.zeros((1080, 1440), "uint8")
        a[t:b, l:r] = cls[g].reshape(x.shape)
        cv2.imwrite(str(dest / f"{i:02}.png"), a)


def masks(i, key="lit"):
    a = cv2.imread(str(WORK / key / f"{i:02}.png"), 0)
    for j, k in enumerate(sets, 1):
        size = {
            "paint": 6,
            "tire": 3,
            "lamp": 5,
            "tail": 5,
            "glass": 6,
            "alloy": 1,
            "grille": 0.7,
        }.get(k, 2)
        mask = cv2.distanceTransform((a == j).astype("uint8"), cv2.DIST_L2, 3) >= size
        if mask.sum() > 40:
            yield k, mask


def report(folder, ids=range(25), want=["paint", "tire", "glass", "alloy"], key="lit", verbose=1):
    summary = {}
    for i in ids:
        f = WORK / folder / f"{i:02}.png"
        if not f.exists():
            continue
        ref = np.array(shot(i))
        cg = cv2.resize(cv2.imread(str(f)), (1440, 1080), interpolation=cv2.INTER_AREA)[..., ::-1]
        for k, mask in masks(i, key):
            if k not in want:
                continue
            a = ref[mask]
            b = cg[mask]

            def meas(vals):
                return np.r_[
                    np.median(vals, 0),
                    np.percentile(vals @ np.array([0.298, 0.594, 0.108]), [8, 90]),
                ]

            u, v = meas(a), meas(b)
            mae = np.mean(np.abs(a.astype(float) - b))
            if verbose:
                print(
                    f"{i:02}",
                    k.ljust(6),
                    u.round().astype(int),
                    v.round().astype(int),
                    round(mae, 2),
                )
            summary.setdefault(k, []).append(np.r_[u, v, mae])
    for k, vs in summary.items():
        s = np.stack(vs)
        print(
            k,
            np.mean(s[:, :5], 0).round(),
            np.mean(s[:, 5:10], 0).round(),
            np.mean(s[:, -1]).round(2),
        )
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "build":
            regions()
        else:
            report(sys.argv[1], list(map(int, sys.argv[2:])) or range(25))
