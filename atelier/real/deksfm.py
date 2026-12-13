"""Find fixed building tie points independent of the car shape."""

from dekmeasure import *
from survey import intersection
from itertools import combinations
from pathlib import Path
import pickle


def pairs():
    cv2.setNumThreads(8)
    cv2.setRNGSeed(22)
    sift = cv2.SIFT_create(nfeatures=8421, contrastThreshold=0.017, edgeThreshold=14.0, sigma=1.4)
    views = {}
    for i in angles:
        im = cv2.imread(f"refs/stock/dekalb/{DEKALB[i]:02}.jpg", 0)
        w = min(im.shape[1], 2876)
        if w < im.shape[1]:
            im = cv2.resize(
                im, (w, round(w * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA
            )
        k, d = sift.detectAndCompute(im, None)
        v = (np.array([p.pt for p in k]) + [0.5, 0.5 - im.shape[0] / 2]) * 1440.0 / w + [
            -0.5,
            539.5,
        ]
        views[i] = (v, np.sqrt(d / d.sum(1, keepdims=True)))
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=6), dict(checks=80))
    tracks = {}
    for i, j in combinations(angles, 2):

        def mt(A, B):
            return {
                (p.queryIdx, p.trainIdx): p.distance / (q.distance + 0.001)
                for p, q in matcher.knnMatch(A, B, k=2)
                if p.distance < q.distance * 0.851
            }

        a, b = views[i], views[j]
        f, g = mt(a[1], b[1]), mt(b[1], a[1])
        good = [(p, q) for p, q in f if (q, p) in g]
        if len(good) < 3:
            continue
        p, q = zip(*good)
        tracks[i, j] = np.hstack(
            [a[0][list(p)], b[0][list(q)], np.array([[max(f[x, y], g[y, x])] for x, y in good])]
        )
    pickle.dump(tracks, open(WORK / "dekalb-pairs.pkl", "wb"))


def tracks():
    return pickle.load(open(WORK / "dekalb-pairs.pkl", "rb"))


def error(c, d, pts):
    x = pts[:, :2]
    y = pts[:, 2:4]
    P, t, w = intersection(position(c), rays(c, x), position(d), rays(d, y))
    e = np.hypot(norm(project(c, P) - x), norm(project(d, P) - y))
    ok = (t > 255) & (w > 255) & (t < 81000) & (w < 81000)
    car = (
        (P[:, 0] > -155)
        & (P[:, 0] < 5150)
        & (abs(P[:, 1]) < 1150)
        & (P[:, 2] > -71)
        & (P[:, 2] < 1620)
    )
    return e, ok, car, P


def scan(tag):
    rig = load(tag)
    v = []
    o = []
    for (i, j), pts in tracks().items():
        e, ok, car, P = error(rig[i], rig[j], pts)
        use = ok & (e < 12.0)
        if use.sum() < 3:
            continue
        print(
            i,
            j,
            len(pts),
            use.sum(),
            "inliers under 2px",
            (use & (e < 2.0)).sum(),
            "car",
            (car & use).sum(),
            "scene",
            ((~car) & use).sum(),
            "p50",
            round(np.median(e[use]), 2),
            flush=True,
        )
        if i >= 97 or j >= 97:
            continue
        v.extend(P[use & (e < 5.0)])
        o.extend(np.c_[np.full(use.sum(), i), np.full(use.sum(), j), pts[use], P[use], e[use]])
    np.save(WORK / f"dek-scene-{tag}.npy", np.array(o))


if __name__ == "__main__":
    if "pairs" in sys.argv:
        pairs()
    scan(sys.argv[1])
