"""Calibrate the DeKalb exterior photographs. Keep the rear lamp and bumper
ledge observations independent from this fit. No car dimensions are fitted.
"""

from edge_audit import *
from dekfit import obs, pts, side, rims, init, lip, spec
from resection import nedge
from functools import lru_cache
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter
from board import DEKALB
from threadpoolctl import threadpool_limits
from alignment import setup
from corners import PARK

angles = [90, 91, 92, 93, 95, 96, 97, 98]
dflt = np.array([0.0, 0.52, 1.42, 0.0, 0.0])  # steering, camber, centre offsets per axle


def orientation(r, s, p):
    O = np.array(spec(r)) * [1.0, s, 1.0] + Z * p[3 + r]
    return O, rot(Z, np.deg2rad(0.0 if r else p[0])) @ rot(X, np.deg2rad(s * p[1 + r]))


def lip_edge(i, r, p):
    s = side(i)
    O, M = orientation(r, s, p)
    return O + (lip * [1.0, s, 1.0]) @ M.T


def moved(src, p=dflt, phase=None, fast=True):
    m = read_model(src)
    m.items = [
        item
        for item in m.items
        if item.group != "Front plate plinth"
        and not (not fast and item.group.startswith(("Stepped tread", "Eagle sidewall")))
    ]
    for s, n in [(1, "RH"), (-1, "LH")]:
        for r in range(2):
            o, M = setup(s, r)
            O, A = orientation(r, s, p)
            tag = (" rear " if r else " front ") + n
            for item in m.items:
                if not item.group.endswith(tag):
                    continue
                W = A
                if (
                    phase
                    and (s, r) in phase
                    and item.group.startswith(
                        ("Alcoa forging", "Balance weights", "Wheel medallion")
                    )
                ):
                    W = W @ rot(Y, np.deg2rad(s * (phase[s, r] - PARK[s, r][0])))
                T = W @ M.T
                item.transform(T, O - T @ o)
            if not fast:
                import rubber

                frame = A @ np.column_stack([-s * X, Z, Y * s])
                start = len(m.items)
                with m.move(frame, O):
                    az = {(-1, 0): 217.0, (-1, 1): 297.1, (1, 0): 98.9, (1, 1): 277.35}[s, r]
                    rubber.build(m, np.deg2rad(az), O[2], 2, frame[2])
                for item in m.items[start:]:
                    item.group += tag
    return m


def tracer(src):
    return Tracer(quickscene(moved(src), True), shade=False)


def load(tag="deksolve"):
    return {int(k): np.array(v) for k, v in json.loads((WORK / f"{tag}.json").read_text()).items()}


@lru_cache(maxsize=10)
def hd(i):
    im = cv2.imread(f"refs/stock/dekalb/{DEKALB[i]:02}.jpg", 0)
    return gaussian_filter(im.astype("f"), 1.82)


def lippoints(i, r, c, p, width):
    if (i, r) not in rims:
        return None
    b = hd(i)
    h, w = b.shape
    pix = project(c, lip_edge(i, r, p))
    n = nedge(pix)
    if dot(n, pix - pix.mean(0)).mean() < 0:
        n = -n
    test = np.arange(-width - 2.0, width + 2.03, 0.25)
    t = pix[:, None, :] + test[None, :, None] * n[:, None, :]
    k = (t + [0.5, -539.5]) * w / 1440.0 + [-0.5, (h - 1) * 0.5]
    img = cv2.remap(b, k.astype("f"), None, cv2.INTER_LINEAR)
    # bright edge at the flange where the tire starts
    d = img[:, :-8] - img[:, 8:]
    dist = test[4:-4]
    score = (
        (d.clip(0.0, 138.0) - 11.0)
        * ((img[:, 8:] < 148) & (img[:, :-8] > 52))
        / (1.0 + (dist / (width * 0.63)) ** 2)
    )
    j = score.argmax(1)
    use = np.flatnonzero((np.max(score, axis=1) > 19.0) & (np.arange(len(pix)) % 3 == 0))
    return n[use], (pix + n * dist[j, None])[use], use


def ties(i):
    hold = {"ti", "to", "aft", "heel", "should", "bi", "wu", "wo", "bu", "bo", "upper", "lower"}
    bad = {
        90: "fin jet _outer outer inner ra step",
        91: "tip mtip rd rB",
        92: "hemi fin fs",
        93: "rt ms pipe",
        95: "rt",
        96: "grillet grilleb lip chin fpbolt fin",
        97: "rglass",
        98: "wind fa ft ra ms",
    }
    rough = {
        "grillet",
        "grilleb",
        "turn",
        "tip",
        "step",
        "brow",
        "grillet",
        "base",
        "slot",
        "duct",
        "fs",
        "rs",
        "fB",
        "rB",
        "md",
        "fin",
        "mtip",
        "ms",
        "ft",
        "rt",
        "rglass",
        "srt",
        "pipe",
        "cowl",
        "ra",
        "wind",
    }
    keys = [k.strip("_") for k in obs[i]]
    mask = np.array(
        [
            k not in hold and k not in bad[i].split() and t not in bad[i].split()
            for k, t in zip(keys, obs[i])
        ]
    )
    std = np.array([4.96 if k in rough else 2.8 for k in keys])
    return pts(i)[mask], np.array(list(obs[i].values()))[mask], std[mask]


def gather(tr, i, c, p, width, verbose):
    C[i] = c
    d, sc = measure(tr, i, "profiles")
    use = d["valid"] & (abs(d["dist"]) < 21) & (d["point"][:, 2] > 157)
    for k in ["Eagle", "Stepped", "Tail lamp", "Annulus", "Alcoa"]:
        use &= ~np.char.startswith(d["names"], k)
    if i in [92, 93, 95, 97]:
        # Keep the rear fascia and lights out of the silhouette solve too.
        use &= ~((d["point"][:, 0] > 4350) & (d["point"][:, 2] < 1061.0))
    use &= (
        (d["edge"][:, 1] > 68)
        & (d["edge"][:, 1] < 1012)
        & (d["edge"][:, 0] > 9)
        & (d["edge"][:, 0] < 1431)
    )
    ix = np.flatnonzero(use)[::11]
    q = d["point"][ix]
    photo = d["photo"][ix] + d["uv"][ix] - d["edge"][ix]
    nv = d["normal"][ix]
    std = np.where(np.abs(q[:, 1]) > 941.0, 4.91, 3.19)
    x, y, s = ties(i)
    rims0 = [lippoints(i, r, c, p, width) for r in range(2)]
    if verbose:

        def stat(v):
            return np.percentile(np.abs(v), [50, 90]).round(2)

        errs = project(c, x) - y
        print(
            i,
            "eye",
            np.rint(position(c)).astype(int),
            "fit markers",
            stat(norm(errs)),
            "edge",
            stat(d["dist"][use]),
            "all edges",
            sc,
            "lip",
            [
                (len(a[2]), stat(dot(a[0], project(c, lip_edge(i, r, p))[a[2]] - a[1])))
                for r, a in enumerate(rims0)
                if a is not None
            ],
            flush=True,
        )
    return q, photo, nv, std, x, y, s, rims0


def energy(i, c, p, d):
    q, photo, nv, std, x, y, s, rims0 = d
    T = [dot(project(c, q) - photo, nv) / std, ((project(c, x) - y) * 1.41 / s[:, None]).ravel()]
    for r, ring in enumerate(rims0):
        if ring is None:
            continue
        n, t, ix = ring
        uv = project(c, lip_edge(i, r, p))
        T.append(dot(n, uv[ix] - t) / (1.12 if i in [91, 92, 93, 95] else 1.63))
        T.append((np.r_[uv.min(0), uv.max(0)] - rims[i, r][2:]) / [5.0, 3.0, 5.0, 3.0])
    if i < 97:
        std = [64.0, 0.03, 0.02, 23.0, 23.0]
        f = 1006.0
    else:
        std = [204.0, 0.047, 0.023, 29.0, 29.0]
        f = init[i][2]
    T.append(np.tile((c[6:] - [f, 0.0, 0.0, 720.0, 540.0]) / std, 2 if i < 97 else 5))
    return np.concatenate(T)


def solve(src, tag, steps=7):
    cards = load()
    tr = tracer(src)
    p = dflt.copy()
    for step0 in range(steps + 1):
        data = {
            i: gather(tr, i, c, p, max(3.0, 9.0 - step0 * 1.2), step0 in (0, steps))
            for i, c in cards.items()
        }
        if step0 == steps:
            break
        prior = np.array([4.0, 0.78, 0.69, 5.1, 5.1])
        a = np.r_[
            p,
            np.hstack([cards[i][:6] for i in angles]),
            cards[90][6:],
            cards[97][6:],
            cards[98][6:],
        ]

        def cols(j, i):
            return np.r_[
                0:5,
                5 + j * 6 : 11 + j * 6,
                5 + len(angles) * 6 + 5 * max(0, i - 96) : 5
                + len(angles) * 6
                + 5 * (max(0, i - 96) + 1),
            ]

        index = [cols(j, i) for j, i in enumerate(angles)]

        def fun(vec):
            return np.hstack(
                [energy(i, vec[u[5:]], vec[:5], data[i]) for i, u in zip(angles, index)]
                + [np.tile((vec[:5] - dflt) / prior, 5)]
            )

        def jac(vec):
            out = []
            for i, u in zip(angles, index):
                z = vec[u]
                v = energy(i, z[5:], z[:5], data[i])
                J = np.zeros((len(v), len(vec)))
                for j, h in enumerate(
                    [0.002, 0.002, 0.002, 0.05, 0.05]
                    + [1e-7] * 3
                    + [0.03] * 3
                    + [0.012, 1.0e-6, 1.0e-6, 0.028, 0.028]
                ):
                    z[j] += h
                    J[:, u[j]] = (energy(i, z[5:], z[:5], data[i]) - v) / h
                    z[j] -= h
                out.append(J)
            J = np.zeros((25, len(vec)))
            J[:, :5] = np.tile(np.diag(1.0 / prior), (5, 1))
            return np.vstack(out + [J])

        fit = least_squares(
            fun, a, jac=jac, x_scale="jac", loss="soft_l1", f_scale=1.12, max_nfev=24, ftol=1.0e-6
        )
        p = fit.x[:5].copy()
        cards = {i: fit.x[u[5:]] for i, u in zip(angles, index)}
        print(
            step0 + 1,
            p.round(3),
            "intrinsics",
            cards[90][6:].round(4),
            round(fit.cost, 2),
            flush=True,
        )
    print("iPhone", cards[97][6:], cards[98][6:])
    (WORK / f"{tag}.json").write_text(
        json.dumps({k: c.tolist() for k, c in cards.items()}, indent=1)
    )
    (WORK / f"{tag}-pose.json").write_text(json.dumps(p.tolist()))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        solve(sys.argv[1], sys.argv[2])
