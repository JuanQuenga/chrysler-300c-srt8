"""Refine the press lenses after landmark resection. Camera parameters only.
Match wheel ellipses and visual hull contours to fix the center crop and pitch.
No image colors enter the finish or the geometry.
"""

from edge_audit import *
from blue import inputs, wheelpoints, rimloop, marks, rims, render
from press import steering
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter

# Midpoints and bounds of clear machined lips on the 1440 wide proof
wheels = {(4, 0): [668.5, 691.8, 545.8, 556.2, 775.2, 833.0], (6, 0): None}
prior = {1: 1500, 2: 1510, 3: 833, 4: 609, 5: 725, 6: 683}


def bounds(i, r):
    v = wheels.get((i, r))
    if v is not None:
        return np.array(v)
    return rims[i, r] * 1.125 + np.tile([0, 90], 3)


def nedge(p):
    t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    return unit(np.stack((t[:, 1], -t[:, 0]), 1))


def lipfit(i, r, c, angle, s):
    if (i, r) not in rims or (i, r) == (2, 0):
        return []
    im = np.array(shot(70 + i))
    brightness = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f")
    img = gaussian_filter(brightness, 0.92)
    q = rimloop(c, r, angle)[1:]
    nv = nedge(q)
    if (nv * (q - q.mean(0))).sum() < 0:
        nv = -nv
    off = np.arange(-s - 2.0, s + 2.0, 0.5)
    pts = q[:, None, :] + nv[:, None, :] * off[None, :, None]
    m = cv2.remap(img, pts.astype("f"), None, cv2.INTER_LINEAR)
    d = m[:, :-8] - m[:, 8:]
    ref = (m[:, :-8] > 58) & (m[:, 8:] < 124)
    L = off[4:-4]
    reward = (d.clip(0, 120) - 24.0) * ref / (1 + (L[None, :] / (s * 0.66)) ** 2)
    loc = reward.argmax(1)
    keep = reward.max(1) > 24
    area = np.flatnonzero(keep & (np.arange(len(q)) % 4 == 0))
    return [(r, nv[area], q[area] + L[loc[area], None] * nv[area], area)]


def refine(tr, n, steps=6):
    i = n - 70
    W, uv = inputs(i)
    uv = uv * 1.125 + np.array([0, 90])
    c = C[n]
    if len(c) == 11:
        c = np.r_[c, 1.0]
    C[n] = c
    a = steering[1]
    for step in range(steps):
        data, metrics = measure(tr, n, "profiles")
        idx = np.flatnonzero(data["valid"] & (abs(data["dist"]) < 28.0))[::12]
        v = data["point"][idx]
        norm = data["normal"][idx]
        d = np.einsum("ij,ij->i", data["edge"][idx] - data["uv"][idx], norm)
        target = data["photo"][idx]
        w = np.where(
            np.isin(
                data["names"][idx],
                ["Stepped tread", "Eagle sidewall", "Undertray", "Front fascia", "Rear fascia"],
            ),
            0.8,
            1.0,
        )
        if n == 73:
            w *= np.where(v[:, 2] < 188.0, 0.2, 1.0)
        if n == 76:
            w *= np.where(abs(v[:, 1]) > 970.0, 0.32, 1.0)
        lip = []
        for r in [0, 1]:
            lip.extend(lipfit(i, r, c, a, 12 - step * 0.88))

        def loss(u):
            e = np.r_[
                (u[7:] - np.array([-0.021, 0, 720.0, 540.0, 1.044]))
                / [0.056, 0.032, 62, 59, 0.0058],
                (position(u)[2] - prior[i]) / (168.0 if i == 3 else 110.0),
                rotation(u)[0, 2] / 0.031,
            ]
            guide = (project(u, W) - uv).ravel()
            rows = [e * 2, guide / 4.0]
            delta = project(u, v) - target
            rows.append(w * (dot(delta, norm) + d) / (4.4 if step < 3 else 3.7))
            for r in [0, 1]:
                if (i, r) not in rims:
                    continue
                diff = wheelpoints(u, r, a) - bounds(i, r)
                rows.append(
                    diff / ([3, 3, 4, 4, 4, 4] if (i, r) != (2, 0) else [10, 4, 8, 8, 8, 8])
                )
            for r, nv, q, k in lip:
                dp = rimloop(u, r, a)[1:][k] - q
                rows.append(dot(dp, nv) / (3.0 if step == 0 else 2.3))
            rows[0] = np.tile(rows[0], 6)
            return np.concatenate(rows)

        lo = np.r_[np.full(6, -np.inf), 650.0, -0.115, -0.045, 606.0, 389.0, 0.921]
        hi = np.r_[np.full(6, np.inf), 6300.0, 0.105, 0.045, 844.0, 689.0, 1.072]
        result = least_squares(
            loss,
            np.clip(c, lo, hi),
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=1.3 if step == 0 else 0.9,
            max_nfev=75,
            x_scale="jac",
        )
        c = result.x
        C[n] = c
    data, metrics = measure(tr, n, "profiles")
    print(
        "v",
        n,
        "IoU",
        metrics,
        "eye",
        position(c).round(0),
        "cam",
        c[6:].round(3),
        "mark",
        np.quantile(np.linalg.norm(project(c, W) - uv, axis=1), [0.5, 0.9]).round(1),
        flush=True,
    )
    img = np.array(shot(n))
    cv2.polylines(img, [np.int32(data["edge"] * 8)], True, (40, 255, 240), 1, cv2.LINE_AA, shift=3)
    for r in [0, 1]:
        if (i, r) not in rims:
            continue
        p = rimloop(c, r, a)
        print(" lip", r, (wheelpoints(c, r, a) - bounds(i, r)).round(2), flush=True)
        cv2.polylines(img, [np.int32(p[1:] * 8)], True, (250, 55, 37), 1, cv2.LINE_AA, shift=3)
        cv2.circle(img, np.rint(p[0]).astype(int), 3, (253, 73, 41), 1, cv2.LINE_AA)
    cv2.imwrite(str(WORK / f"test-press{n}.jpg"), img[..., ::-1], [1, 96])


def main():
    tr = Tracer(quickscene(sys.argv[1], True), shade=False)
    J = load_cameras("macro-cameras")
    for n in range(71, 76):
        refine(tr, n, int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        J[n] = C[n]
    json.dump({k: v.tolist() for k, v in J.items()}, open(A / "macro-cameras.json", "w"), indent=1)


if __name__ == "__main__":
    main()
