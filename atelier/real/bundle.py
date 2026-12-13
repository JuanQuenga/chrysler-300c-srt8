from optics import *
from marks import *
from threadpoolctl import threadpool_limits
from scipy.optimize import least_squares
from collections import defaultdict
import time, sys, os

cv2.setNumThreads(1)
import additional

additional.install()


def extended():
    if Path("atelier/real/extra.json").exists():
        for i, xy in json.load(open("atelier/real/extra.json")).items():
            mark(int(i), **xy)
    if Path("atelier/real/axles.json").exists():
        for i, ob in json.load(open("atelier/real/axles.json")).items():
            for k, v in ob.items():
                wheel(int(i), int(k), *v)


extended()
ids = sorted(marks)
names = list(D)
nC = len(ids)
nP = len(names)
P0 = np.array([D[k][0] for k in names], float)
Perr = np.array([D[k][1] for k in names])
# Common focal length, first and second radial terms, principal point
I0 = np.array([1082.0, 0.0, 0.0, 720.0, 540.0])
Isig = np.array([28.0, 0.026, 0.031, 2.0, 2.0])
# Estimate length to F axle, wheel outer flange Y, rim radius, F/R tyre loaded radius, hub centre Y
d0 = np.array([855, 921, 270, 352, 356, 882.0])
derr = np.array([50, 5, 3.0, 9, 9, 18])
# Auxiliary points, including named tire/rim centre measurements
T = np.linspace(0, np.pi * 2, 128, endpoint=False)
rimangle = np.stack((np.cos(T), np.zeros_like(T), np.sin(T)), axis=1)


def wheelpts(d, a, s):
    x, oy, r, hf, hr, hy = d
    return np.array([x + a * WB, s * (oy + 1.27 * a), hr if a else hf]) + r * rimangle, np.array(
        [x + a * WB, s * (hy + 1.27 * a), hr if a else hf]
    )


def prep(i):
    idx = []
    pts = []
    sigma = []
    sgn = []
    for k, v in marks[i].items():
        idx.append(names.index(k.lstrip("_")))
        sgn.append([1, side(i) * (-1 if k.startswith("_") else 1), 1])
        pts.append(v[:2])
        sigma.append(v[2] if len(v) > 2 else 1.9)
    return np.array(idx, dtype=int), np.array(pts, float), np.array(sigma)[:, None], np.array(sgn)


obs = {i: prep(i) for i in ids}
seeds = {
    0: -138,
    1: -126,
    2: -111,
    3: -100,
    4: -90,
    5: -78,
    6: -59,
    7: -40,
    8: -20,
    9: 0,
    10: 20,
    11: 42,
    12: 57,
    13: 75,
    14: 90,
    15: 108,
    16: 122,
    17: 139,
    18: 158,
    19: 180,
    20: -155,
    21: 157,
    22: 18,
    23: -21,
    24: -147,
}


def init_camera(i, P, I, d):
    idx, pixels, sigma, sgn = obs[i]
    obj = P[idx] * sgn
    for a, pts in wheels.get(i, {}).items():
        obj = np.vstack((obj, wheelpts(d, a, side(i))[1]))
        pixels = np.vstack((pixels, pts[:2]))
    w = seeds[i] * np.pi / 180
    t = np.array([2500, 0, 824])
    distance = 4800 if i not in (20, 21, 22, 23) else 4130
    eye = np.array(
        [2500 + distance * cos(w), distance * sin(w), 1280 if i not in (20, 21, 22, 23) else 620]
    )
    pose = pose_from(eye, t)

    def fun(p):
        return (project(np.r_[p, I], obj) - pixels).ravel()

    ans = least_squares(fun, pose, x_scale="jac", loss="soft_l1", f_scale=16, max_nfev=80)
    return ans.x


def unpack(x):
    return x[: nC * 9].reshape(nC, 9), x[nC * 9 : -8].reshape(nP, 3), x[-8:-6], x[-6:]


def pixel_jac(cam, P, I):
    R = cv2.Rodrigues(cam[:3])[0]
    f, k1, k2, cx, cy = I
    p, j = cv2.projectPoints(
        np.ascontiguousarray(P, dtype="d"),
        cam[:3],
        cam[3:],
        K(f, cx, cy),
        np.array([k1, k2, 0.0, 0.0]),
    )
    j[:, 6] += j[:, 7]
    return (
        p[:, 0],
        j[:, :6].reshape(-1, 2, 6),
        j[:, [6, 10, 11, 8, 9]].reshape(-1, 2, 5),
        j[:, 3:6].reshape(-1, 2, 3) @ R,
    )


def rim_jac(a, sgn, d):
    V, H = wheelpts(d, a, sgn)
    q = np.vstack([V, H])
    jac = np.zeros((len(q), 3, len(d)))
    jac[:, 0, 0] = 1
    jac[:-1, 1, 1] = sgn
    jac[:-1, :, 2] = rimangle
    jac[:, 2, 3 + a] = 1
    jac[-1, 1, 5] = sgn
    return q, jac


def equations(x, reports=False):
    C, P, I, d = unpack(x)
    m = len(x)
    f0 = nC * 9
    fx = m - 8
    fd = m - 6
    out = []
    jr = []
    logs = {}
    v = x[f0:]
    p0 = np.r_[P0.ravel(), I0[1:3], d0]
    sig = np.r_[Perr.ravel(), [0.019, 0.016], derr]
    J = np.zeros((len(sig), m))
    J[:, f0:] = np.diag(1 / sig)
    out.append((v - p0) / sig)
    jr.append(J)
    # Distance between two US license plate screw centers
    for key, target, tol in [("bolt", 88.9, 4), ("ms", 933, 12), ("hemi", 935, 13)]:
        h = names.index(key)
        v = P[h, 1]
        J = np.zeros((1, m))
        J[0, f0 + 3 * h + 1] = 1 / tol
        out.append(np.array([(v - target) / tol]))
        jr.append(J)
    for ci, (i, cc) in enumerate(zip(ids, C)):
        c = cc[:6]
        pp = cc[6:]
        intr = np.r_[pp[0], I, pp[1:]]
        ps = np.array([170.0, 31.0, 39.0])
        prior = np.array([1430, 720, 540.0])
        J = np.zeros((3, m))
        J[:, 9 * ci + 6 : 9 * ci + 9] = np.diag(1 / ps)
        out.append((pp - prior) / ps)
        jr.append(J)
        idx, pix, sd, signs = obs[i]
        r = len(idx)
        q, jc, ji, jp = pixel_jac(c, P[idx] * signs, intr)
        J = np.zeros((r, 2, m))
        J[:, :, 9 * ci : 9 * ci + 6] = jc
        J[:, :, fx:fd] = ji[:, :, [1, 2]]
        J[:, :, 9 * ci + 6 : 9 * ci + 9] = ji[:, :, [0, 3, 4]]
        for ax in range(3):
            J[np.arange(r), :, f0 + 3 * idx + ax] = jp[:, :, ax] * signs[:, ax : ax + 1]
        res = q - pix
        out.append((res / sd).ravel())
        jr.append((J / sd[:, :, None]).reshape(-1, m))
        if reports:
            logs[i] = dict(zip(marks[i], res.tolist()))
        for a, contact in wheels.get(i, {}).items():
            q, jd = rim_jac(a, side(i), d)
            n = len(q) - 1
            u, jc, ji, jp = pixel_jac(c, q, intr)
            taken = [
                n,
                n,
                u[:n, 0].argmin(),
                u[:n, 1].argmin(),
                u[:n, 0].argmax(),
                u[:n, 1].argmax(),
            ]
            dxy = np.arange(6) % 2
            JJ = np.zeros((6, m))
            ind = (taken, dxy)
            JJ[:, 9 * ci : 9 * ci + 6] = jc[ind]
            JJ[:, fx:fd] = ji[ind][:, [1, 2]]
            JJ[:, 9 * ci + 6 : 9 * ci + 9] = ji[ind][:, [0, 3, 4]]
            JJ[:, fd:] = (jp @ jd)[ind]
            sigma = np.array([2, 2, 2.3, 1.6, 2.3, 1.6])
            if abs(contact[4] - contact[2]) < 45:
                sigma *= 1.6
            if len(contact) > 6:
                sigma[:] = contact[6:]
            err = u[ind] - contact[:6]
            ok = np.array(contact[:6]) > 0
            out.append((err / sigma)[ok])
            jr.append((JJ / sigma[:, None])[ok])
            if reports:
                logs[i]["hub" + str(a)] = err[ok].tolist()
    if reports:
        return logs
    return np.concatenate(out), np.vstack(jr)


class Equations:
    x0 = None

    def evaluate(self, x):
        if self.x0 is None or np.any(x != self.x0):
            self.x0 = x.copy()
            self.val = equations(x)
        return self.val

    def loss(self, x):
        return self.evaluate(x)[0].copy()

    def derivative(self, x):
        return self.evaluate(x)[1].copy()


def solve(reuse=False):
    if reuse and (A / "cameras.json").exists():
        known = load_cameras()
        values = load_points()
    else:
        known = values = {}
    I = next(iter(known.values()))[6:] if known else np.array([1420.0, 0, 0, 720, 540.0])
    P = np.asarray([values.get(n, p) for n, p in zip(names, P0)])
    d = values.get("wheel", d0)
    current = np.array(
        [
            np.r_[known[i][:7], known[i][9:]]
            if i in known
            else np.r_[init_camera(i, P, I, d), I[[0, 3, 4]]]
            for i in ids
        ]
    )
    x = np.r_[current.ravel(), P.ravel(), I[1:3], d]
    eq = Equations()
    for scale in [2.4] if reuse else [6.0, 2.4]:
        r = least_squares(
            eq.loss,
            x,
            jac=eq.derivative,
            x_scale="jac",
            loss="soft_l1",
            f_scale=scale,
            max_nfev=80,
            ftol=2e-8,
        )
        print("solve", r.nfev, r.cost)
        x = r.x
    C, P, I, d = unpack(r.x)
    print("Lens", I, "Wheels", d)
    logs = equations(r.x, True)
    cams = {}
    for i, c in zip(ids, C):
        cams[i] = np.r_[c[:7], I, c[7:]].tolist()
        err = {k: float(np.linalg.norm(v)) for k, v in logs[i].items()}
        print(
            "%02d" % i,
            "eye",
            position(c).round().astype(int),
            "intr",
            c[6:].round().astype(int),
            "med %.1f" % np.median(list(err.values())),
            "high",
            ", ".join(
                k + " " + str(np.round(logs[i][k], 1))
                for k in sorted(err, key=err.get, reverse=True)
                if err[k] > 6
            ),
        )
    for k, p, q in zip(names, P, P0):
        print(k, p.round(1), "shift", (p - q).round())
    json.dump(cams, open(A / "cameras.json", "w"), indent=1)
    json.dump(
        dict(zip(names + ["wheel"], P.tolist() + [d.tolist()])),
        open(A / "points.json", "w"),
        indent=1,
    )
    json.dump(logs, open(WORK / "err.json", "w"), indent=1)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        solve("reuse" in sys.argv)
