"""Refine the cropped multi-view camera bundle using independent epipolar residuals.
A soft Cauchy loss downweights paint highlights and repeated siding.
"""

from bundle import *
from survey import *
from scipy.sparse import csr_matrix
from scipy.linalg import solve as linear


def start(cname="cameras", pname="points"):
    known = load_cameras(cname)
    values = load_points(pname)
    I = next(iter(known.values()))[6:]
    P = np.asarray([values.get(n, p) for n, p in zip(names, P0)])
    d = values.get("wheel", d0)
    current = np.array([np.r_[known[i][:7], known[i][9:]] for i in ids])
    return np.r_[current.ravel(), P.ravel(), I[1:3], d]


def data(x):
    C, P, I, d = unpack(x)
    return {i: np.r_[c[:7], I, c[7:]] for i, c in zip(ids, C)}, dict(
        zip(names + ["wheel"], list(P) + [d])
    )


def output(x, label=""):
    C, P = data(x)
    for f, u in [("cameras", C), ("points", P)]:
        json.dump(
            {k: v.tolist() for k, v in u.items()}, open(A / (label + f + ".json"), "w"), indent=1
        )


def getmat(C):
    R = np.array([rotation(c) for c in C])
    xyz = -np.einsum("ic,icd->id", C[:, 3:6], R)
    return R, xyz


def undist(uv, cc, dist):
    p = (uv - cc[:, 7:9]) / cc[:, 6:7]
    d = (p * p).sum(axis=1)
    a = np.ones_like(d)
    for _ in range(4):
        q = d * a * a
        a = 1 / (1 + q * (dist[0] + dist[1] * q))
    r = np.ones((len(uv), 3))
    r[:, :2] = p * a[:, None]
    return r


class Epipolar:
    def __init__(self, pixels):
        self.u = pixels[:, 2:4]
        self.v = pixels[:, 4:6]
        self.i = pixels[:, 0].astype(int)
        self.j = pixels[:, 1].astype(int)
        self.vehicle = pixels[:, 6].astype(bool)
        self.src = pixels

    def geom(self, C, dist, U, idx):
        R, eye = getmat(C)
        r = np.einsum("ia,iab->ib", undist(U, C[idx], dist), R[idx])
        return r, eye[idx], R[idx], C[idx, 6]

    def err(self, a, b):
        r, x, R, f = a
        s, y, Q, g = b
        t = y - x
        n = np.cross(t, r)
        m = np.cross(s, t)
        bottom = (np.einsum("ij,ikj->ik", n, Q[:, :2]) ** 2).sum(1) / g**2 + (
            np.einsum("ij,ikj->ik", m, R[:, :2]) ** 2
        ).sum(1) / f**2
        return dot(n, s) / np.sqrt(np.maximum(bottom, 1.0e-7))

    def calc(self, x, jac=True):
        C, P, I, d = unpack(x)
        i = self.i
        j = self.j
        a = self.geom(C, I, self.u, i)
        b = self.geom(C, I, self.v, j)
        err = self.err(a, b)
        if not jac:
            return err
        flags = [1.0e-7] * 3 + [0.0005] * 3 + [0.0001] * 3
        J = np.zeros((len(err), 20))
        for t, h in enumerate(flags):
            D = C.copy()
            D[:, t] += h
            J[:, t] = (self.err(self.geom(D, I, self.u, i), b) - err) / h
            J[:, 9 + t] = (self.err(a, self.geom(D, I, self.v, j)) - err) / h
        for t in range(2):
            d = I.copy()
            d[t] += 1.0e-7
            J[:, 18 + t] = (
                self.err(self.geom(C, d, self.u, i), self.geom(C, d, self.v, j)) - err
            ) / 1.0e-7
        col = np.hstack(
            [
                9 * i[:, None] + np.arange(9),
                9 * j[:, None] + np.arange(9),
                np.tile(np.arange(len(x) - 8, len(x) - 6), (len(err), 1)),
            ]
        )
        return err, csr_matrix(
            (J.ravel(), col.ravel(), np.arange(0, len(err) * 20 + 1, 20)), shape=(len(err), len(x))
        )


def faststep(x, measure, scale=1.0, w=1.0, steps=10, extra=None):
    alpha = 1.0e-4
    for it in range(steps):
        e, j = equations(x)
        # Pose and manual feature priors
        robust = 1 / (1 + (e / 1.85) ** 2) ** 0.52
        q = robust * e
        H = j.T @ (robust[:, None] * j)
        g = j.T @ q
        # Pin residual radial distortion to phone post-processing range
        H[-8, -8] += 1 / 0.011**2
        g[-8] += x[-8] / 0.011**2
        # Radial matching constraint from many independent image pairs
        r, Q = measure.calc(x)
        wt = (np.where(measure.vehicle, 1.0, 0.60) * w) / (1 + (r / scale) ** 2)
        WQ = Q.multiply(wt[:, None])
        H += (Q.T @ WQ).toarray()
        g += Q.T @ (wt * r)
        if extra is not None:
            h, k = extra(x)
            H += h
            g += k
        dv = linear(H + np.diag(np.diag(H) * alpha), -g, assume_a="pos")
        x = x + dv
        if it in (0, steps - 1):
            print(
                "step %d median raw pair residual %.3f car %.3f, inliers <1px %d. Median manual std %.2f. k %.4f. max step %.3f"
                % (
                    it,
                    np.median(abs(r)),
                    np.median(abs(r[measure.vehicle])),
                    sum(abs(r) < 1),
                    np.median(abs(e)),
                    x[-8],
                    abs(dv).max(),
                ),
                flush=True,
            )
        alpha = max(3.0e-8, alpha * 0.6)
    return x


def summarize(x):
    C, P, I, d = unpack(x)
    print("Lens", I, "axles", d)
    logs = equations(x, True)
    cams = data(x)[0]
    for i, c in zip(ids, C):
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
                if err[k] > 7
            ),
        )
    for k, p, q in zip(names, P, P0):
        print(k, p.round(1))
    json.dump(logs, open(WORK / "err.json", "w"), indent=1)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        x = start()
        pix = np.load(WORK / "ties.npy")
        ep = Epipolar(pix)
        for a, b, n in [(5, 0.25, 11), (2, 0.6, 10), (1.1, 1.0, 13), (0.68, 2.0, 14)]:
            x = faststep(x, ep, a, b, n)
            err = ep.calc(x, False)
            if a == 2:
                pix = pix[abs(err) < 5]
                ep = Epipolar(pix)
        summarize(x)
        output(x, "fit-")
