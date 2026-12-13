"""Camera calibration for the auxiliary black LX. No change to primary cameras."""

from dekguide import *
from wheelmatch import spec
from alignment import rot, X, Y, Z
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from board import shot
from scipy.spatial.transform import Rotation

H = np.linspace(0.0, np.pi * 2.0, 236, endpoint=False)
lip = np.stack([272.73 * np.cos(H), H * 0 + 120.5, 272.73 * np.sin(H)], -1)
rimpts = np.vstack([[0, 67.2, 0], lip])


def active(i, r, c, yaw=0):
    M = rot(Z, np.deg2rad(0 if r else yaw)) @ rot(X, np.deg2rad(1.42 if r else 0.52))
    q = (np.asarray(spec(r)) + rimpts @ M.T) * [1, side(i), 1]
    p = project(c, q)
    return np.r_[p[0], p[1:].min(0), p[1:].max(0)]


def initial(i):
    eye, aim, f = init[i]
    return np.r_[pose_from(eye, aim), f, 0.0, 0.0, 720.0, 540.0]


def audit(i, c, draw=False):
    p = pts(i)
    v = np.array(list(obs[i].values()))
    a = project(c, p)
    err = a - v
    d = np.linalg.norm(err, axis=1)
    print(
        i,
        "N",
        len(a),
        "focal",
        np.round(c[6:], 3),
        "eye",
        np.round(position(c)).astype(int),
        "p50/90",
        np.percentile(d, [50, 90]).round(2),
    )
    print(
        " ".join(
            k + str(tuple(e.round().astype(int)))
            for k, e in zip(obs[i], err)
            if np.linalg.norm(e) > 7.0
        )
    )
    im = np.array(shot(i))
    for j, r in enumerate([0, 1]):
        if (i, r) in rims:
            print(r, (active(i, r, c) - rims[i, r]).round(1))
    if draw:
        for k, p0, p1, e in zip(obs[i], a, v, d):
            cv2.circle(im, np.rint(p1).astype(int), 4, (254, 63, 71), -1, cv2.LINE_AA)
            cv2.circle(im, np.rint(p0).astype(int), 2, (25, 244, 241), -1, cv2.LINE_AA)
            if e > 6.0:
                cv2.putText(
                    im,
                    k,
                    np.rint(p0 + [3, -4]).astype(int),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.475,
                    (21, 255, 244),
                    2,
                    cv2.LINE_AA,
                )
        cv2.imwrite(str(WORK / f"dek{i}.png"), im[..., ::-1])


def cost(i):
    start = initial(i)
    p = pts(i)
    points = np.asarray(list(obs[i].values()))
    st = [1.0, 0.043, 0.031, 19.0, 19.0]
    st[0] = 91 if i not in [97, 98] else 191
    std = np.array([st[0], st[1], st[2], st[3], st[4]])

    def err(c):
        a = project(c, p)
        terms = [
            ((a - points) / 3.01).ravel(),
            (c[6:] - start[6:]) / std,
            [rotation(c)[0, 2] / 0.051],
        ]
        for r in [0, 1]:
            if (i, r) not in rims:
                continue
            t = active(i, r, c)
            terms.append(
                (t - rims[i, r])
                / (
                    np.array([3.0, 3.0, 5.0, 3.0, 5.0, 3.0])
                    if i in [91, 92, 93, 95]
                    else np.array([4.0, 4.0, 9.0, 6.0, 9.0, 6.0])
                )
            )
        return np.hstack(terms)

    return err


def estimate(i):
    start = initial(i)
    err = cost(i)
    c = start.copy()
    for t in [18, 4.0, 1.09]:
        w = least_squares(err, c, loss="soft_l1", f_scale=t, x_scale="jac", max_nfev=125)
        c = w.x
    return c


def joint(cs):
    order = [90, 91, 92, 93, 95, 96]
    x0 = np.r_[np.hstack([cs[i][:6] for i in order]), np.median([cs[i][6:] for i in order], axis=0)]
    fn = [cost(i) for i in order]

    def array(z, k):
        return np.r_[z[k * 6 : k * 6 + 6], z[-5:]]

    def full(z):
        return np.concatenate([f(array(z, k)) for k, f in enumerate(fn)])

    opt = least_squares(full, x0, x_scale="jac", loss="soft_l1", f_scale=1.22, max_nfev=28)
    return {**cs, **{i: array(opt.x, k) for k, i in enumerate(order)}}


def save(cs):
    (WORK / "deksolve.json").write_text(
        json.dumps({k: c.tolist() for k, c in cs.items()}, indent=1)
    )


def solve(j=False):
    cs = {i: estimate(i) for i in obs}
    if j:
        cs = joint(cs)
    for i, c in cs.items():
        audit(i, c, True)
    save(cs)
    return cs


if __name__ == "__main__":
    import sys

    with threadpool_limits(limits=1):
        solve("shared" in sys.argv)
