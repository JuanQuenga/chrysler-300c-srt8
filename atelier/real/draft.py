"""Project spatial design curves to the production car. Only actual photos are used."""

from optics import *
from marks import side
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from board import shot
from threadpoolctl import threadpool_limits
import functools

cv2.setNumThreads(2)
C = load_cameras("fit-cameras")
P = load_points("fit-points")


def uv(i, p):
    return project(C[i], np.asarray(p) * [1, side(i), 1])


def length(p):
    return np.linalg.norm(p, axis=-1)


def unit(p):
    return p / length(p)[..., None].clip(1e-9)


def arc(p):
    t = np.r_[0, np.cumsum(length(np.diff(p, axis=0)))]
    return t / t[-1]


def sample(p, n=100):
    return CubicSpline(arc(p), p, bc_type="natural")(np.linspace(0, 1, n))


def solve_pt(table, prior=None, sigma=50, loss="soft_l1"):
    def cost(p):
        out = np.hstack([uv(abs(i), p * [1, 1 if i >= 0 else -1, 1]) - u for i, u in table.items()])
        if prior is not None:
            out = np.r_[out, (p - prior) / sigma]
        return out

    x = least_squares(cost, [2200, 700, 750] if prior is None else prior, loss=loss).x
    return x, cost(x)[: len(table) * 2].reshape(-1, 2)


def line_delta(q, target, axis=None):
    # measured polylines ordered but need no point correspondences
    b = np.asarray(target)
    u = q[1:] - q[:-1]
    d = b[:, None, :] - q[None, :-1, :]
    t = (d * u).sum(-1) / (u * u).sum(-1).clip(0.00001)
    r = d - u * t.clip(0, 1)[..., None]
    j = (r * r).sum(-1).argmin(1)
    return r[np.arange(len(r)), j]


def multiview(cost, x0, n=50):
    with threadpool_limits(limits=1):
        return least_squares(cost, x0, loss="soft_l1", f_scale=1.2, max_nfev=n).x


def issue(
    curves, ids, dst="inspect", maxsize=(440, 260), cols=3, pad=16, zoom=2.0, line=1, cp=False
):
    """Cropped side-by-side detail overlays with consistent curve colors and letterboxing."""
    if type(curves) != dict:
        curves = {(61, 252, 225): curves}
    parts = []
    for i in ids:
        im = np.array(shot(i))
        projected = {k: [uv(i, x) for x in paths] for k, paths in curves.items()}
        lines = np.vstack([q for rows in projected.values() for q in rows])
        lo = np.maximum(0, np.floor(lines.min(axis=0) - pad).astype(int))
        hi = np.minimum([1440, 1080], np.ceil(lines.max(axis=0) + pad).astype(int))
        x, y = lo
        w, h = hi - lo
        scale = min(maxsize[0] / w, maxsize[1] / h, zoom)
        q = cv2.resize(
            im[y : y + h, x : x + w], None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4
        )
        for col, paths in projected.items():
            for p in paths:
                pts = (p - lo + 0.5) * scale - 0.5
                cv2.polylines(
                    q, [np.rint(pts * 16).astype("i")], False, col, line, cv2.LINE_AA, shift=4
                )
                if cp:
                    for ctr in pts[:: max(1, len(pts) // 8)]:
                        cv2.circle(
                            q,
                            tuple(np.rint(ctr * 16).astype("i")),
                            24,
                            col,
                            -1,
                            cv2.LINE_AA,
                            shift=4,
                        )
        box = np.full((maxsize[1] + 2, maxsize[0] + 2, 3), [32, 36, 40], dtype=np.uint8)
        h0, w0 = q.shape[:2]
        dy = (len(box) - h0) // 2
        dx = (box.shape[1] - w0) // 2
        box[dy : dy + h0, dx : dx + w0] = q
        cv2.putText(
            box, str(i), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (248, 246, 230), 1, cv2.LINE_AA
        )
        parts.append(box)
    while len(parts) % cols:
        parts.append(np.zeros_like(parts[0]))
    cv2.imwrite(
        str(WORK / (dst + ".png")),
        np.vstack([np.hstack(parts[i : i + cols]) for i in range(0, len(parts), cols)])[..., ::-1],
    )


def station(seq, origin=0):
    return np.r_[origin, np.array(seq).cumsum() + origin]


def XYZ(a, b, c):
    return np.stack(np.broadcast_arrays(a, b, c), axis=-1)
