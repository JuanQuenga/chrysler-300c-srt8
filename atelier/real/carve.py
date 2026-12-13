"""Combine all 25 calibrated views into a dense, symmetric visual hull and section grids."""

from optics import *
from time import time
import ctypes as ct, sys, os
from scipy.ndimage import gaussian_filter
import trimesh as tm
from skimage.measure import marching_cubes


def fields(C):
    arr = []
    cams = []
    for i, c in C.items():
        m = cv2.imread(str(WORK / f"profiles/{i:02}.png"), 0)
        mb = np.uint8(m > 127)
        d1 = cv2.distanceTransform(mb, cv2.DIST_L2, 5)
        d2 = cv2.distanceTransform(1 - mb, cv2.DIST_L2, 5)
        sdf = d1 - d2
        sdf += m.astype("f") / 255 - mb
        sdf -= 0.5 * np.sign(sdf)
        arr.append(np.ascontiguousarray(sdf, "f"))
        cams.append(np.r_[np.column_stack((rotation(c), c[3:6])).ravel(), c[6:]])
    return np.ascontiguousarray(cams, dtype="f"), np.ascontiguousarray(arr, dtype="f")


def carve(C, step=5, threads=9):
    start = time()
    cams, images = fields(C)
    x0, y0, z0 = -100.0, 0.0, -100.0
    dims = [len(np.arange(a, b, step)) for a, b in [(x0, 5100), (y0, 1150), (z0, 1590)]]
    out = np.zeros(dims, dtype="int16")
    func = ct.CDLL(str(A / "model/carve.so")).envelope
    print("grid", dims, "views", len(C), "seconds", time() - start, flush=True)
    func(
        len(C),
        ct.c_void_p(cams.ctypes.data),
        ct.c_void_p(images.ctypes.data),
        *dims,
        *map(ct.c_float, (x0, y0, z0, step)),
        ct.c_void_p(out.ctypes.data),
        threads,
    )
    print("field time", time() - start, flush=True)
    return out


def build(src, step):
    # Keep the raw voxel field and avoid smoothing individual decorative parts.
    v = gaussian_filter(src, sigma=6.0 / step, output=np.float32)
    vx, fac, norm, val = marching_cubes(
        v, 0.0, spacing=(step, step, step), allow_degenerate=False, gradient_direction="ascent"
    )
    vx += [-100, 0, -100]
    s = tm.Trimesh(vx, fac, process=False)
    if s.volume < 0:
        s.invert()
    return s


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    label = sys.argv[2] if len(sys.argv) > 2 else "fit-"
    C = load_cameras(label + "cameras")
    v = carve(C, k)
    np.save(WORK / (label + "hull.npy"), v)
    m = build(v, k)
    other = m.copy().apply_scale([1, -1, 1])
    model = tm.util.concatenate((m, other))
    print("bounds", model.bounds, "faces", len(model.faces))
    model.export(WORK / (label + "hull.ply"))
