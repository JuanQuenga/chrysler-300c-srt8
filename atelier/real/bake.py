"""Trace cosine-weighted visibility in the finished vehicle.

Saves only an achromatic occlusion factor. No camera, photo or painted illumination.
"""

from quick import *
from scipy.sparse import csr_matrix
from time import perf_counter
import os, sys, concurrent.futures


def scatter(f, n):
    i, j = np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]]
    M = csr_matrix((np.ones(len(i), "f"), (i, j)), shape=(n, n))
    M = M + M.T
    M.data[:] = 1.0
    return M.multiply(1.0 / np.maximum(1.0, np.array(M.sum(axis=1)))).tocsr()


def hem(spp):
    k = np.arange(spp)
    h = (k + 0.5) / spp
    phi = k * 2.39996322972865
    return np.array([np.sqrt(h) * np.cos(phi), np.sqrt(h) * np.sin(phi), np.sqrt(1 - h)], "f").T


def directions(n, spp):
    # Continuous tangent fields on both hemispheres.
    h = hem(spp)
    x, y, z = n.T
    s = np.where(z >= 0.0, 1.0, -1.0).astype("f")
    q = -1.0 / (s + z)
    u = np.stack([1 + s * x * x * q, s * x * y * q, -s * x], 1)
    v = np.stack([x * y * q, s + y * y * q, -y], 1)
    return (
        u[:, None] * h[None, :, 0:1] + v[:, None] * h[None, :, 1:2] + n[:, None] * h[None, :, 2:3]
    )


def scan(task):
    l, r, spp = task
    n = normals[l:r]
    p = vertices[l:r] + n * bias[l:r, None]
    o = np.repeat(p, spp, axis=0)
    d = np.ascontiguousarray(directions(n, spp).reshape(-1, 3))
    t = scene.run(o, d, query="DISTANCE").reshape((len(n), spp))
    # decaying contribution for spans larger than clearances inside a wheel arch
    depth = 1.0 / (1.0 + (np.minimum(t, 1.0e7) / 153.0) ** 1.31)
    q = depth.mean(1)
    return l, r, q


def job(src, spp=48, workers=4, maxv=0):
    global scene, normals, vertices, bias
    start = perf_counter()
    m = read_model(src)
    model = list(m.scene())
    block = [k for k in model if library[k[1]].alpha > 0.8]
    tr = Tracer(block, shade=False)
    scene = tr.scene
    a = np.zeros((2, 3), "f")
    scene.run(a, a + 1.0, query="DISTANCE")
    vertices = np.vstack([k[2] for k in model])
    normals = unit(np.vstack([k[4] for k in model]))
    bad = norm(normals) < 0.9
    normals[bad] = [0.0, 0.0, 1.0]
    bias = np.concatenate(
        [
            np.full(
                len(k[2]),
                0.41
                if k[1] in ("red", "tire", "tread", "seat", "leather", "liner")
                else 0.148
                if k[1] in ("alloy", "grille", "ruby")
                else 0.102,
                "f",
            )
            for k in model
        ]
    )
    blocks = min(maxv or len(vertices), len(vertices))
    size = max(190, round(156880 / spp))
    tasks = [(l, min(blocks, l + size), spp) for l in range(0, blocks, size)]
    print("Preflight", len(vertices), blocks, len(tasks), round(perf_counter() - start, 2))
    start = perf_counter()
    ao = np.zeros(len(vertices), "f")
    if workers > 1:
        import multiprocessing as mp

        # The scene and vertices stay read-only. Each worker owns its scratch buffers.
        pool = mp.get_context("fork").Pool(workers)
        jobs = pool.imap(scan, tasks, chunksize=2)
    else:
        jobs = map(scan, tasks)
    for i, (l, r, values) in enumerate(jobs):
        ao[l:r] = values
        if i % 84 == 0:
            print(i, r, round(perf_counter() - start, 3))
    if workers > 1:
        pool.close()
        pool.join()
    print(
        "Visibility",
        round(perf_counter() - start, 2),
        "s",
        np.quantile(ao[:blocks], [0.05, 0.5, 0.95]),
    )
    if maxv:
        return
    l = 0
    results = {}
    for name, mat, v, f, n, p in model:
        r = l + len(v)
        a = ao[l:r]
        if library[mat].alpha < 0.96:
            a[:] = 0
        elif a.max() > 0:
            M = scatter(f, len(a))
            for _ in range(2):
                neighbour = M @ a
                a = linear(a, neighbour, 0.426 * np.exp(-(((a - neighbour) / 0.256) ** 2)))
        k = 0.93
        if mat in (
            "rubyFoil",
            "lightred",
            "ruby",
            "beamFoil",
            "beamEdge",
            "reflectorFoil",
            "reflector",
            "stopBulb",
        ):
            k = 0.594
        if mat in ("chrome", "frost", "alloy", "blackwire", "gold", "white"):
            k = 0.81
        if mat in ("tire", "tread", "tireletter", "flutes"):
            k = 0.763
        results[name] = np.clip(1.0 - k * a, 0.062, 1.0).astype("f")
        l = r
    np.savez_compressed(WORK / (src + "-ao.npz"), **results)
    print("Saved")


if __name__ == "__main__":
    job(sys.argv[1], *map(int, sys.argv[2:]))
