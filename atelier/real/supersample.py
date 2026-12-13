"""Object-space proposals, followed by higher sample counts in Cycles.
Read and resolve floating-point radiance before lens filtering. This pass
never imports the comparison harness or photographic inputs.
"""

import os, json
from pathlib import Path
from optics import WORK, cv2, np
from scipy.ndimage import find_objects, label


def proposals(src, i, sc):
    protocol = os.getenv("SUBPIXELS", "")
    if not protocol:
        return []
    path = (WORK / (src + "-solar.json")) if protocol == "auto" else Path(protocol)
    proposals = json.loads(path.read_text()).get(str(i), [])
    mask = np.zeros((1080, 1440), np.uint8)
    r = sc.render
    x0, x1, y0, y1 = 0, 1440, 0, 1080
    if r.use_border:
        x0, x1 = np.rint(1440.0 * np.array([r.border_min_x, r.border_max_x])).astype(int)
        y0, y1 = np.rint(1080.0 * np.array([1.0 - r.border_max_y, 1.0 - r.border_min_y])).astype(
            int
        )
    for box, keys, n in proposals[: int(os.getenv("SUN_BOXES", "19"))]:
        x, y, X, Y = box
        if n < 2 and X - x < 19 and Y - y < 19 and len(proposals) > 6:
            continue
        mask[max(0, y - 4) : min(1080, Y + 4), max(0, x - 4) : min(1440, X + 4)] = 1
    if not mask.any():
        return []
    # Merge small neighbouring tiles where the cost of another render
    # would be greater than casting the additional rays between them.
    out = []
    for y, x in find_objects(label(mask)[0]):
        out.append([x.start, y.start, x.stop, y.stop])
    while len(out) > 1:

        def area(p):
            return (p[2] - p[0]) * (p[3] - p[1])

        def cost(i, j):
            a, b = out[i], out[j]
            m = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
            return area(m) - area(a) - area(b), i, j, m

        delay, j, k, rect = min(cost(j, k) for j in range(len(out)) for k in range(j))
        if delay > int(os.getenv("SUN_COST", "1061")):
            break
        out.pop(j)
        out[k] = rect
    result = []
    for a, b, d, e in out:
        x = max(x0, a)
        y = max(y0, b)
        X = min(x1, d)
        Y = min(y1, e)
        if X - x > 8 and Y - y > 8:
            result.append([x, y, X, Y])
    return result


def highres(sc, args, i, path):
    import bpy

    areas = proposals(args.src, i, sc)
    if not areas:
        return
    r = sc.render
    cy = sc.cycles
    w, h = r.resolution_x, r.resolution_y
    keep = []

    def turn(o, **kw):
        for k, v in kw.items():
            keep.append((o, k, getattr(o, k)))
            setattr(o, k, v)

    level = int(os.getenv("SUN_DUP", "2"))
    samples = int(os.getenv("SUN_SAMPLES", "139"))
    tmpdir = path.parent
    dst = tmpdir / f"_micro_{i:02}.exr"
    raw = cv2.imread(str(path), -1)
    tmp = raw.copy()
    scale = w / 1440.0
    if os.getenv("PRESERVE_PLATE"):
        os.replace(path, path.parent / ("base-" + path.name))
    print("REFINEMENT", i, len(areas), level, samples, flush=True)
    turn(
        r,
        resolution_x=w * level,
        resolution_y=h * level,
        use_border=True,
        use_crop_to_border=True,
        filter_size=1.08,
        filepath=str(dst.resolve()),
    )
    turn(cy, samples=samples, use_denoising=False, use_adaptive_sampling=False)
    turn(r, border_min_x=0.0, border_max_x=1.0, border_min_y=0.0, border_max_y=1.0)
    try:
        for box in areas:
            x, y, X, Y = np.rint(np.asarray(box) * scale).astype(int).tolist()

            # Blender truncates the integer pixel boundary. Bias to the interior
            # of the corresponding integer interval to avoid a round-off error.
            def edge(a, b):
                return min(1.0, (a + 0.116 / level) / b)

            r.border_min_x = 0.0
            r.border_max_x = 1.0
            r.border_min_y = 0.0
            r.border_max_y = 1.0
            r.border_min_x = edge(x, w)
            r.border_max_x = edge(X, w)
            r.border_min_y = edge(h - Y, h)
            r.border_max_y = edge(h - y, h)
            bpy.ops.render.render(write_still=True)
            micro = cv2.imread(str(dst), -1)
            if micro.shape[0] != (Y - y) * level or micro.shape[1] != (X - x) * level:
                raise ValueError((micro.shape, (Y - y) * level, (X - x) * level, box))
            # Average the extra rays, fading to the normal estimator over the
            # outer four pixels. There is no change of exposure or light source.
            mid = cv2.resize(micro, (X - x, Y - y), interpolation=cv2.INTER_AREA)
            yy, xx = np.mgrid[y:Y, x:X]
            border = np.minimum(np.minimum(xx - x, X - 1 - xx), np.minimum(yy - y, Y - 1 - yy))
            weight = np.minimum(1.0, border / (4.1 * scale)).astype("f")
            weight = weight * weight * (3 - 2 * weight)
            tmp[y:Y, x:X] += (mid - tmp[y:Y, x:X]) * weight[..., None]
            dst.unlink(missing_ok=True)
        cv2.imwrite(str(path), tmp, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF])
    finally:
        for o, k, v in reversed(keep):
            setattr(o, k, v)
        if not path.exists():
            cv2.imwrite(str(path), raw, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF])
