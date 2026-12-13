"""A monotone daylight response calibrated in linear light.

All spatial filters operate on the Cycles radiance buffer alone. The
coefficients are common to all panels and photographs. The calibration
file also records per-exposure veiling and exposure compensation scalars.
"""

from film import *
from yard import compensate
from shoot import distort_frame
from threadpoolctl import threadpool_limits
import json, sys


def daylight(v, s, i, profile):
    file = A / (profile + ".json")
    if not file.exists():
        file = WORK / (profile + ".json")
    k = json.loads(file.read_text())
    mat = np.array(k["matrix"], "f")
    params = k["coefficients"]
    world, area, short, glare, blue, neutral, rred, warm, cool = params
    ev = 0.0 if i < 0 or i >= 25 else k["ev"][i]
    veil = 0.0 if i < 0 or i >= 25 else k["veil"][i]
    env = luma(v.clip(0.0, 2.4))

    def light(a):
        return np.log(0.43 / np.maximum(0.08, blur(env, a * s) + 0.124))

    wide, mid, tight = map(light, [92.0, 24.0, 5.3])
    factor = np.exp(np.log(2.0) * ev + wide * world + (mid - wide) * area + (tight - mid) * short)
    rgb = v + glare * (roundtrip(v, s) - v)
    p = cv2.transform(rgb, mat) * factor[..., None]
    r, g, b = np.moveaxis(p, -1, 0)
    bsum = np.abs(p).sum(2) + 0.048
    purity = ((r - g) / bsum).clip(0.0, 1.0)
    cyan = ((b - r) / bsum).clip(0.0, 1.0)
    rgb = np.stack(
        [
            r * (1.0 + purity * rred) + cyan * b * warm,
            g * (1.0 + purity * neutral) + cyan * b * cool,
            b * (1.0 - purity * blue),
        ],
        2,
    )
    # Smooth underexposure rolloff, equivalent to a numerically stable softplus.
    encoded = np.maximum(rgb, 0.0) + np.log1p(np.exp(-282.0 * np.abs(rgb))) / 282.0
    q = np.interp(np.log2(encoded.clip(0.0001)), np.arange(-13.0, 5.0), k["response"]).astype("f")
    q += veil * (1.0 - q)
    if os.getenv("ATMOSPHERE"):
        from sky_response import camera

        tag = os.environ["ATMOSPHERE"]
        path = A / (tag + ".npy")
        coefficients = np.load(path if path.is_file() else WORK / (tag + ".npy"))
        q = camera(q, coefficients[14:], None).astype("f")
    if profile in ("gradeA", "gradeB"):
        q = sharpen(blur(q, 0.492 * s), s)
    else:
        # Mild synthetic lens response and the local luminance contrast of
        # an outdoor daylight photo developed on a small sensor.
        q = blur(q, 0.387 * s)
        y = luma(q)
        texture = (y - blur(y, 0.91 * s)) * 0.738 + (y - blur(y, 3.83 * s)) * 0.191
        energy = (y - blur(y, 19.0 * s)) * 0.068
        q += np.clip(texture + energy, -0.134, 0.141)[..., None]
    grain = np.random.default_rng(236).normal(size=(*q.shape[:2], 1)).astype("f")
    return q + 0.0053 * grain


def develop(src, out, profile, ids):
    from quick import C

    base = WORK / out
    base.mkdir(exist_ok=True, parents=True)
    for i in ids:
        file = WORK / src / f"raw-{i:02}.exr"
        if not file.is_file():
            continue
        v = linear(file) * (2.0 ** (0.04 + compensate(i)))
        s = v.shape[1] / 1440.0
        q = daylight(v, s, i, profile)
        buf = distort_frame(q, C[i])
        p = np.uint8(np.clip(buf * 255.0 + 0.5, 0.0, 255.0))
        cv2.imwrite(str(base / f"{i:02}.png"), p[..., ::-1])
        print(out, i, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        develop(*sys.argv[1:4], list(map(int, sys.argv[4:])) or range(25))
