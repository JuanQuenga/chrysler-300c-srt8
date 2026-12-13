"""Calibrate the clear sky from directions and smooth color patches.
The resulting model is continuous in altitude and angular solar distance.
All coefficients are constant between cameras and independent of the car.
"""

from quick import *
from winterlight import illuminate
from yard import compensate
from scipy.optimize import least_squares
from scipy.ndimage import uniform_filter
import sys, cv2

sun = unit(np.array([-2.13, -0.878, 1.0]))


def samples():
    records = []
    for i in range(25):
        q = np.array(shot(i))[:245].astype("f")
        r, g, b = split(q)
        a = (b > 198.0) & (g > 104.0) & (b > g * 1.13) & (g > r + 16.0) & (r < 194.0)
        a = cv2.erode(a.astype("uint8"), np.ones((15, 15), "uint8"))
        rng = np.random.default_rng(i)
        y, x = np.where(a > 0)
        if len(y) < 40:
            continue
        ix = rng.choice(len(x), 170)
        uv0 = np.stack([x[ix], y[ix]], 1)
        v = unit(rays(C[i], uv0))
        target = cv2.blur(q, (7, 7))[y[ix], x[ix]]
        d = np.arccos((v @ sun).clip(-1.0, 1.0))
        a = v[:, 2]
        ok = (a > 0.086) & (d > 0.163) & (v[:, 1] * 0 == 0)
        records.append(
            np.column_stack(
                [
                    d[ok],
                    a[ok],
                    v[ok],
                    target[ok],
                    i * np.ones(np.sum(ok)),
                    np.ones(np.sum(ok)) * compensate(i),
                ]
            )
        )
    ds = np.vstack(records)
    np.save(WORK / "atmosphere-patches.npy", ds)
    return ds


def profile():
    return json.loads((A / "day6.json").read_text())


def encode(v, ev, veil, adapt, settings, p):
    # Approximate the middle of a broad sky patch before sharper image filtering
    world, area, short, glare, blue, neutral, rred, warm, cool = settings["coefficients"]
    r = v * 2.0 ** (ev[:, None] + 0.04)
    y = r.clip(0.0, 2.4) @ [0.252, 0.65, 0.098]
    factor = 2.0**adapt * (0.43 / np.maximum(0.08, y + 0.124)) ** world
    raw = (r + glare * 0.242 * np.maximum(0.0, r - 0.66)) * factor[:, None]
    raw = raw @ np.array(settings["matrix"]).T
    red, green, blue0 = split(raw)
    purity = ((red - green) / (abs(raw).sum(1) + 0.048)).clip(0.0, 1.0)
    cyan = ((blue0 - red) / (abs(raw).sum(1) + 0.048)).clip(0.0, 1.0)
    rgb = np.stack(
        [
            red * (1.0 + purity * rred) + cyan * blue0 * warm,
            green * (1.0 + purity * neutral) + cyan * blue0 * cool,
            blue0 * (1.0 - purity * blue),
        ],
        1,
    )
    q = np.interp(np.log2(rgb.clip(0.0001)), np.arange(-13, 5), settings["response"])
    return q + (1.0 - q) * veil[:, None]


def camera(q, p, v):
    r, g, b = split(q)
    chroma = (b - r).clip(0.0, 0.78) * step(0.0, 0.096, b - g) * step(0.018, 0.214, g - r)
    w = chroma * step(0.456, 0.81, b)
    glow = step(0.48, 0.91, g)
    # Blue saturation and highlight compression apply to the entire image.
    return xyz(r - w * (p[0] + p[3] * glow), g - w * (p[1] + p[4] * glow), b + (1.0 - b) * w * p[2])


def rgb(v, p):
    h = v[..., 2]
    c = (v @ sun).clip(-1.0, 1.0)
    sep = np.arccos(c)
    air = np.exp(-p[9] * np.maximum(h, 0))
    phase = p[10] + p[11] * c * c
    rad = phase[..., None] * p[:3]
    rad += air[..., None] * p[3:6]
    rad += np.exp(-p[12] * sep[..., None]) * p[6:9]
    rad += p[13] / ((0.108 + sep[..., None]) ** 1.86) * [1.0, 0.917, 0.826]
    return rad


base = np.array(
    [
        0.078,
        0.226,
        0.637,
        0.218,
        0.397,
        0.476,
        0.244,
        0.321,
        0.270,
        6.62,
        0.851,
        0.399,
        2.74,
        0.022,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
)
sigma = np.array(
    [
        0.019,
        0.037,
        0.089,
        0.066,
        0.092,
        0.118,
        0.096,
        0.147,
        0.126,
        1.34,
        0.166,
        0.18,
        0.76,
        0.012,
        0.121,
        0.16,
        0.659,
        0.179,
        0.212,
    ]
)


def fit(tag="sky8", verbose=False):
    file = WORK / "atmosphere-patches.npy"
    data = samples() if not file.exists() else np.load(file)
    v = data[:, 2:5]
    target = data[:, 5:8]
    f = data[:, 8].astype(int)
    ev = data[:, 9]
    params = profile()
    adapt = np.array(params["ev"])[f]
    veil = np.array(params["veil"])[f]
    # Preserve the average indirect illuminance under the original clear sky.
    h, t = np.meshgrid(ls(34, 0.0, 1.0), ls(37, -pi, pi, True))
    z = np.sqrt(1.0 - h * h)
    d = xyz(z * np.cos(t), z * np.sin(t), h)
    orig = rgb(d, base).mean((0, 1))

    def model(p):
        q = encode(rgb(v, p) * 0.93, ev, veil, adapt, params, p)
        return camera(q, p[14:], v) * 255.0

    def loss(u):
        p = base + u * sigma
        q = model(p)
        er = (q - target) / [8.0, 8.0, 9.0]
        scale = (rgb(d, p).mean((0, 1)) / orig - [0.97, 1.06, 1.13]) / [0.041, 0.038, 0.041]
        return np.r_[er.ravel(), np.tile(u, 71), np.tile(scale, 567)]

    res = least_squares(
        loss,
        np.r_[np.zeros(14), 0.13, 0.15, 0.43, 0.33, 0.41],
        bounds=(np.maximum(-base / sigma * 0.91, -2.4), np.full(len(base), 2.48)),
        loss="soft_l1",
        f_scale=1.12,
    )
    p = base + sigma * res.x
    print(p.round(4))
    print("relative dome", rgb(d, p).mean((0, 1)) / orig)
    before = model(base)
    after = model(p)
    print(
        "MAD", np.mean(abs(before - target), 0).round(3), np.mean(abs(after - target), 0).round(3)
    )
    if verbose:
        for i in np.unique(f):
            print(
                i,
                *[
                    np.round(np.median(q[f == i], axis=0)).astype(int)
                    for q in [target, before, after]
                ],
            )
    np.save(WORK / (tag + ".npy"), p)
    return p


if __name__ == "__main__":
    with threadpool_limits(1):
        fit(*sys.argv[1:2], verbose=True)
