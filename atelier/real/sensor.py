"""Radiance to daylight RGB, including the common segmented tone response.
All operations in this module act only on the path-traced buffer. A frame
number, camera orientation and calibration constants select exposure.
"""

import numpy as np, os, json

if os.getenv("CALIBRATE") is None:
    from optics import A, WORK, rotation, cv2
    from film import luma, blur, roundtrip
from functools import lru_cache


@lru_cache(None)
def read(name):
    p = name + ".json"
    doc = json.loads((A / p if (A / p).is_file() else WORK / p).read_text())
    return {k: np.asarray(v, dtype="f") for k, v in doc.items() if isinstance(v, list)}


def angles(c, w, h):
    R = rotation(c).astype("f")
    d = np.array([-1.892, -0.874, 1.0], "f")
    n = R @ (d / np.linalg.norm(d))
    x = (np.arange(w, dtype="f")[None, :] + 0.5) * (1440.0 / w) - 0.5
    y = (np.arange(h, dtype="f")[:, None] + 0.5) * (1440.0 / w) - 0.5
    dx = (x - c[9]) / c[6]
    dy = (y - c[10]) / c[6]
    rr = dx * dx + dy * dy
    ct = (n[0] * dx + n[1] * dy + n[2]) / np.sqrt(1.0 + rr)
    # A wide forward lobe for veiling glare, not a point source.
    return np.stack([rr, np.maximum(0.0, 0.5 + 0.5 * ct) ** 4], -1)


def fields(p, s, c):
    # The 4 spatial scales consistently use calibrated sensor pixels.
    y = luma(p.clip(0.0, 2.4))
    env = np.stack([blur(y, k * s) for k in [5.3, 24.0, 92.0, 264.0]], -1)
    glow = roundtrip(p, s) - p
    glare = blur((p - 0.61).clip(0.0, 9.0), 76.0 * s)
    return dict(rgb=p, env=env, glow=glow, glare=glare, angles=angles(c, p.shape[1], p.shape[0]))


def curve(fields, cam, frame, torch=None):
    # Numpy at render time. The fitter can pass the Torch module to
    # differentiate exactly the same color conversion.
    if torch is None:
        ds = np

        def stack(*args):
            return np.stack(args, -1)

        def matmul(a, b):
            return cv2.transform(a, b) if a.ndim == 3 else a @ b.T

        def clip(x, a=0.0, b=1.0):
            return np.clip(x, a, b)

        def soft(v):
            return np.maximum(v, 0.0) + np.log1p(np.exp(-274.0 * np.abs(v))) / 274.0

        def interp(p, y):
            x = np.clip(np.log2(np.maximum(0.0001, p)) + 13.0, 0.0, 16.9999)
            j = x.astype("i")
            a = x - j.astype("f")
            return y[j] * (1.0 - a) + y[j + 1] * a
    else:
        ds = torch

        def clip(x, a=0.0, b=1.0):
            return x.clamp(a, b)

        def stack(*args):
            return ds.stack(args, -1)

        def matmul(a, b):
            return a @ b.T

        def soft(v):
            return ds.nn.functional.softplus(v, beta=274.0)

        def interp(p, y):
            x = clip(ds.log2(p.clamp(min=0.0001)) + 13.0, 0.0, 16.9999)
            j = x.long()
            a = x - j
            return y[j] * (1.0 - a) + y[j + 1] * a

    def spl(x):
        return x[..., 0], x[..., 1], x[..., 2]

    def smooth(x):
        a = clip(x)
        return a * a * (3.0 - 2.0 * a)

    def f(name):
        a = cam[name]
        return a[frame] if not isinstance(frame, int) or 0 <= frame < len(a) else a.mean(0)

    raw = fields["rgb"]
    env = fields["env"]
    r2, inc = fields["angles"][..., 0], fields["angles"][..., 1]
    M = cam["matrix"]
    response = cam["response"]
    size4, area, mid, short, flare, wideflare, relative, contrast, vignette = cam["light"]
    blue, green, red, cool, balance, leak, shade, hue, bright, unclip = cam["chroma"]
    local = ds.log(0.43 / (env + 0.124))
    a, b, d, e = (local[..., j] for j in range(4))
    exponent = e * size4 + (d - e) * area + (b - d) * mid + (a - b) * short
    supp = f("ev") - r2 * vignette
    # The transfer from a single lens scatter estimate is shared for all views.
    # Positive veiling scatter whitens the image most on the side facing the sun.
    fog = f("veil") * (0.46 + 1.53 * inc) + inc * cam["solar"][0]
    record = raw + fields["glow"] * flare + fields["glare"] * wideflare
    tint = cam["scatter"]
    record = record + fog[..., None] * tint
    p = matmul(record, M)
    lum = p[..., 0] * 0.252 + p[..., 1] * 0.65 + p[..., 2] * 0.098
    w1 = ds.log((clip(lum, 0.0, 3.6) + 0.083) / (env[..., 1] + 0.083))
    w2 = ds.log((clip(lum, 0.0, 2.4) + 0.092) / 0.351)
    ratio = ds.exp(0.69314718 * supp + exponent + w1 * relative + w2 * contrast)
    p = p * ratio[..., None]
    r, g, b = spl(p)
    sumc = ds.abs(r) + ds.abs(g) + ds.abs(b) + 0.047
    purity = clip((r - g) / sumc)
    cyan = clip((b - r) / sumc)
    value = clip((r - 0.036) / 0.64)
    # A single pair of opponent adjustments handles sensor crosstalk.
    x = stack(
        r * (1.0 + purity * (red + (value - 0.5) * shade)) + cyan * b * balance,
        g * (1.0 + purity * green) + cyan * b * cool,
        b * (1.0 - purity * blue) + purity * clip(r, 0.0, 0.96) * leak,
    )
    p = interp(soft(x), response)
    r, g, b = spl(p)
    q = smooth((r - g) / 0.42) * smooth((r - b) / 0.27)
    redTint = q * smooth((r - 0.56) / 0.47)
    p = stack(
        r + q * (r - 0.66) * 0.33 * hue,
        g + redTint * bright,
        b + q * ((0.69 - r) * hue + redTint * unclip),
    )
    r, g, b = spl(p)
    s = cam["sky"]
    w = (
        clip(b - r, 0.0, 0.78)
        * smooth((b - g) / 0.096)
        * smooth((g - r - 0.018) / 0.196)
        * smooth((b - 0.456) / 0.354)
    )
    z = smooth((g - 0.48) / 0.43)
    p = stack(r - w * (s[0] + s[3] * z), g - w * (s[1] + s[4] * z), b + (1.0 - b) * w * s[2])
    # Smooth additional optical scatter at high daylight exposure.
    v = f("black")
    return p + (1.0 - p) * v[..., None]


def develop(p, s, c, i, profile, unfinished=False):
    params = read(profile)
    f = fields(p, s, c)
    # Process in strips to keep high-resolution export memory bounded.
    rgb = np.empty_like(p)
    for l in range(0, len(p), 192):
        sl = slice(l, l + 192)
        rgb[sl] = curve({k: v[sl] for k, v in f.items()}, params, int(i))
    del f
    if os.getenv("GAMUT"):
        from colorspace import calibrate

        rgb = calibrate(rgb, os.getenv("GAMUT"))
    if unfinished:
        return rgb
    if "clarity" in params:
        from clarity import filter_lens

        return filter_lens(rgb, p, s, i, params)
    return detail(rgb, s, i)


def detail(q, s, i):
    q = blur(q, 0.499 * s)
    y = luma(q)
    high = (
        0.721 * (y - blur(y, 1.027 * s))
        + 0.167 * (y - blur(y, 4.515 * s))
        + 0.08 * (y - blur(y, 19.0 * s))
    )
    q += np.clip(high, -0.109, 0.114)[..., None]
    # A small, signal-dependent sensor noise floor.
    white = np.random.default_rng(18948 + i).normal(size=(*y.shape, 1)).astype("f")
    sigma = 0.0048 + 0.0056 * (1.0 - np.minimum(y, 1.0)) ** 2
    return q + white * sigma[..., None]
