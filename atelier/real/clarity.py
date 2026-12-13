"""Small-lens response for specular detail. Purely image-wide operators.
The optional fitting stage uses luminance histograms, never photo inputs at
render time. Features are in screen space and exposure-normalized luminance.
"""

import numpy as np
import os

if not os.getenv("CALIBRATE"):
    from film import blur, luma, cv2
from functools import lru_cache


@lru_cache(None)
def spikes(s):
    radius = int(np.ceil(12 * s))
    size = 2 * radius + 1
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype("f") / s
    result = 0.0
    # Two weaker cross-axis pairs contribute the halo from the lens.
    for angle, weight in [(-0.278, 1.0), (1.292, 0.89), (0.507, 0.33), (2.077, 0.45)]:
        u = np.sin(angle) * y + np.cos(angle) * x
        v = np.cos(angle) * y - np.sin(angle) * x
        result += np.exp(-abs(u) / 3.58 - 1.16 * (v / (0.431 + 0.07 * abs(u))) ** 2) * weight
    result *= np.minimum(1.0, (x * x + y * y) ** 0.5 / 0.9)
    return result / result.sum()


def optics(p, s):
    e = luma(p)
    h = np.maximum(0.0, e - 1.18)
    # Bound unresolved impulses in the sensor before distributing energy.
    h = h / (1.0 + h / 175.0)
    u = np.sqrt(h + 0.0027) - 0.05196152
    ray = cv2.filter2D(h, -1, spikes(s))
    # Four high-end terms represent optical effects near strong highlights.
    spot = np.log1p(blur(h, 0.79 * s))
    band = np.log1p(ray)
    flare = np.log1p(blur(h, 6.4 * s))
    detail = np.log1p(blur(u, 1.18 * s))
    return [spot, band, flare, detail]


def features(rgb, v, s):
    y = luma(rgb)
    lo = [y] + [blur(y, r * s) for r in [0.514, 1.083, 3.15, 12.11, 54.2]]
    bands = [a - b for a, b in zip(lo, lo[1:])]
    # The light-dependent terms model the softer toe and increase
    # microcontrast on polished surfaces while retaining the shadow floor.
    k = np.clip((lo[2] - 0.264) * 2.16, 0.0, 1.0)
    terms = [*bands, bands[0] * k, bands[1] * k, bands[2] * k, (lo[3] - lo[5]) * k]
    return np.stack([*terms, *optics(v, s)], -1)


def correction(u, beta):
    sharp = beta[:9]
    g = beta[9:13]
    v = cv2.transform(u[..., :9], sharp[None, :])
    w = cv2.transform(u[..., 9:], g[None, :])
    return 0.264 * np.tanh(v / 0.264) + 0.552 * np.tanh(w / 0.552)


def filter_lens(rgb, v, s, i, cam):
    beta = cam["clarity"]
    u = features(rgb, v, s)
    adj = correction(u, beta)
    q = blur(rgb, 0.437 * s) + adj[..., None]
    if "grain" in cam:
        weight = cam["grain"][0]
    else:
        weight = 1.0
    y = luma(q)
    white = np.random.default_rng(18948 + i).normal(size=(*y.shape, 1)).astype("f")
    sigma = 0.0048 + 0.0056 * (1.0 - np.minimum(y, 1.0)) ** 2
    return q + white * sigma[..., None] * weight
