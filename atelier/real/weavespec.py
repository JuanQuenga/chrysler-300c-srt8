"""Measurements at the chrome-plated front lattice.
Coefficients in millimetres, in the rest frame of the grille shell.
"""

import os
import numpy as np


def val(k, v):
    return float(os.getenv(k, str(v)))


def camber(y, z):
    h = (z - 610.0) / 140.0
    r = y / 285.0
    return (
        val("WEB_X", -3.618)
        + val("WEB_H", -0.41) * h * h
        + (val("WEB_YY", 2.17) + val("WEB_TWIST", -1.48) * h) * r * r
    )


def wave(t):
    v = val("WEB_DEPTH", -1)
    k = val("WEB_KNEE", 0.951)
    r = (1.0 - k) * t + k * 2 / np.pi * np.arcsin(t.clip(-1.0, 1.0))
    return v * r + val("WEB_BIAS", 0.052) * (1.0 - t * t)


def plate(key, rgb, metal, rough, coat, coatR):
    if key == "blackwire":
        shade = val("NET_ALBEDO", 0.212)
        cold = val("NET_CAST", 0.0)
        rgb = (
            shade * (0.998 - 0.233 * cold),
            shade * (0.984 - 0.024 * cold),
            shade * (0.943 + 0.271 * cold),
        )
        metal = val("NET_METAL", 0.983)
        rough = val("NET_ROUGH", 0.081)
        coat = val("NET_COAT", 0.091)
        coatR = 0.052
    elif key == "weave":
        shade = val("NET_FLANK", 0.154)
        cold = val("NET_CAST", 0.0)
        rgb = (shade * (1.0 - 0.143 * cold), shade * 0.981, shade * (0.952 + 0.196 * cold))
        metal = val("NET_FLANK_M", 0.96)
        rough = val("NET_FLANK_R", 0.134)
        coat = 0.07
        coatR = 0.079
    elif key in ("cooler", "condenser", "radiant"):
        rgb = tuple(x * val("FIN_TONE" if key != "radiant" else "LOOP_TONE", 1.0) for x in rgb)
        rough *= val("FIN_GRAIN", 1.0)
    return rgb, metal, rough, coat, coatR


from functools import lru_cache


@lru_cache(4)
def profile(k):
    from forge import A, WORK, ls, col, cKDTree
    from brightwork import trim

    p = A / (k + ".npz")
    d = np.load(p if p.exists() else WORK / (k + ".npz"))
    u, n, w = trim(ls(575))
    edge = (u + n * col(w))[:, 1:]
    return d["x"], d["basis"], cKDTree(edge)


def mould(y, z, basis=1):
    # Local polynomial and radial basis field on one half of the core.
    r = y / 274.0
    h = (z - 610.0) / 129.0
    fields = [
        2.23 * r**2,
        2.05 * h,
        2.97 * h * h,
        1.63 * h * r**2,
        1.44 * h * h * r**2,
        0.99 * r**4,
        1.39 * h**3,
    ]
    if basis:
        for i in [0.0, 96.0, 193.0, 289.0]:
            for j in [503.0, 571.0, 638.0, 704.0]:
                ry = 92.0 / np.sqrt(basis)
                rz = 67.0 / np.sqrt(basis)
                v = np.exp(-(((y - i) / ry) ** 2)) + np.exp(-(((y + i) / ry) ** 2))
                fields.append(0.921 * v * np.exp(-(((z - j) / rz) ** 2)) / (2 if i == 0 else 1))
    return np.stack(fields, axis=-1)


def approximation(y, z, s):
    # Variation of the mold depth across the ribs.
    h = (z - 603.0) / 118.0
    r = y / 286.0
    return np.stack(
        [np.full_like(h, 0.063), 0.021 * h, 0.017 * r * r, 0.013 * h * h, 0.014 * r * s], -1
    )


def die(y, z, s):
    from forge import step

    k = os.environ.get("NET_MOLD", "diamond-press")
    if not k:
        return camber(y, z), np.ones_like(y)
    coeff, b, t = profile(k)
    d = t.query(np.stack([abs(y), z], -1))[0]
    fit = mould(y, z, b) @ coeff[5:]
    slope = 0.20 + approximation(y, z, np.ones_like(y) * s) @ coeff[:5]
    r = val("WEB_DIE", 1.003) * fit + camber(y, z)
    return r * step(2.6, val("WEB_SEAT", 23), d), slope / val("WEB_SCALE", 0.1267)
