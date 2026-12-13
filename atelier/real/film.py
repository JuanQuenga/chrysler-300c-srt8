"""One camera response across a complete lighting setup.
Consumes scene-linear RGB and camera calibration only. The production
photographs are not opened during development.
"""

import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
import cv2
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from optics import *


def luma(x):
    return x[..., 0] * 0.252 + x[..., 1] * 0.65 + x[..., 2] * 0.098


def blur(z, r):
    if r <= 6.0:
        return cv2.GaussianBlur(z, (0, 0), r)
    sub = 2 ** int(np.log2(r / 2.5))
    h, w = z.shape[:2]
    p = cv2.resize(z, (max(1, w // sub), max(1, h // sub)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(p, (0, 0), r / sub), (w, h), interpolation=cv2.INTER_CUBIC)


def curve(y, q, r):
    return np.interp(y, q, np.array(r) / 255.0).astype("f")


def glare(v, scale):
    high = np.maximum(0.0, v - 1.12).clip(0.0, 66.0)
    return (
        0.049 * blur(high, 2.0 * scale)
        + 0.037 * blur(high, 9.0 * scale)
        + 0.018 * blur(high, 41.0 * scale)
    )


def sharpen(z, s):
    v = luma(z)
    detail = (v - blur(v, 1.05 * s)) * 0.51 + (v - blur(v, 3.7 * s)) * 0.147
    return z + np.clip(detail, -0.073, 0.079)[..., None]


def linear(path):
    return np.ascontiguousarray(cv2.imread(str(path), -1)[..., :3][..., ::-1]).clip(0)


def garage(v, s):
    v = v * np.asarray([1.338, 1.487, 1.673], "f")
    v += 0.8 * glare(v, s)
    y = luma(v)
    out = curve(
        y,
        [0, 0.002, 0.01, 0.03, 0.06, 0.10, 0.18, 0.24, 0.38, 0.6, 1.0, 1.75, 3.0, 5.0, 10.0, 27.0],
        [3, 11, 22, 42, 64, 87, 118, 138, 155, 179, 202, 218, 229, 235, 243, 255],
    )
    z = v / np.maximum(y[..., None], 0.00001)
    grey = out[..., None]
    mix = 0.494 - 0.116 * grey
    q = grey * (1.0 + mix * (z - 1.0))
    # Wide-angle veiling flare from the fluorescent tubes and reflected
    # light off the polished wheels. Work in radiance space before encoding.
    halo = blur(np.clip(v, 0.0, 3.0), 188 * s)
    q = np.sqrt(q * q + 0.026 * halo + 0.0013)
    q += 0.019 * blur(q, 121 * s)
    q = sharpen(q, s)
    # Mild luminance grain keeps the curved machined faces from looking airbrushed.
    return q + np.random.default_rng(5411).normal(size=(*q.shape[:2], 1)).astype("f") * 0.0062


def overcast(v, s):
    # A mild print toe with an extended shoulder. Color is balanced in
    # linear light. No masks or image-dependent steps.
    v = v * np.array([1.022, 1.0, 0.969], "f")
    v = (v + 0.61 * glare(v, s)).clip(0)
    y = luma(v)
    output = curve(
        y,
        [
            0,
            0.0006,
            0.002,
            0.004,
            0.009,
            0.015,
            0.024,
            0.033,
            0.045,
            0.063,
            0.08,
            0.112,
            0.145,
            0.19,
            0.25,
            0.314,
            0.4,
            0.49,
            0.60,
            0.74,
            0.9,
            1.08,
            1.29,
            1.7,
            3,
            4.5,
        ],
        [
            4,
            7,
            11,
            13,
            16,
            19,
            23,
            29,
            36,
            48,
            61,
            76,
            92,
            110,
            130,
            153,
            177,
            196,
            210,
            223,
            234,
            241,
            246,
            249,
            252,
            254,
        ],
    )
    soft = output[..., None]
    hue = (v / np.maximum(0.00005, y[..., None])) ** 0.49
    q = soft * (1.0 + (hue - 1.0) * (1.15 - 0.28 * soft))
    q = np.sqrt(q * q + 0.0032 * blur(v.clip(0, 1.3), 117.0 * s).clip(0) + 0.00024)
    q += 0.16 * (q - blur(q, 4.0 * s)).clip(-0.145, 0.145)
    q = blur(q, 0.71 * s)
    return q + np.random.default_rng(3010).normal(size=(*q.shape[:2], 1)).astype("f") * 0.0079


def roundtrip(v, s):
    # A broad specular highlight contains a veiling halo in the camera.
    # Filter scene-linear energy before clipping or applying a tone curve.
    # Suppress single extreme Monte Carlo impulses in the long scattering tail.
    bright = (v - 0.66).clip(0, 116.0)
    halo = (
        0.116 * blur(bright, 1.41 * s)
        + 0.062 * blur(bright, 3.25 * s)
        + 0.043 * blur(bright, 8.2 * s)
        + 0.021 * blur(bright, 23.71 * s)
    )
    return (v + halo).clip(0.0)


def lot(v, s):
    # Common outdoor response. Matrix approximates the saturation in the
    # daylight phone photos. There is no photo layer in this operation.
    m = np.array(
        [[1.4098, -0.4305, 0.0307], [-0.0435, 1.0528, -0.0093], [-0.0149, -0.1573, 1.2589]],
        dtype="f",
    )
    ambient = blur(luma(v.clip(0.0, 2.4)), 92.0 * s)
    gain = (0.43 / np.maximum(0.08, ambient + 0.124)) ** 0.3321
    vv = roundtrip(v, s)
    raw = cv2.transform(vv, m) * gain[..., None]
    coords = [
        0.0001,
        0.002,
        0.006,
        0.016,
        0.04,
        0.103,
        0.247,
        0.455,
        0.668,
        1.0,
        1.6,
        3.0,
        5.5,
        17.0,
    ]
    values = [
        5.4,
        8.7,
        13.9,
        17.5,
        28.7,
        64.4,
        109.1,
        148.5,
        185.0,
        219.3,
        236.4,
        245.9,
        250.0,
        254.0,
    ]
    rgb = curve(np.log(raw.clip(0.0001)), np.log(coords), values)
    # Soft horizontal dispersion at high-contrast edges followed by a
    # limited local contrast pass as in a small-lens daylight exposure.
    rgb = blur(rgb, 0.52 * s)
    rgb = sharpen(rgb, s)
    grain = np.random.default_rng(236).normal(size=(*rgb.shape[:2], 1)).astype("f")
    return rgb + grain * 0.0053


def footlight(v, i):
    # Local optical tests with render borders can use the surrounding linear
    # scene from a wider render. This option is disabled for production.
    if not os.environ.get("SURROUND_RENDER"):
        return v
    blank = v.max(-1) == 0.0
    if not blank.any():
        return v
    original = linear(WORK / os.environ["SURROUND_RENDER"] / f"raw-{i:02}.exr")
    bg = cv2.resize(original, (v.shape[1], v.shape[0]))
    v[blank] = bg[blank]
    return v


def process(path, out, c, ev, style="garage", index=None):
    from shoot import distort_frame

    v = linear(path)
    s = v.shape[1] / 1440
    if style == "lot" and os.environ.get("SENSOR"):
        from sensor import develop

        q = develop(
            footlight(v, index) * (2.0**ev),
            s,
            c,
            index if index is not None else int(out.stem),
            os.environ["SENSOR"],
        )
    elif style == "lot" and os.environ.get("FILM"):
        from printroom import daylight

        q = daylight(
            v * (2.0**ev), s, index if index is not None else int(out.stem), os.environ["FILM"]
        )
    elif style == "black":
        from showroom import develop

        q = develop(v * (2**ev), s, index)
    else:
        q = (garage if style == "garage" else overcast if style == "press" else lot)(
            v * (2.0**ev), s
        )
    q = distort_frame(q, c)
    z = np.uint8(np.clip(q * 255.0 + 0.5, 0, 255))
    cv2.imwrite(str(out), z[..., ::-1])


if __name__ == "__main__":
    import sys

    name = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else name
    base = WORK / tag
    base.mkdir(exist_ok=True, parents=True)
    C = load_cameras("fit-cameras")
    C.update(load_cameras("macro-cameras"))
    for file in sorted((WORK / name).glob("raw-*.exr")):
        i = int(file.stem.split("-")[-1])
        if 70 < i < 80:
            ev = 0.0
        elif i >= 60 or i == 48:
            ev = -1.84
        else:
            from yard import compensate

            ev = 0.04 + compensate(i)
        process(
            file,
            base / f"{i:02}.png",
            C[i],
            ev,
            "press" if 70 < i < 80 else "garage" if i == 48 or i >= 60 else "lot",
        )
