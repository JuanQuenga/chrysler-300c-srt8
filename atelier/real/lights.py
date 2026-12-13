"""Offline lighting for the turntable. Angles are in the delivered GLB basis."""

import math, sys, time
from quick import *
from bake import hem
import multiprocessing as mp
from scipy.ndimage import gaussian_filter


def frame(theta, phi):
    return np.stack(
        np.broadcast_arrays(np.cos(theta) * np.cos(phi), np.sin(phi), np.sin(theta) * np.cos(phi)),
        -1,
    )


def rig(out, w=2048):
    h = w // 2
    lon = ((np.arange(w, dtype="f") + 0.5) / w - 0.5) * 2 * np.pi
    lat = (0.5 - (np.arange(h, dtype="f") + 0.5) / h) * np.pi
    xyz = frame(lon[None], lat[:, None])
    a = xyz[:, :, 1]
    z = xyz[:, :, 2]
    x = xyz[:, :, 0]
    f = (0.049 + 0.108 * step(-0.3, 0.68, a) + 0.18 * step(-0.07, -0.91, a)) * (
        1.0 - 0.457 * gauss((a + 0.047) / 0.059)
    )
    # Deep flanking walls with a continuous graduated return under the lower body.
    f += 0.12 * gauss((a + 0.194) / 0.065) + 0.228 * gauss((a - 0.055) / 0.06)
    f += 0.124 * gauss((a - 0.803) / 0.25)
    field = f[:, :, None] * np.array([0.981, 1.0, 1.04])

    def panel(deg, up, w, h, gain, blur=0.056, roll=0, color=(1.0, 1.0, 1.0), grad=0.34):
        k = np.pi / 180
        c = frame(k * deg, k * up)
        r = frame(k * deg + np.pi * 0.5, 0.0)
        u = np.cross(r, c)
        b = r * np.cos(k * roll) + u * np.sin(k * roll)
        d = u * np.cos(k * roll) - r * np.sin(k * roll)
        g = xyz @ c
        alpha = (g > 0).astype("f")
        p = xyz @ b / np.maximum(0.01, g) / w
        q = xyz @ d / np.maximum(0.01, g) / h
        s = 1.0 - step(1 - blur * h / w, 1 + blur * h / w, np.abs(p))
        t = 1.0 - step(1 - blur, 1 + blur, np.abs(q))
        amount = gain * alpha * s * t * (1.0 + grad * q)
        field[:] += amount[..., None] * color

    # Overhead diffusion, long edge cards and flags at the cyclorama wall.
    field *= 0.531
    field += col(0.118 * gauss((a + 0.38) / 0.47) + 0.077 * gauss((a - 0.475) / 0.545))
    field += col(0.13 * gauss((a + 0.002) / 0.054))
    panel(74, 19, 1.735, 0.118, 3.86, 0.27, 2.4, (1.0, 0.997, 0.988), 0.79)
    panel(86, 27, 1.412, 0.038, 6.7, 0.13, 2.2, (0.948, 0.987, 1.0), 0.22)
    panel(83, 43, 1.24, 0.102, 1.411, 0.35, 2.6, (0.967, 0.99, 1.0), 0.69)
    panel(-101, 35, 1.345, 0.174, 5.73, 0.304, -6.33, (0.954, 0.982, 1.0), 0.88)
    panel(-94, 20, 1.572, 0.024, 9.02, 0.242, -6.11)
    panel(-87, 14, 1.63, 0.048, 2.32, 0.28, -5.87)
    panel(173, 45, 0.56, 0.38, 2.227, 0.86, -15, (1.0, 0.986, 0.94), -0.29)
    panel(158, 64, 0.729, 0.206, 3.7, 0.57, -7, (0.996, 1.0, 1.0), 0.63)
    panel(17, 72, 0.971, 0.176, 2.36, 0.55, -8, (1.0, 1.0, 1.0), 0.31)
    panel(175, 24, 0.839, 0.113, 2.67, 0.13, -2, (1.0, 0.969, 0.937), 0.91)
    panel(19, 23, 0.557, 0.134, 2.445, 0.19, 2.2, (0.94, 0.98, 1.0), 0.48)
    panel(112, 3.75, 0.223, 0.3, 3.99, 0.21, 1.0, (0.976, 0.994, 1.0), 0.71)
    panel(-35, 8, 0.082, 0.506, 3.71, 0.16, -1.55, (0.963, 0.977, 1.0))
    panel(-147, 12, 0.153, 0.542, 4.324, 0.057, 2.6, (1.0, 0.984, 0.957))
    panel(125, 6, 0.029, 0.389, 8.41, 0.085, 0.56)
    panel(152, -1, 0.521, 0.044, 2.568, 0.194, 0.0)
    panel(88, -17, 1.33, 0.092, 0.504, 0.45, 0.42)
    panel(-83, -17, 1.25, 0.069, 0.631, 0.38, -1)
    panel(-25, -11, 0.697, 0.028, 0.882, 0.19)
    panel(-41, 70, 0.823, 0.188, 2.075, 0.147, 57)
    panel(41, 6, 0.073, 0.347, 1.905, 0.095)
    panel(10, 3, 0.319, 0.093, 1.371, 0.37)
    # A few small reflectors bring out machined edges and catchlights.
    for yaw, alt in [(54, 14), (-141, 21), (172, 18), (-83, 26), (75, 27), (12, 31)]:
        panel(yaw, alt, 0.018, 0.013, 37.0, 0.19)
    cv2.imwrite(str(out), np.ascontiguousarray(field[:, :, ::-1], "f"))


def shade(task):
    k = task
    a, s = k * 8, min(k * 8 + 8, H)
    y, x = np.mgrid[a:s, 0:W].astype("f")
    p = (
        xyz(((x + 0.5) / W - 0.5) * 11600 + 2499.36, (0.5 - (y + 0.5) / H) * 8700, 0.44)
        .reshape(-1, 3)
        .astype("f")
    )
    outside = (abs(p[:, 0] - 2499.36) > 3430.0) | (abs(p[:, 1]) > 1890.0)
    j = np.where(~outside)[0]
    power = np.ones(len(p), "f")
    for idx in np.array_split(j, len(j) // 1587 + 1):
        if not len(idx):
            continue
        origins = np.repeat(p[idx], len(D), axis=0)
        rays = np.tile(D, (len(idx), 1))
        z = scene.run(origins, rays, query="DISTANCE").reshape(-1, len(D))
        t = np.minimum(z, 12000.0)
        dark = np.minimum(1.0, (410.0 / (410.0 + t)) ** 0.7 * 1.176) * (t < 8100)
        vis = 1.0 - (dark * weights).sum(1)
        power[idx] = vis
    return power.reshape(x.shape)


def floor(src, out, w=1120, spp=114, workers=6):
    global scene, H, W, D, weights
    T = Tracer(quickscene(src, False), shade=False)
    scene = T.scene
    D = hem(spp)
    weights = (0.68 + D[:, 2] ** 4 + 0.38 * gauss((D[:, 0] - 0.21) / 0.25)).astype("f")
    weights /= weights.sum()
    H = int(0.75 * w)
    W = w
    scene.run(np.zeros((3, 3), "f"), np.ones((3, 3), "f"), query="DISTANCE")
    with mp.get_context("fork").Pool(workers) as group:
        power = np.vstack(list(group.map(shade, range((H + 7) // 8))))
    # Blend the broad penumbra separately to keep the four contact patches sharp.
    radius = 0.95 * w / 1034.0
    a = gaussian_filter(power, radius)
    b = gaussian_filter(power, 8.2 * radius)
    a = 0.61 * a + 0.39 * b
    y, x = np.mgrid[:H, :W].astype("f")
    px = ((x + 0.5) / W - 0.5) * 11600
    py = ((y + 0.5) / H - 0.5) * 8700.0
    rad = np.hypot(abs(px) / 5540.0, abs(py) / 3850.0)
    shape = step(1.0, 0.24, rad)
    ambient = (0.55 + 0.45 * shape) * shape
    shade1 = (1.0 - step(0.72, 0.89, rad)) * a + 0.65 * step(0.72, 0.89, rad)
    dark = 1.0 - step(550.0, 1320.0, abs(py))
    floor = 0.018 + (np.clip(shade1 * 1.032, 0, 1.0) ** 2.6) * (0.97 - 0.12 * dark)
    for dx in [-1636.0, 1412.0]:
        for dy in [-800.0, 800.0]:
            floor *= 0.21 + 0.79 * step(1.0, 2.4, np.hypot((px - dx) / 152.0, (py - dy) / 117.0))
    value = ambient * floor
    path = Path(out)
    print("Floor shadow", value.min(), value.max(), path)
    img = np.uint8(np.clip(value[:, :, None] * np.array([81.0, 83.0, 91.0]), 0.0, 255.0))
    Image.fromarray(img).save(path)


if __name__ == "__main__":
    p = Path("studio")
    if sys.argv[1] == "lights":
        rig(p / "loft.hdr")
    else:
        floor(sys.argv[1], p / "shadow.png", *map(int, sys.argv[2:]))


def extras(out):
    w, h = 2048, 1024
    phi = (0.5 - (np.arange(h, dtype="f") + 0.5) / h) * np.pi
    th = ((np.arange(w, dtype="f") + 0.5) / w - 0.5) * 2 * np.pi
    x, y, z = frame(th[None], phi[:, None]).transpose(2, 0, 1)
    # Nearly parallel fluorescent bands reflected in every panel during surface checks.
    a = np.arcsin(np.clip(0.093 * x + 0.969 * y - 0.227 * z, -1, 1))
    val = 0.22 + 0.17 * y + 0.25 * (0.5 + 0.5 * np.cos(a * 9.2)) + 0.07 * abs(z)
    val += np.power(0.5 + 0.5 * np.cos(a * 54), 5.2) * 5.1
    stripes = val[:, :, None] * np.array([1.01, 1.0, 0.98])
    cv2.imwrite(str(out / "inspection.hdr"), stripes.astype("f"))
    light = cv2.imread(str(Path("atelier/real/env/mall_parking_lot.hdr")), -1)
    print(light.shape, np.percentile(light, [5, 50, 75, 95, 99, 99.999, 100]))
    cv2.imwrite(str(out / "yard.hdr"), cv2.resize(light, (1536, 768), interpolation=cv2.INTER_AREA))
