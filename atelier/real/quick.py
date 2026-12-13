"""Diagnostic geometry pass with reflection cards. Positions in survey coordinates."""

from forge import *
from optics import position, rotation, rays, load_cameras, pose_from, project
from raster import Tracer
from board import shot, crop
from PIL import Image, ImageDraw
from threadpoolctl import threadpool_limits
import cv2

C = load_cameras("fit-cameras")
C.update(load_cameras("macro-cameras"))


def camera(eye, target, lens):
    return np.r_[pose_from(eye, target), lens, 0.0, 0.0, 720.0, 540.0]


C.update(
    {
        100: camera([2499.0, -12500.0, 730.0], [2499.0, 0.0, 730.0], 3000),
        101: camera([-5100, -5400, 1870], [2120, 0, 710], 1850),
        102: camera([8300, -6190, 1820], [2700, 0, 742], 1830),
        103: camera([2450, -3920, 2240], [2450, -740, 753], 1440),
        104: camera([-5400, 0, 807], [0, 0, 790], 3650),
        105: camera([10600, 0, 807], [4800, 0, 790], 3800),
        106: camera([2500, 0, 11300], [2500, 1, 0], 2400),
        107: camera([2520, -4780, 380], [2520, -500, 620], 1090),
        108: camera([-2333, -1770, 1740], [590, 0, 819], 1920),
        109: camera([-1460, -3140, 1515], [922, -468, 682], 2020),
        110: camera([1650, -3122, 1513], [868, -824, 627], 1562),
        111: camera([-833, -253, 2240], [566, 0, 932], 965),
        112: camera([-837, -716, 1957], [310, -358, 845], 1914),
        113: camera([1753, -669, 2398], [984, -224, 977], 1282),
        114: camera([-2440, 0, 1408], [636, 0, 784], 1880),
        115: camera([-603, -70, 943], [57, 0, 768], 5742),  # gold seal
        116: camera([-938, -372, 1390], [60, 0, 661], 1818),  # grille casting
        117: camera([-854, -601, 723], [235, -591, 697], 3874),  # driver's optics
        118: camera([-294, -1349, 990], [236, -608, 699], 3156),
        119: camera([32, -1391, 779], [250, -661, 696], 3301),
        120: camera([-395, -786, 1405], [255, -598, 680], 2260),
        121: camera([-951, -359, 713], [247, -598, 697], 4080),
        122: camera([-1161, -60, 890], [72.0, 0.0, 759.0], 2750),
        123: camera([-636, -210, 997], [32.0, -163.0, 607.0], 2482),
    }
)


def read_model(src):
    if isinstance(src, Model):
        return src
    if type(src) == str and Path(src).suffix == "":
        src = WORK / (src + ".pkl")
    with open(src, "rb") as fp:
        return pickle.load(fp)


def quickscene(src, transparent=False, select=None):
    return [
        p
        for p in read_model(src).scene()
        if (transparent or library[p[1]].alpha > 0.6) and (select is None or select(p[0], p[1]))
    ]


def clamp(x):
    return np.minimum(1.0, np.maximum(0.0, x))


def srgb(x):
    return np.uint8(np.round((1.055 * clamp(x) ** (1 / 2.4) - 0.055).clip(0) * 255))


def environment(r, p, rough, mode):
    x, y, z = split(r)
    az = np.arctan2(y, x)
    if mode.startswith("comb"):
        axes = {"x": x, "y": y, "z": z, "a": x * 0.638 + y * 0.627 + z * 0.448}
        h = 0.095 + 0.848 * step(-0.09, 0.09, np.sin(axes[mode[4:]] * 32.61))
        return h[:, None] * [1.0, 1.0, 1.0]
    if mode == "zebra":
        h = 0.1 + 0.75 * step(-0.06, 0.06, np.sin(17 * az + z * 19))
        return h[:, None] * [1.0, 1.0, 1.0]
    h = 1.55 * step(-0.18, 0.44, z) + 0.03 + step(-0.19, -0.66, z) * 0.38
    h += 4.6 * step(0.04 + rough * 0.45, 0, abs(z - 0.36 - 0.26 * sin(az * 2 + 0.5)))
    h += 1.1 * step(0.06 + rough * 0.28, 0, abs(z + 0.44 - 0.16 * sin(az * 3)))
    h += (
        5.0
        * step(0.0, 0.22, abs(sin(az * 1.5 - 0.37)) - 0.73)
        * step(0.3 + rough * 0.7, 0, abs(z - 0.55))
    )
    h += 0.9 * step(0.045 + rough * 0.32, 0, abs(z + 0.1))
    h += 3.2 * step(0.2 + rough * 0.3, 0.0, abs(y)) * step(0.4, 0.0, abs(z - 0.5))
    return h[:, None] * [0.99, 0.999, 1.02]


def glow(c, v, n, p, g, tr, mode):
    # Directional lights plus broad curved reflection cards for checking flowing highlights.
    if mode == "normals":
        return np.uint8(255 * (0.5 + n * 0.5))
    n = n.astype("f")
    v = v.astype("f")
    color = np.array([m[0][:3] for m in tr.objects], "f")[g]
    metal = np.array([m[1] for m in tr.objects], "f")[g]
    rough = np.array([m[2] for m in tr.objects], "f")[g]
    coat = np.array([library[m].coat for m in tr.mat], "f")[g]
    r = 2 * n * dot(n, v)[:, None] - v
    if mode == "zebra" or mode.startswith("comb"):
        return srgb(environment(r, p, rough, mode))
    if mode == "clay":
        color[:] = [0.47, 0.485, 0.5]
        metal[:] = 0.1
        rough[:] = 0.3
        coat[:] = 0.14
        dark = np.isin(
            g, [i for i, x in enumerate(tr.mat) if x in ("gap", "matte", "liner", "black")]
        )
        color[dark] = 0.023
    view = rotation(c)
    sky = clamp(0.52 + n[:, 2] * 0.45)
    l = unit(view.T @ np.array([-0.62, -0.91, -0.32]))
    lum = (
        0.15
        + 0.6 * sky
        + 0.92 * clamp(dot(n, l))
        + 0.25 * clamp(dot(n, v))
        + 0.4 * clamp(dot(n, unit(view.T @ np.array([0.90, -0.19, 0.15]))))
    )
    spec = environment(r, p, rough, mode)
    smooth = step(0.72, 0.11, rough)
    fres = clamp(1.0 - dot(n, v)) ** 4
    spec = linear(1.0, spec, smooth[:, None])
    lum *= 1.0 - metal * 0.45
    body = color * lum[:, None]
    body *= 1.0 - 0.21 * coat[:, None]
    body = linear(body, spec * color, 0.75 * metal[:, None])
    F = 0.035 + fres * 0.64
    body += spec * (F * (0.20 + 0.4 * coat) * smooth)[:, None]
    return srgb(body * 0.95)


class Snapshot:
    def __init__(self, src, select=None):
        self.tr = Tracer(
            quickscene(
                src,
                True,
                lambda k, m: m not in ("lens", "film") and (select is None or select(k, m)),
            )
        )

    def render(self, i, box=None, mode="paint", ratio=1.0, bg=(224, 225, 228)):
        c = C[i] if np.isscalar(i) else i
        w, h = int(1440 * ratio), int(1080 * ratio)
        if box is None:
            box = (0, 0, 1440, 1080)
        l, t, r, b = np.round(np.array(box) * ratio).astype(int)
        z, n, g = self.tr.trace(c, w, h, (l, t, r, b), True)
        ok = g >= 0
        yy, xx = np.nonzero(ok)
        uv = (np.stack((xx + l, yy + t), -1) + 0.5) / ratio - 0.5
        d = rays(c, uv).astype("f")
        pt = d * z[ok, None] + position(c)
        area = np.broadcast_to(np.array(bg, dtype="uint8"), (*z.shape, 3)).copy()
        area[ok] = glow(c, unit(-d), n[ok], pt, g[ok], self.tr, mode)
        return Image.fromarray(area)


def shots(src, idx, mode="paint", scale=1.0, tag="out", ext="png"):
    with threadpool_limits(limits=1):
        s = Snapshot(src)
        for i in idx:
            box = crop(i, 24) if i < 25 else (0, 0, 1440, 1080)
            im = s.render(i, box, mode, scale)
            im.save(WORK / f"{tag}{i}.{ext}", quality=96)


if __name__ == "__main__":
    shots(
        sys.argv[1],
        list(map(int, sys.argv[3:])),
        sys.argv[2],
        scale=float(os.environ.get("K", "1.")),
    )
