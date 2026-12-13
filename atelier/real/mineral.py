"""Generate the aggregate and patched joints for the daylight study.
The only inputs are a random seed and analytic paths in the lot's metric grid.
"""

from pathlib import Path
import numpy as np, cv2, sys
from scipy.spatial import Voronoi
from tarmac import step
from optics import WORK

root = WORK / "paving"
L = 20.0
origin = np.array([2.55, 0.0])


def field(N):
    rng = np.random.default_rng(120310)
    px = N / L

    def grid(period):
        count = round(L / period)
        f = rng.normal(size=(count, count)).astype("f")
        return cv2.resize(f, (N, N), interpolation=cv2.INTER_CUBIC)

    # Broad substrate and a finer mask of tar-filled cracks.
    x = np.arange(N, dtype="f")[None, :] / px - L * 0.5 + 2.55
    y = np.arange(N - 1, -1, -1, dtype="f")[:, None] / px - L * 0.5

    def raster(paths, width=1, fill=1.0):
        a = np.zeros((N, N), "uint8")
        for path in paths:
            t = (np.asarray(path) - origin) * px * [1.0, -1.0] + N * 0.5
            cv2.polylines(
                a, [np.round(t * 16.0).astype("i")], False, int(255 * fill), width, cv2.LINE_AA, 4
            )
        return a.astype("f") / 255.0

    def random_walk(n, L, d, t0=None):
        if t0 is None:
            t0 = (rng.random(2) - 0.5) * 20.0 + origin
        v = t0.copy()
        path = [v]
        angle = rng.uniform(-3.14, 3.14)
        for j in range(n):
            angle += rng.normal() * d
            v = v + rng.uniform(0.48, 1.37) * L * np.array([np.cos(angle), np.sin(angle)])
            path.append(v)
        return path

    # Broken parting lines in two resurfaced strips and concrete under the apron.
    lines = [
        [
            (-7.8, 3.55),
            (-1.9, 2.51),
            (0.46, 2.12),
            (2.28, 1.724),
            (2.44, 1.635),
            (3.46, 1.536),
            (4.3, 1.369),
            (5.54, 1.154),
            (7.32, 0.784),
            (9.8, 0.37),
            (12.5, -0.107),
        ],
        [
            (-6, 1.05),
            (-0.8, -0.342),
            (0.25, -0.498),
            (0.8, -0.56),
            (2.97, -1.023),
            (4.17, -1.244),
            (4.98, -1.486),
            (7.82, -1.986),
            (11.9, -2.68),
        ],
        [
            (-1.0, 1.783),
            (-0.89, 0.73),
            (-0.675, -0.326),
            (-0.44, -0.84),
            (-0.401, -1.91),
            (-0.272, -2.41),
        ],
        [(1.881, 0.92), (1.947, 1.75), (2.0, 2.16), (1.961, 2.54), (1.87, 2.965), (2.19, 3.54)],
        [(2.31, 0.591), (2.403, 1.57), (2.35, 1.866), (2.42, 2.301), (2.69, 3.12)],
        [(3.436, 1.522), (3.47, 2.036), (3.584, 2.439), (3.72, 3.61), (3.765, 3.748)],
        [(4.183, -0.79), (4.19, -0.38), (4.26, 0.573), (4.401, 1.332)],
        [
            (2.92, -0.998),
            (3.427, -1.20),
            (3.596, -1.389),
            (3.693, -1.746),
            (3.925, -1.926),
            (4.1, -2.178),
            (4.28, -2.769),
        ],
        [
            (3.754, -3.46),
            (3.76, -2.56),
            (3.906, -2.188),
            (3.98, -1.88),
            (4.038, -1.52),
            (4.088, -0.95),
        ],
        [
            (2.306, -2.928),
            (2.98, -2.334),
            (3.401, -1.877),
            (3.64, -1.752),
            (3.998, -1.69),
            (4.203, -1.445),
            (4.717, -1.588),
            (4.907, -1.79),
        ],
        [(4.295, -2.854), (4.098, -2.248), (4.196, -1.815), (4.34, -1.628), (4.502, -1.496)],
        [(4.19, -1.24), (4.275, -1.645), (4.604, -2.265), (4.73, -2.54)],
        [(4.95, -0.663), (4.994, -1.76), (5.453, -1.604), (6.13, -1.967), (6.855, -2.153)],
        [
            (-1.38, -4.231),
            (-0.02, -3.553),
            (2.45, -3.37),
            (3.21, -3.29),
            (4.9, -3.084),
            (5.7, -2.85),
            (7.39, -2.77),
        ],
    ]
    joints = raster(lines[:2], 3)
    veins = raster(lines, 1)
    for n, s, fill in [(358, 0.23, 0.62), (410, 0.065, 0.547)]:
        veins = np.maximum(
            veins, raster([random_walk(rng.integers(3, 19), s, 0.466) for _ in range(n)], 1, fill)
        )
    # Local alligator cracking follows a nonuniform cell spacing.
    points = (rng.random((1031, 2)) - 0.5) * 20.0 + origin
    points = np.vstack(
        [
            points,
            rng.normal(size=(92, 2)) * [0.561, 0.313] + [4.141, -1.831],
            rng.normal(size=(67, 2)) * [0.791, 0.269] + [2.411, 2.721],
        ]
    )
    vor = Voronoi(points)
    paths = [
        vor.vertices[r]
        for r in vor.ridge_vertices
        if -1 not in r and rng.uniform() < 0.497 and np.max(abs(vor.vertices[r])) < 14.0
    ]
    area = raster(paths)
    decay = step(0.68, 2.53, grid(0.59) + 0.52 * grid(0.192) + 0.216)
    veins = np.maximum(veins, area * 0.827 * decay)
    dx = x + 2.36 + grid(0.107) * 0.014 + grid(0.04) * 0.005 + grid(0.016) * 0.0032
    dy = y - 1.32 + grid(0.105) * 0.014 + grid(0.044) * 0.0047 + grid(0.017) * 0.0032
    # Both masks use the same small displacement. The longitudinal coordinates stay in metres.
    mapx = ((dx - 2.36) - (origin[0] - 0.5 * L)) * px
    mapy = N - 1 - (dy + 1.32 + 0.5 * L) * px

    def warp(v):
        return cv2.remap(v, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    ref = cv2.GaussianBlur(joints, (0, 0), 0.018 * px)
    edges = warp(ref)
    veins = warp(veins)
    del mapx, mapy, dx, dy, joints, area, decay
    # Masks of lime bloom, old patchwork, the two painted rows and winter salt.
    rain = grid(1.137) * 0.534 + grid(0.412) * 0.442 + grid(0.094) * 0.265 + grid(0.0173) * 0.226
    oil = step(-0.161, 0.802, -rain) * step(1.4, 0.321, abs(y - 0.263 + 0.192 * x))
    pale = step(0.579, 1.349, grid(0.67) + grid(0.232) * 0.782 + grid(0.071) * 0.673 + rain * 0.377)
    dust = grid(0.012)
    chips = step(0.68, 1.996, dust + grid(0.023) * 0.173)
    ash = (
        1.0
        + 0.169 * rain
        + 0.083 * grid(0.032)
        + 0.181 * dust
        + 0.207 * chips
        + 0.155 * pale
        - 0.182 * oil
    )
    ash *= 1.0 - edges * 0.56
    ash += 0.089 * cv2.GaussianBlur(veins, (0, 0), 0.012 * px)
    ash = ash.clip(0.21, 1.841)
    # Repainted stripes at the two doors. Only traces survive over the joint.
    length = y + 0.18325 * x
    across = x - 0.18325 * y
    stripe = np.minimum(abs((across - 1.862 + 1.373) % 2.746 - 1.373), 1.0)
    stripe += 0.00374 * grid(0.144) + 0.0038 * grid(0.047) + 0.00316 * dust
    yellow = step(0.054, 0.047, stripe) * step(1.419, 1.429, length) * step(7.616, 7.602, length)
    # Faded old white strip on the other side of the gutter
    whitening = step(0.056, 0.04, abs(length + 0.417 + 0.013 * rain + 0.006 * dust)) * step(
        -0.31, 0.44, grid(0.48) + 0.435
    )
    band = step(0.162, 0.0, abs(length - 1.965))
    cracks = step(0.153, 0.815, veins + 0.087 * rain + 0.043 * grid(0.023))
    wear = (
        0.681 - 0.17 * pale + 0.18 * rain + 0.16 * grid(0.061) + 0.114 * dust - 0.159 * band
    ).clip(0.045, 1.0)
    pigment = yellow * wear
    rgb = np.zeros((N, N, 3), "f")
    for j, t in enumerate([0.267, 0.222, 0.181]):
        rgb[..., j] = t * ash
        if j == 1:
            rgb[..., j] += 0.007 * pale
        if j == 2:
            rgb[..., j] += 0.009 * pale
        rgb[..., j] += ((0.364, 0.306, 0.205)[j] - t) * 0.51 * whitening + 0.091 * chips * pale
        rgb[..., j] = rgb[..., j] * (1.0 - pigment) + (0.576, 0.431, 0.142)[j] * pigment
        rgb[..., j] *= 1.0 - 0.795 * cracks
    low = step(7.565, 9.95, np.maximum(abs(y), abs(x - 2.55)))
    rgb = rgb * (1.0 - low[..., None]) + low[..., None] * np.array([0.251, 0.218, 0.18], "f")
    dither = grid(0.008) * 0.118
    disp = (
        0.47 + 0.127 * (ash - 1.0) - 0.347 * cracks - 0.064 * edges + 0.129 * chips + dither
    ) * (1.0 - low) + 0.48 * low

    def write(name, v):
        root.mkdir(exist_ok=True)
        cv2.imwrite(
            str(root / (name + ".png")),
            (v.clip(0.0, 1.0) * 255.0 + 0.5).astype("uint8"),
            [cv2.IMWRITE_PNG_COMPRESSION, 2],
        )

    print("Mean linear reflectance", np.mean(rgb, axis=(0, 1), dtype="d"))
    write("gravel", np.sqrt(rgb[..., ::-1]))
    write("height", disp)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    field(int(sys.argv[1]) if len(sys.argv) > 1 else 3840)
