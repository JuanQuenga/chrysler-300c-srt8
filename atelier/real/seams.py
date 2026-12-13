"""Multi-view triangulation of the three door lines through a stack of horizontal sections."""

from optics import *
from marks import side as sign
import sides, flanks
from board import shot, font
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from functools import lru_cache

C = load_cameras("fit-cameras")
ids = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17]
paths = [CubicSpline(z, x) for z, x in (p[::-1, ::-1].T for p in flanks.door_paths())]


@lru_cache(None)
def img(i):
    return np.array(shot(i))


def base(j, z):
    x = paths[j](z)
    return sides.side(x, z, False)


def project_to(i, p):
    return project(C[i], p * [1, sign(i), 1])


def stripe(i, p, t, normal=True):
    u = project_to(i, p)
    if normal:
        d = np.gradient(u, axis=0)[:, ::-1] * [1, -1]
        d *= np.sign(d[:, 0:1])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
    else:
        d = np.array([1.0, 0.0])[None, :]
    return cv2.remap(
        img(i),
        (u[:, None, :] + d[:, None, :] * t[None, :, None]).astype("f"),
        None,
        cv2.INTER_CUBIC,
    )


def contact(j, fn=None, prefix=""):
    h = 470
    w = 70
    z = np.linspace([966, 1003, 1020][j], 250, h)
    p = (fn or base)(j, z)
    page = Image.new("RGB", (len(ids) * (w + 4) + 72, h + 32), "#fff")
    draw = ImageDraw.Draw(page)
    for n, i in enumerate(ids):
        patch = stripe(i, p, np.linspace(-8, 8, w))
        x0 = 44 + n * (w + 4)
        page.paste(Image.fromarray(patch), (x0, 22))
        draw.text((x0 + w // 2, 11), str(i), fill="#111", font=font(13), anchor="mm")
        for y in range(18, h + 18, 12):
            draw.line((x0 + w / 2, y, x0 + w / 2, y + 2), "#48effd", 1)
    for v in range(300, int(z[0]), 100):
        y = 22 + int((z[0] - v) / (z[0] - z[-1]) * h)
        draw.text((21, y), str(v), font=font(13), fill="#111", anchor="mm")
        for n in range(len(ids) + 1):
            draw.line((40 + n * (w + 4), y, 43 + n * (w + 4), y), "#000", 1)
    page.save(WORK / f"{prefix}seam{j}.png")


if __name__ == "__main__":
    for j in range(3):
        contact(j)


def dark(x):
    # Cubic interpolation below 3px. The factory shutline has an asymmetric specular edge.
    # Decreasing luminance drives response but a monotonic step cannot win both sides.
    m = np.arange(len(x))


def scan(j, fn=base, save=False):
    z = np.arange(260.0, [971.0, 1011.0, 1051.0][j], 2.0)
    p = fn(j, z)
    step = 0.2
    t = np.arange(-17.0, 17.0 + step * 0.5, step)
    offsets = []
    maps = []
    from scipy.ndimage import gaussian_filter, minimum_filter, maximum_filter

    for i in ids:
        patch = stripe(i, p, t)
        # Use all channels in very dark shadows and avoid bias towards blue skylight in highlights.
        d = patch @ np.array([0.52, 0.29, 0.19])
        q = gaussian_filter(np.log(d + 14.0), [3.0, 1.65])

        def sidepeak(d):
            k = int(round(d / step))
            a = q - np.roll(q, k, axis=-1)
            b = q - np.roll(q, -k, axis=-1)
            return -np.maximum(a, b) * 0.58 - (a + b) * 0.21

        r = sidepeak(1.7) * 0.45 + sidepeak(2.5) * 0.32 + sidepeak(3.25) * 0.23
        r = r.clip(0, 0.48)
        r /= 0.047 + np.amax(r[:, 20:-20], axis=1, keepdims=True)
        r[:, 0:19] = r[:, -19:] = 0.0
        r = gaussian_filter(r, [3.65, 2.2])
        if i in [0, 1, 2] and j > 0:
            r *= 0.4  # Some upward-facing lips hide their seams.
        maps.append(r)
        pix = project_to(i, p)
        normal = np.gradient(pix, axis=0)[:, ::-1] * [1, -1]
        normal *= np.sign(normal[:, 0:1])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        offsets.append(
            np.stack(
                [(normal * (project_to(i, p + v) - pix)).sum(1) for v in np.eye(3)[:2]], axis=-1
            )
        )
    offsets = np.array(offsets)
    maps = np.array(maps)
    # At each height vote for a correction in 2-D, with an expectation of coherent curvature.
    g = np.mgrid[-24.0:25.0:1.0, -12.0:41.0:1.0].reshape(2, -1).T
    votes = np.zeros((len(z), len(g)))
    for m, off in zip(maps, offsets):
        k = (off @ g.T - t[0]) / step
        val = np.rint(k).astype("i").clip(0, len(t) - 1)
        votes += m[np.arange(len(z))[:, None], val]
    votes = gaussian_filter(votes, [5, 0])
    votes -= 0.08 * np.sum((g / [18, 28]) ** 2, axis=1)[None]
    pos = g[np.argmax(votes, 1)]
    print("Seam", j, "max score", round(np.max(votes), 2))
    if save:
        np.savez(WORK / f"scan-{j}.npz", p=p, maps=maps, offsets=offsets, t=t, votes=votes, g=g)
    return p, offsets, t, maps, pos, votes, g


def info(j, save=False):
    p, a, t, m, pos, v, g = scan(j, save=save)
    print("Z    Base X  Y   dx   dy   new X  Y   score")
    for n in range(0, len(p), 10):
        print(
            "%4d %5d %5d %4d %4d   %5d %4d %5.1f"
            % tuple(np.r_[p[n, 2], p[n, :2], pos[n], p[n, :2] + pos[n], v[n].max()])
        )


def lower_glass(j, z):
    # Door-gap end, gap between the paint posts, and the front and rear sides of the B-pillar.
    # Positions agree with canopy.post
    x0, x1 = [(2729.5, 2801.0), (2651, 2724.5), (2834, 2875), (3510, 3524)][j - 3]
    x = x0 + (x1 - x0) * ((z - sides.lower(x0) - 20.0) / (sides.upper(x1) - sides.lower(x0) - 27.0))
    return sides.aperture(x, z) + [0, 1, 0]


def glass_contact():
    for j in range(3, 7):
        h = 438
        w = 59
        z = np.linspace(1375.0, 996.0, h)
        p = lower_glass(j, z)
        page = Image.new("RGB", (len(ids) * (w + 4) + 72, h + 32), "#fff")
        draw = ImageDraw.Draw(page)
        for n, i in enumerate(ids):
            patch = stripe(i, p, np.linspace(-10, 10, w))
            x0 = 44 + n * (w + 4)
            page.paste(Image.fromarray(patch), (x0, 22))
            draw.text((x0 + w // 2, 11), str(i), fill="#111", font=font(13), anchor="mm")
            for y in range(18, h + 18, 10):
                draw.line((x0 + w / 2, y, x0 + w / 2, y + 2), "#48effd", 1)
        page.save(WORK / f"seam{j}.png")


def step_edge(j, sigma=0.86):
    from scipy.ndimage import gaussian_filter

    z = np.arange(1020.0, 1369.0, 1.0)
    p = lower_glass(j, z)
    t = np.arange(-18.0, 18.01, 0.20)
    maps = []
    offsets = []
    for i in ids:
        patch = stripe(i, p, t)
        q = gaussian_filter(np.log(np.mean(patch, 2) + 12.0), [5.0, sigma / 0.2])
        g = np.gradient(q, axis=1)
        # strongest edge towards black. Front of B (4) faces forward.
        sign = (1 if j in (4, 6) else -1) * (-1 if i < 9 else 1)
        if j == 3:
            score = np.minimum(np.roll(q, 9, 1), np.roll(q, -9, 1)) - q
        else:
            score = sign * g * 10
        score = score.clip(0, 0.5)
        score /= np.maximum(0.17, score.max(1, keepdims=True) + 0.054)
        score[:, :20] = score[:, -20:] = 0
        maps.append(gaussian_filter(score, [5.0, 1.7]))
        pix = project_to(i, p)
        normal = np.gradient(pix, axis=0)[:, ::-1] * [1, -1]
        normal *= np.sign(normal[:, 0:1])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        offsets.append(
            np.stack(
                [(normal * (project_to(i, p + v) - pix)).sum(1) for v in np.eye(3)[:2]], axis=-1
            )
        )
    g = np.mgrid[-35:36:1.0, -45:46:1.0].reshape(2, -1).T
    votes = np.zeros((len(z), len(g)))
    for m, a in zip(maps, offsets):
        k = np.rint((a @ g.T - t[0]) / 0.2).astype("i").clip(0, len(t) - 1)
        votes += m[np.arange(len(z))[:, None], k]
    votes = gaussian_filter(votes, [6.0, 0]) - 0.1 * np.sum((g / [18.0, 30.0]) ** 2, axis=1)[None]
    pos = g[np.argmax(votes, 1)]
    return p, pos, votes.max(1)
