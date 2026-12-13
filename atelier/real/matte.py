from optics import *
from board import shot, crop
from scipy.ndimage import gaussian_filter1d
import os, sys


def prepare(im, a):
    # retain the largest connected contour, with windows, lamp highlights and cutouts filled
    n, labels, stats, _ = cv2.connectedComponentsWithStats((a > 125).astype("uint8"))
    keep = 1 + np.argmax(stats[1:, 4])
    m = np.uint8(labels == keep)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contour = max(
        cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea
    )
    m = cv2.drawContours(m * 0, [contour], -1, 255, -1)
    return m, contour[:, 0].astype(float)


def smooth(p, w=2):
    return gaussian_filter1d(p, w, axis=0, mode="wrap")


def interp(a, P):
    return cv2.remap(
        a,
        P[:, :, 0].astype("f"),
        P[:, :, 1].astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def norm(p):
    return (p * p).sum(-1) ** 0.5


def edgeboundary(p, im):
    p = smooth(p, 0.75)
    t = smooth(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0), 2.8)
    n = np.stack((t[:, 1], -t[:, 0]), axis=-1) / norm(t)[:, None].clip(0.1)
    im = cv2.GaussianBlur(im.astype("f"), (5, 5), 0.68)
    offset = np.arange(-10, 10.1, 0.5)
    pixel = p[:, None, :] + n[:, None, :] * offset[None, :, None]
    col = interp(im, pixel)
    diff = np.clip(norm(np.roll(col, -2, axis=1) - np.roll(col, 2, axis=1)), 0, 185)
    diff[:, :3] = diff[:, -3:] = 0
    cost = 0.046 * abs(offset) ** 1.64 - np.log(1 + diff / 18) * 1.65
    cost[:, abs(offset) > 8] = 1e4
    # optimize a coherent edge along the contour, with a robust second pass at bumps
    dr = np.abs(np.subtract.outer(offset, offset))
    T = np.minimum(0.20 * dr + 0.36 * dr**2, 4)
    scores = cost[0].copy()
    hist = np.empty(cost.shape, dtype=np.int32)
    for j in range(1, len(cost)):
        prop = scores[:, None] + T
        hist[j] = np.argmin(prop, axis=0)
        scores = cost[j] + np.min(prop, axis=0)
    z = np.empty(len(scores) * 0 + len(cost), int)
    z[-1] = np.argmin(scores)
    for j in range(len(z) - 1, 0, -1):
        z[j - 1] = hist[j, z[j]]
    delta = smooth(offset[z], 1.5)
    q = p + delta[:, None] * n
    return smooth(q, 0.9)


def build(i, out):
    path = WORK / f"masks/{i:02d}.png"
    im = np.array(shot(i))
    m, p = prepare(im, cv2.imread(str(path), 0))
    q = edgeboundary(p, im)
    a = np.rint(q * 16).astype(np.int32)
    fine = cv2.fillPoly(np.zeros_like(m), [a], 255, cv2.LINE_AA, shift=4)
    # manual silhouette extensions and cleanups around real specular edges
    cv2.imwrite(str(out / f"{i:02}.png"), fine)
    np.save(out / f"{i:02}.npy", q)
    x0, y0, x1, y1 = crop(i)
    cv2.polylines(im, [a], True, (42, 255, 210), 1, cv2.LINE_AA, shift=4)
    cv2.imwrite(str(out / f"check{i}.jpg"), im[y0:y1, x0:x1, ::-1])


if __name__ == "__main__":
    out = WORK / "profiles"
    out.mkdir(exist_ok=True)
    for i in range(25):
        build(i, out)
