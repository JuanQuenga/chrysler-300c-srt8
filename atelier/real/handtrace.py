"""Second-pass silhouette traces on actual photographs.
Only the camera images and initial segmentations are inputs. No model or projected vertex
guides are used in this pass. Anchors edit the shorter arc of a closed image contour.
"""

from matte import *
from board import grid, Image
from scipy.interpolate import CubicSpline

clean = WORK / "traces"


def resample(line, space=0.94, closed=True, curve=False):
    q = np.vstack([line, line[0]]) if closed else np.array(line)
    s = np.r_[0, np.cumsum(norm(np.diff(q, axis=0)))]
    ok = np.r_[True, np.diff(s) > 0.2]
    x = np.linspace(0, s[-1], round(s[-1] / space) + 1, endpoint=not closed)
    if curve:
        return CubicSpline(s[ok], q[ok], bc_type="periodic" if closed else "natural")(x)
    return np.array([np.interp(x, s, q[:, j]) for j in range(2)]).T


def inputpath(a):
    curve = a.startswith("~")
    a = a.lstrip("~")
    controls = np.fromstring(a, sep=" ").reshape(-1, 2)
    return resample(controls, 1, False, curve)


def replace(p, s):
    a = inputpath(s)
    j, k = norm(p - a[0]).argmin(), norm(p - a[-1]).argmin()
    if (k - j) % len(p) > len(p) / 2:
        j, k = k, j
        a = a[::-1]
    q = np.roll(p, -k, 0)[: (j - k) % len(p) + 1]
    return np.vstack((q, a))


def refine(p, im):
    p = smooth(resample(p), 0.84)
    t = smooth(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0), 1.58)
    n = np.stack((t[:, 1], -t[:, 0]), axis=-1) / norm(t)[:, None].clip(0.1)
    l = cv2.GaussianBlur(np.power(im.astype("f") / 255, 0.69) * 255, (5, 5), 0.62)
    off = np.arange(-5.0, 5.02, 0.25)
    pts = p[:, None] + n[:, None] * off[None, :, None]
    pix = interp(l, pts)
    diff = np.clip(norm(np.roll(pix, -4, axis=1) - np.roll(pix, 4, axis=1)), 0, 182.0)
    diff[:, :4] = diff[:, -4:] = 0
    score = 0.084 * np.abs(off) ** 1.63 - np.log(1 + diff / 17.0) * 1.83
    score[:, abs(off) > 3.98] = 1e4
    dr = np.abs(np.subtract.outer(off, off))
    T = np.minimum(0.31 * dr + 0.81 * dr**2, 9)
    cost = score[0].copy()
    hist = np.empty(score.shape, "i")
    for j in range(1, len(score)):
        prop = cost[:, None] + T
        hist[j] = np.argmin(prop, axis=0)
        cost = score[j] + np.min(prop, axis=0)
    ids = np.empty(len(score), int)
    ids[-1] = np.argmin(cost)
    for j in range(len(ids) - 1, 0, -1):
        ids[j - 1] = hist[j, ids[j]]
    delta = smooth(off[ids], 0.89)
    return smooth(p + delta[:, None] * n, 0.79)


def finish(i):
    from paths import manual

    im = np.array(shot(i))
    p = np.load(WORK / f"profiles/{i:02}.npy")
    for edits in manual.get(i, []):
        p = replace(p, edits)
    p = refine(p, im)
    q = np.rint(p * 16).astype("i")
    # The native outline stays at subpixel precision. Downsample a filled higher-resolution
    # raster for the binary-area check, with a consistent half-pixel convention.
    large = cv2.fillPoly(
        np.zeros((1080 * 4, 1440 * 4), "uint8"), [q + 6], 255, cv2.LINE_AA, shift=2
    )
    fine = cv2.resize(large, (1440, 1080), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(clean / f"{i:02}.png"), fine)
    np.save(clean / f"{i:02}.npy", p)
    x0, y0, x1, y1 = crop(i)
    cv2.polylines(im, [q], True, (23, 255, 194), 1, cv2.LINE_AA, shift=4)
    cv2.imwrite(str(clean / f"check{i}.jpg"), im[y0:y1, x0:x1, ::-1])


def study(i, rect, ratio=1, tick=25, stage="profiles", gamma=0.72):
    photo = np.array(shot(i))
    orig = np.uint8(np.power(photo / 255.0, gamma) * 255.0)
    if stage != "none":
        p = np.load(WORK / stage / f"{i:02}.npy")
        cv2.polylines(
            orig, [np.rint(p * 16).astype("i")], True, (45, 255, 197), 1, cv2.LINE_AA, shift=4
        )
    if rect is None:
        rect = crop(i)
    grid(Image.fromarray(orig), rect, ratio, tick).save(WORK / f"guided{i}.png")


if __name__ == "__main__":
    clean.mkdir(exist_ok=True)
    for i in list(map(int, sys.argv[1:])) or range(25):
        finish(i)
