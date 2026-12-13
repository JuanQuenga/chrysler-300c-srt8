"""Cross-check the photograph silhouettes at reflective edges and tire contacts.
Only real, full-frame image coordinates and the prior segmentation are read here.
No model coordinates or model prediction enter this tool.
"""

from handtrace import *
from board import font, ImageDraw

reviewed = WORK / "silhouettes"


def photo_bounds(i, source="traces"):
    pts = np.load(WORK / source / f"{i:02}.npy")
    return *np.round(pts.min(0)).astype(int), *np.round(pts.max(0)).astype(int)


def atlas(indices, region="top", source="traces", r=1.0, show=False):
    b = []
    for i in indices:
        x0, y0, x1, y1 = photo_bounds(i)
        if region == "top":
            x0 = max(0, x0 + 18)
            x1 = min(1439, x1 - 18)
            y0 -= 23
            y1 = y0 + 166
        if region == "base":
            x0 = max(0, x0 - 20)
            x1 = min(1439, x1 + 20)
            y1 += 24
            y0 = y1 - 222
        photo = np.array(shot(i))
        if region == "base":
            photo = np.uint8(np.power(photo / 255.0, 0.445) * 255.0)
        if show:
            p = np.load(WORK / source / f"{i:02}.npy")
            a = photo.copy()
            cv2.polylines(
                a, [np.rint(p * 16).astype("i")], True, (35, 255, 191), 1, cv2.LINE_AA, shift=4
            )
            photo = cv2.addWeighted(photo, 0.287, a, 0.713, 0.0)
        v = grid(
            Image.fromarray(photo), (int(x0), int(y0), int(x1), int(y1)), r, 50 if r < 1.25 else 25
        )
        d = ImageDraw.Draw(v)
        d.rectangle((0, 0, 30, 22), fill="#181d23")
        d.text((15, 11), str(i), font=font(14), anchor="mm", fill="white")
        b.append(v)
    sheet = Image.new("RGB", (max(q.width for q in b), sum(q.height for q in b)), (236, 236, 237))
    t = 0
    for q in b:
        sheet.paste(q, (0, t))
        t += q.height
    sheet.save(WORK / "atlas.png")


def final_trace(i):
    from outlines import upper, contact, wing, changes

    p = np.load(WORK / f"traces/{i:02}.npy")
    for L in [upper, contact, wing, changes]:
        for path in L.get(i, []):
            p = replace(p, path)
    p = smooth(resample(p, 0.55), 0.94)
    q = np.rint(p * 16).astype("i")
    large = cv2.fillPoly(
        np.zeros((1080 * 4, 1440 * 4), "uint8"), [q + 6], 255, cv2.LINE_AA, shift=2
    )
    area = cv2.resize(large, (1440, 1080), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(reviewed / f"{i:02}.png"), area)
    np.save(reviewed / f"{i:02}.npy", p)


if __name__ == "__main__":
    reviewed.mkdir(exist_ok=True)
    for i in list(map(int, sys.argv[1:])) or range(25):
        final_trace(i)


def rims(ids, source="traces", scale=1.78, mode="chroma", show=False):
    from bundle import wheels

    groups = []
    for i in ids:
        base = np.array(shot(i)).astype("f")
        rgb = 255 * (base / 255.0) ** 0.382
        # Shadowed pavement is noticeably bluer than the black sidewall.
        c = (base[:, :, 2] - base[:, :, 0]) / np.maximum(20.0, base.mean(2))
        if mode == "chroma":
            rgb[:, :, 2] += np.clip(c * 91, -51, 76)
            rgb[:, :, 0] -= np.clip(c * 36, -51, 76)
        elif mode == "light":
            val = cv2.GaussianBlur(rgb, (0, 0), 2.8)
            rgb = rgb * 1.44 + 1.79 * (rgb - val)
        if show:
            p = np.load(WORK / source / f"{i:02}.npy")
            cv2.polylines(
                rgb, [np.rint(p * 16).astype("i")], True, (38, 241, 160), 1, cv2.LINE_AA, shift=4
            )
        src = Image.fromarray(np.uint8(np.clip(rgb, 0.0, 255.0)))
        row = []
        for j, L in wheels[i].items():
            _, _, l, t, r, b = L[:6]
            d = (b - t) / 2.0
            start = int(l - 0.949 * d)
            end = int(r + 0.954 * d)
            if r - l < 0.76 * d:
                if l < 720:
                    start -= round(d * 0.3)
                else:
                    end += round(d * 0.3)
            im = grid(src, (start, int(b - 0.835 * d), end, int(b + 0.644 * d)), scale, 25)
            draw = ImageDraw.Draw(im)
            draw.rectangle((0, 0, 30, 18), fill="#14181c")
            draw.text((15, 10), str(i), font=font(13), anchor="mm", fill="white")
            row.append(im)
        groups.append(row)
    board = Image.new(
        "RGB",
        (
            max(sum(q.width for q in r) for r in groups),
            sum(max(q.height for q in r) for r in groups),
        ),
        (236, 236, 237),
    )
    y = 0
    for row in groups:
        x = 0
        for q in row:
            board.paste(q, (x, y))
            x += q.width
        y += max(q.height for q in row)
    board.save(WORK / "rims.png")
