from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageEnhance
import numpy as np, cv2, sys, os

base = Path("atelier/real")
work = base / "work"
study = work / "guide"
study.mkdir(exist_ok=True)
DEKALB = {90: 0, 91: 1, 92: 2, 93: 3, 94: 4, 95: 5, 96: 9, 97: 12, 98: 13}


def shot(i):
    if 131 <= i <= 135:
        k = ["front", "oblique", "profile", "rear", "lamp"][i - 131]
        p = Image.open("examples/srt8/" + k + ".jpg").convert("RGB")
        base = Image.new("RGB", (1440, 1080), "#17191b")
        base.paste(p, (0, 60))
        return base
    if i in (87, 88, 89):
        name = {87: "latewing/0", 88: "srtmirror/4", 89: "doorwing/3"}[i]
        p = Image.open("refs/stock/details/" + name + ".jpg").convert("RGB")
        if i == 88:
            p = p.transpose(Image.Transpose.ROTATE_270)
        base = Image.new("RGB", (1440, 1080), "#f8f8f8")
        w, h = map(round, np.array(p.size) * min(1440 / p.width, 1080 / p.height))
        base.paste(p.resize((w, h), Image.Resampling.LANCZOS), ((1440 - w) // 2, (1080 - h) // 2))
        return base
    if i in (84, 85, 86):
        image = Image.open(
            "refs/stock/details/handlewell/" + {84: "0", 85: "4", 86: "6"}[i] + ".jpg"
        ).convert("RGB")
        base = Image.new("RGB", (1440, 1080), "#17191b")
        w, h = map(round, np.array(image.size) * min(1440 / image.width, 1080 / image.height))
        base.paste(
            image.resize((w, h), Image.Resampling.LANCZOS), ((1440 - w) // 2, (1080 - h) // 2)
        )
        return base
    if i in DEKALB:
        image = Image.open(f"refs/stock/dekalb/{DEKALB[i]:02}.jpg").convert("RGB")
        base = Image.new("RGB", (1440, 1080), "#17191b")
        h = round(1440 / image.width * image.height)
        base.paste(image.resize((1440, h), Image.Resampling.LANCZOS), (0, (1080 - h) // 2))
        return base
    if i == 80:
        image = Image.open("refs/stock/details/crownlens/8.jpg").convert("RGB")
        base = Image.new("RGB", (1440, 1080), "#17191b")
        base.paste(image.resize((1440, 960), Image.Resampling.LANCZOS), (0, 60))
        return base
    if 71 <= i <= 79:
        image = Image.open(f"refs/stock/autoweek/{i - 70}.jpg").convert("RGB")
        # Fit the press photo into the shared calibration raster with no stretching.
        base = Image.new("RGB", (1440, 1080), "#17191b")
        base.paste(image.resize((1440, 900), Image.Resampling.LANCZOS), (0, 90))
        return base
    return (
        Image.open(work / f"exterior/{i:02}.png").convert("RGB")
        if i < 25
        else Image.open(f"refs/stock/{i:02}.jpg").convert("RGB").resize((1440, 1080))
    )


def font(n):
    from matplotlib.font_manager import findfont

    return ImageFont.truetype(findfont("Liberation Sans"), n)


def grid(im, box, scale=1, step=50):
    w, h = np.round((np.array(box[2:]) - box[:2]) * scale).astype(int)
    photo = im.crop(box).resize((w, h), Image.Resampling.LANCZOS)
    img = Image.new("RGB", (w + 60, h + 34), "#fcfbfb")
    img.paste(photo, (30, 17))
    d = ImageDraw.Draw(img, "RGBA")

    def tick(pt, t):
        d.text(pt, str(t), anchor="mm", font=font(11), fill="#182834")

    for x in range((box[0] + step - 1) // step * step, box[2] + 1, step):
        px = 30 + (x - box[0]) * scale
        tick((px, 8), x)
        tick((px, h + 25), x)
        d.line((px, 17, px, h + 17), fill=(107, 255, 255, 114 if x % (step * 2) == 0 else 70))
    for y in range((box[1] + step - 1) // step * step, box[3] + 1, step):
        py = 17 + (y - box[1]) * scale
        tick((14, py), y)
        tick((w + 45, py), y)
        d.line((30, py, w + 30, py), fill=(255, 235, 126, 107 if y % (step * 2) == 0 else 62))
    return img


def crop(i, pad=25):
    p = work / f"masks/{i:02}.png"
    if not p.exists():
        return (0, 235, 1440, 960)
    mask = cv2.imread(str(p), 0)
    m = cv2.connectedComponentsWithStats((mask >= 120).astype("uint8"))[2]
    x, y, w, h, _ = m[1:][np.argmax(m[1:, -1])]
    return max(0, x - pad), max(0, y - pad), min(1440, x + w + pad), min(1080, y + h + pad)


if __name__ == "__main__":
    if sys.argv[1] == "range":
        for i in range(25):
            box = crop(i)
            grid(shot(i), box, 1, 50).save(study / f"{i}.jpg", quality=96)
            print(i, box)
    elif sys.argv[1] == "sample":
        seq = [int(s) for s in sys.argv[2:]]
        rows = int(np.ceil(len(seq) / 3))
        out = Image.new("RGB", (1260, rows * 252), "#f1f2f3")
        d = ImageDraw.Draw(out)
        for j, i in enumerate(seq):
            im = shot(i).crop(crop(i))
            im.thumbnail((416, 230))
            x = j % 3 * 420
            y = j // 3 * 252
            out.paste(im, (x + 210 - im.width // 2, y + 115 - im.height // 2))
            d.text((x + 3, y + 230), str(i), font=font(14), fill="#222")
        out.save(study / "sample.jpg", quality=96)
    else:
        i = int(sys.argv[1])
        box = tuple(map(int, sys.argv[2:6]))
        grid(shot(i), box, float(sys.argv[6]), int(sys.argv[7])).save(study / f"crop{i}.png")
