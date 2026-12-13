"""Render all matched cameras and create fixed-scale pairs, alpha overlays and contour metrics."""

from quick import *
import argparse
from time import perf_counter

ROOT = Path("compare")


def make_pair(photo, render):
    return Image.fromarray(np.hstack([np.array(photo), np.array(render)]))


def contour(m):
    return m & ~cv2.erode(m.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)


def score(mask, ref):
    a, b = [contour(v) for v in [mask, ref]]
    disp = np.r_[
        cv2.distanceTransform((~b).astype("uint8"), cv2.DIST_L2, 5)[a],
        cv2.distanceTransform((~a).astype("uint8"), cv2.DIST_L2, 5)[b],
    ]
    return dict(
        iou=round((mask & ref).sum() / (mask | ref).sum(), 5),
        median=round(float(np.median(disp)), 2),
        p90=round(float(np.quantile(disp, 0.9)), 2),
    )


def matte(i, source="silhouettes"):
    return cv2.imread(str(WORK / f"{source}/{i:02}.png"), 0) > 127


def pair(out, i, im, mask=None):
    name = f"{i:02}"
    photo = shot(i)
    im = im.convert("RGB")
    if im.size != photo.size:
        im = im.resize(photo.size, Image.Resampling.LANCZOS)
    im.save(out / f"{name}-render.png")
    make_pair(photo, im).save(out / f"{name}-pair.jpg", quality=96, subsampling=0)
    Image.blend(photo, im, 0.5).save(out / f"{name}-overlay.png")
    if mask is not None and i < 25:
        ref = matte(i)
        if mask.shape != ref.shape:
            mask = cv2.resize(mask.astype("uint8"), (1440, 1080), interpolation=0) > 0
        # Fill small gaps inside the model, preserve daylight at the tires.
        hull = np.zeros_like(ref, "uint8")
        contours, _ = cv2.findContours(
            mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(hull, contours, -1, 1, -1)
        mask = hull > 0
        a = np.array(photo) * 0.37
        a[ref & ~mask] = [238, 96, 45]
        a[mask & ~ref] = [38, 218, 218]
        a[contour(ref)] = [250, 170, 110]
        a[contour(mask)] = [126, 248, 246]
        Image.fromarray(a.astype("uint8")).save(out / f"{name}-outline.png")
        return score(mask, ref)


def overview(folder, ids=None, max_w=445, max_h=231, filename=None, source="render"):
    ids = ids if ids is not None else list(range(25))
    cols = 2 if source == "pair" else 3
    board = Image.new(
        "RGB", (max_w * cols, max_h * ((len(ids) + cols - 1) // cols)), (231, 232, 232)
    )
    draw = ImageDraw.Draw(board)
    from board import font

    for j, i in enumerate(ids):
        p = folder / f"{i:02}-{source}.{'jpg' if source == 'pair' else 'png'}"
        if not p.exists():
            continue
        im = Image.open(p)
        l, t, r, b = crop(i, 20) if i < 25 else (0, 0, 1440, 1080)
        if source == "pair":
            im = make_pair(im.crop((l, t, r, b)), im.crop((l + 1440, t, r + 1440, b)))
        else:
            im = im.crop((l, t, r, b))
        im.thumbnail((max_w - 4, max_h - 6), Image.Resampling.LANCZOS)
        x, y = (j % cols) * max_w, (j // cols) * max_h
        board.paste(im, (x + (max_w - im.width) // 2, y + (max_h - im.height) // 2))
        draw.rounded_rectangle([x + 4, y + 4, x + 29, y + 21], radius=3, fill="#212631")
        draw.text((x + 16, y + 12), f"{i:02}", font=font(12), anchor="mm", fill="white")
    board.save(filename or folder / f"overview-{source}.jpg", quality=96)


def annotate(folder, issues):
    # Vector labels are applied on copies of the rendered frames only.
    from board import font

    out = Image.new("RGB", (1160, 335 * 3), (239, 240, 242))
    text = ImageDraw.Draw(out)
    for j, (i, pos, title) in enumerate(issues, 1):
        im = Image.open(folder / f"{i:02}-render.png").convert("RGB")
        draw = ImageDraw.Draw(im)
        x, y, a, b = pos
        draw.ellipse(pos, outline="#fff", width=6)
        draw.ellipse(pos, outline="#ee3734", width=4)
        draw.ellipse((x - 7, y - 7, x + 31, y + 31), fill="#d72320", outline="white", width=2)
        draw.text((x + 12, y + 11), str(j), font=font(21), anchor="mm", fill="white")
        im.save(folder / f"marked-{j}.png")
        box = crop(i, 34) if i < 25 else (0, 0, 1440, 1080)
        im = im.crop(box)
        im.thumbnail((560, 291), Image.Resampling.LANCZOS)
        left = ((j - 1) % 2) * 580
        y = ((j - 1) // 2) * 335
        out.paste(im, (left + 290 - im.width // 2, y + 149 - im.height // 2))
        text.text(
            (left + 12, y + 313), f"{j}   {title}", anchor="lm", font=font(17), fill="#222735"
        )
    out.crop((0, 0, 1160, 335 * ((len(issues) + 1) // 2))).save(folder / "critique.jpg", quality=97)


def evaluate(out, src="hull", ids=None, mode="paint", spp=1, existing=None):
    out.mkdir(exist_ok=True, parents=True)
    if ids is None:
        ids = range(25)
    if src == "hull":
        tr = Tracer(WORK / "fit-hull.ply")
    else:
        s = Snapshot(src) if not existing else None
        tr = Tracer(quickscene(src, True), shade=False)
    results = {}
    for i in ids:
        start = perf_counter()
        if src == "hull":
            frame, z = tr.clay(C[i], 1440, 1080)
            im = Image.fromarray(frame)
        else:
            z = tr.trace(C[i]) if i < 25 else None
            if existing:
                im = Image.open(Path(existing) / f"{i:02}.png")
            else:
                im = s.render(i, mode=mode, ratio=spp)
        results[i] = pair(out, i, im, np.isfinite(z) if z is not None else None)
        print(i, results[i], round(perf_counter() - start, 2), flush=True)
    (out / "geometry.json").write_text(json.dumps(results, indent=2))
    overview(out, ids)
    overview(out, ids, 701, 234, source="pair")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("src", nargs="?", default="hull")
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--mode", default="paint")
    p.add_argument("--existing")
    p.add_argument("--ss", type=float, default=1.0)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.out, args.src, args.ids, args.mode, args.ss, args.existing)
