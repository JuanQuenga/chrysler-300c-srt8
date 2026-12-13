"""Reproducible depth and form comparison. Camera-space Z shown in metres."""

from relief import *
from PIL import Image
from io import BytesIO
import base64

nav = {
    14: "Passenger side",
    7: "Rear corner",
    4: "Driver side",
    0: "Front corner",
    9: "Rear",
    19: "Front",
}
bg = np.array([13, 21, 27], "uint8")


def lut(stops):
    ramp = np.array([list(bytes.fromhex(s)) for s in stops.split()])
    L = np.arange(len(ramp))
    return (
        np.round([np.interp(np.linspace(0, len(L) - 1, 256), L, row) for row in ramp.T])
        .astype("uint8")
        .T
    )


depthLUT = lut("fff5b7 fdd581 f69d53 e66554 b33965 7a2a7f 492470 252355 182344")
difLUT = lut("00bfc8 188b9f 246072 2b404d 292c33 523942 855045 cc6e44 ffb858")


def rgb(q, l):
    rgb = l[np.round(np.clip(np.nan_to_num(q, nan=0), 0.0, 1.0) * 255).astype("uint8")]
    rgb[~np.isfinite(q)] = bg
    return rgb


def shade(z, c):
    # Unproject differential geometry after softening all depth maps equally.
    p = np.nan_to_num(z)
    s = smooth(z, 2.35)
    dz, dx = np.gradient(s)
    q = c[6]
    y, x = np.ogrid[:1080, :1440]
    scale = np.stack([q * dx, q * dz, -s - (x - c[9]) * dx - (y - c[10]) * dz], axis=-1)
    scale /= np.linalg.norm(scale, axis=-1, keepdims=True).clip(1.0e-8)
    light = np.array([-0.4, -0.844, -0.349])
    u = scale @ light
    v = np.clip(0.51 + 0.54 * u - 0.119 * scale[..., 2], 0.12, 1.0)
    im = np.uint8(np.nan_to_num(v)[:, :, None] * [216, 232, 240])
    im[p <= 0] = bg
    return im


def web(im, lim):
    buf = BytesIO()
    im = Image.fromarray(im)
    im.thumbnail((lim, round(lim * 0.77)), Image.Resampling.LANCZOS)
    im.save(buf, "WEBP", quality=94, method=3)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def view(i, dest, lim=680, choose=preds):
    mask = cv2.imread(str(WORK / f"traces/{i:02}.png"), 0) > 120
    z = read(i, dest)
    for k in preds:
        z[k][~mask] = np.nan
    mesh = z["mesh"]
    # Shared physical ranges for both sides without remapping residuals per method.
    near, far = np.nanpercentile(mesh, [0.7, 99.3]) * 0.001
    near = float(np.floor(near * 10) / 10)
    far = float(np.ceil(far * 10) / 10)
    l, t, r, b = crop(i, 23)
    cv = lambda a: web(a[t:b, l:r], lim)
    d = dict(
        i=i,
        title=nav.get(i, ""),
        near=near,
        far=far,
        ratio=round((r - l) / (b - t), 4),
        photo=cv(np.asarray(shot(i))),
        maps={},
    )
    ok = cv2.distanceTransform((mask & np.isfinite(mesh)).astype("uint8"), cv2.DIST_L2, 5) > 9
    for k in [*choose, "mesh"]:
        g = z[k]
        d["maps"][k] = [cv(rgb((g * 0.001 - near) / (far - near), depthLUT)), cv(shade(g, C[i]))]
        if k != "mesh":
            residual = np.where(ok, g - mesh, np.nan)
            d["maps"][k] += [
                cv(rgb(0.5 + residual / 300, difLUT)),
                round(float(np.nanmedian(abs(residual)))),
            ]
    return d


def build(dest, name, ids, lim, choose):
    contents = []
    for i in ids:
        contents.append(view(i, dest, lim, choose))
    template = (A / "depthboard.html").read_text()
    s = template.replace("__JSON__", json.dumps([contents, {k: names[k] for k in choose}]))
    name.write_text(s)
    print(name, name.stat().st_size)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        dest = WORK / sys.argv[1]
        if "full" in sys.argv:
            build(
                dest,
                Path("Depth.html"),
                [14, 7, 4, 0, 9, 19] + [i for i in range(25) if i not in nav],
                1050,
                preds,
            )
        else:
            build(dest, WORK / "depth-check.html", [14, 7, 4, 0, 9, 19], 640, ("pro", "multi"))
