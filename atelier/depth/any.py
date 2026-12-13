"""Independent full-frame and reversed inference of the real 2010 car."""

import numpy as np, onnxruntime as rt
from PIL import Image, ImageOps
from pathlib import Path

out = Path("atelier/depth/any")
out.mkdir(parents=True, exist_ok=True)
opts = rt.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1
s = rt.InferenceSession("rebuild/depth.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
shots = {
    f"{i:02}": f"refs/stock/{i:02}.jpg" for i in [19, 9, 4, 0, 7, 25, 26, 60] + list(range(27))
}
for k, src in shots.items():
    if (out / (k + ".npy")).exists():
        continue
    im = Image.open(src).convert("RGB")
    w, h = im.size
    size = tuple(14 * max(18, round(60 * n / max(w, h))) for n in im.size)

    def predict(im):
        x = (
            ((np.array(im.resize(size)) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
            .transpose(2, 0, 1)[None]
            .astype("float32")
        )
        y = s.run(None, {s.get_inputs()[0].name: x})[0].squeeze()
        return np.array(Image.fromarray(y).resize((1440, 1080)))

    a = predict(im)
    b = predict(ImageOps.mirror(im))[:, ::-1]
    b = (b - b.mean()) * a.std() / b.std() + a.mean()
    d = (a + b) / 2
    np.save(out / (k + ".npy"), d)
    np.save(out / (k + "-spread.npy"), abs(a - b) / 2)
    Image.fromarray((65535 * (d - d.min()) / np.ptp(d)).clip(0, 65535).astype("uint16")).save(
        out / (k + "-depth.png")
    )
    print(k, size, flush=True)
