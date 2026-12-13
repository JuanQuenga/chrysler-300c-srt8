"""Run Apple Depth Pro independently on the actual 2010 production car.
Keep canonical inverse depth so registration does not depend on estimated focal length.
"""

import os, sys, time

os.environ["OMP_NUM_THREADS"] = os.environ.get("DEPTH_THREADS", "6")
os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
from pathlib import Path
from PIL import Image, ImageOps
import torch, numpy as np
from transformers import DepthProForDepthEstimation, AutoImageProcessor

p = Path("atelier/depth")
out = p / "pro"
out.mkdir(parents=True, exist_ok=True)
views = {
    f"{i:02d}": Path(f"refs/stock/{i:02}.jpg")
    for i in [19, 9, 4, 0, 7, 25, 26, 60, 14, 17, 11, 20, 23, 21, 22] + list(range(27))
}
torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
torch.set_num_interop_threads(1)
proc = AutoImageProcessor.from_pretrained(p / "model", use_fast=True, local_files_only=True)
model = DepthProForDepthEstimation.from_pretrained(
    p / "model", use_fov_model=False, local_files_only=True, attn_implementation="sdpa"
).eval()
print("ready", flush=True)


@torch.inference_mode()
def estimate(im):
    data = proc(images=im, return_tensors="pt")
    a = model(**data).predicted_depth
    return torch.nn.functional.interpolate(
        a[:, None], size=(im.height, im.width), mode="bilinear", align_corners=False
    )[0, 0].numpy()


def infer(n, shot):
    im = Image.open(shot).convert("RGB").resize((1440, 1080), Image.Resampling.LANCZOS)
    st = time.time()
    a = estimate(im)
    b = estimate(ImageOps.mirror(im))[:, ::-1]
    b = (b - b.mean()) * a.std() / max(b.std(), 1e-6) + a.mean()
    v = (a + b) * 0.5
    np.save(out / f"{n}.npy", v)
    np.save(out / f"{n}-spread.npy", abs(a - b) / 2)
    Image.fromarray(np.clip((v - v.min()) / np.ptp(v) * 65535, 0, 65535).astype(np.uint16)).save(
        out / f"{n}.png"
    )
    print(n, "shape", v.shape, "range", v.min(), v.max(), "time", time.time() - st, flush=True)


if __name__ == "__main__":
    for k, shot in views.items():
        if len(sys.argv) > 1 and k not in sys.argv[1:]:
            continue
        if not (out / f"{k}.png").exists():
            infer(k, shot)
