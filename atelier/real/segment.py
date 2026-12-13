import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["U2NET_HOME"] = os.path.abspath("atelier/real/model")
from rembg import new_session
from pathlib import Path
from PIL import Image
import numpy as np

folder = Path("atelier/real/work/masks")
folder.mkdir(exist_ok=True)
model = new_session("isnet-general-use", providers=["CPUExecutionProvider"])
from board import shot

for i in (
    [4, 9, 19, 0, 7, 24] + list(range(25)) + list(range(71, 77)) + [90, 91, 92, 93, 95, 96, 97, 98]
):
    p = folder / f"{i:02d}.png"
    if p.exists():
        continue
    im = shot(i)
    pred = model.predict(im)[0]
    pred.save(p)
    print(i, flush=True)
