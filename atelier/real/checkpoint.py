"""Reproduce the 25-view contour test without the original photographs."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from quick import C, Tracer, quickscene
from review import score, contour


def run(model, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = model if model.endswith(".glb") else quickscene(model, True)
    tracer = Tracer(src, shade=False)
    rows = {}
    for i in range(25):
        target = Path("examples/walkaround") / f"{i:02}.png"
        with Image.open(target) as im:
            ref = np.array(im.convert("L")) >= 128
        hit = np.isfinite(tracer.trace(C[i])).astype("uint8")
        curves, _ = cv2.findContours(hit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        actual = cv2.drawContours(np.zeros_like(hit), curves, -1, 1, -1) > 0
        scores = score(actual, ref)
        rows[i] = scores
        im = np.full((*hit.shape, 3), [15, 21, 24], np.uint8)
        im[actual & ref] = [65, 80, 85]
        im[contour(ref) & contour(actual)] = [238, 237, 223]
        im[actual & ~ref] = [66, 233, 211]
        im[ref & ~actual] = [255, 159, 62]
        Image.fromarray(im).save(out / f"{i:02}.png")
        print(f"{i:02}", scores)
    stats = {k: float(np.median([s[k] for s in rows.values()])) for k in ("iou", "median", "p90")}
    print("Median across 25 cameras", stats)
    (out / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(*sys.argv[1:])
