"""Bundle the five redistributable comparison pairs and their credits for offline use."""

import base64
from html import escape
import json
from pathlib import Path
from io import BytesIO

from PIL import Image

BASE = Path(__file__).resolve().parents[1]
IDS = ["front", "oblique", "profile", "rear", "lamp"]
VIEWS = ["Front", "Front three-quarter", "Profile", "Rear three-quarter", "Lamp detail"]
CAPTIONS = [
    "Compare the hood break above the grille, the projector housings and the recessed lower air inlets.",
    "Follow the highlight through both door handles and down to the inward roll above the sill.",
    "The handles land close to their marks. The badge crosses the front door gap on the silver car.",
    "Trace the shoulder into the corner light and the bumper joint around the base of the lens.",
    "Three clear bands on the silver car, two on the red 2010. The trunk profile differs too. Treat this pose as approximate.",
]


def uri(data):
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def prepare():
    root = BASE / "examples/srt8"
    data = json.loads((root / "calibrated.json").read_text())
    rows = []
    for name, title, caption in zip(IDS, VIEWS, CAPTIONS, strict=True):
        photo = root / (name + ".jpg")
        render = BASE / "docs/gallery" / (name + ".jpg")
        rms = data["rms_px"]["deck/" + name]
        with Image.open(photo) as a, Image.open(render) as b:
            if a.size != b.size or a.size != (1440, 960):
                raise ValueError("Mismatched photo grid")
            thumb = BytesIO()
            b.resize((192, 128), Image.Resampling.LANCZOS).save(thumb, "JPEG", quality=83)
        rows.append(
            dict(
                title=title,
                caption=caption,
                metric=f"{rms:.2f} px fit RMS",
                a=uri(photo.read_bytes()),
                b=uri(render.read_bytes()),
                thumb=uri(thumb.getvalue()),
            )
        )
    return rows


def bundle(rows, dest, description, credit):
    source = (BASE / "studio/comparison.html").read_text()
    encoded = json.dumps(rows, separators=(",", ":")).replace("<", r"\u003c")
    html = (
        source.replace("/*DATA*/", encoded)
        .replace("{{intro}}", escape(description))
        .replace("{{credit}}", credit)
    )
    for tag, file in [("{{authors}}", "CREDITS.md"), ("{{license}}", "LICENSE")]:
        html = html.replace(tag, escape((BASE / file).read_text()))
    Path(dest).write_text(html)
    print(len(rows), "pairs in", Path(dest).name, Path(dest).stat().st_size, "bytes")


if __name__ == "__main__":
    bundle(
        prepare(),
        BASE / "Comparisons.html",
        "A second LX SRT8 of unconfirmed year compared with the 2010 geometry in silver. Both views use the same camera.",
        '<a href="https://commons.wikimedia.org/wiki/User:OWS_Photography">OWS Photography</a> · resized and masked, lamp cropped · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>',
    )
