"""Photograph-aligned silver paint study of the frozen 2010 geometry in Cycles.

The reference image enters only when composing the comparison pair. The model
does not change with the camera. The steering angle is shared across the gallery.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
import shoot
from shoot import b, Matrix, Vector

BASE = Path("examples/srt8")
NAMES = ["front", "oblique", "profile", "rear", "lamp"]


def survey(file=BASE / "calibrated.json"):
    spec = json.loads(Path(file).read_text())
    g = spec["galleries"]["deck"]
    for i, name in enumerate(NAMES, 131):
        cam = g["views"][name]["camera"]
        eye = np.array(cam["eye"]) + [863.0, 0.0, 0.0]
        rot = Rotation.from_rotvec(cam["rot"]).as_matrix()
        center = np.array([719.5, 539.5]) + cam["crop"]
        shoot.C[i] = np.r_[cam["rot"], -rot @ eye, cam["focal"], cam["radial"], center]
    return g


def floor():
    b.ops.mesh.primitive_plane_add(size=420, location=(2.5, 0, -0.0006))
    o = b.context.object
    o.name = "Graphite sweep"
    m = b.data.materials.new("Graphite · satin")
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.039, 0.043, 0.048, 1.0)
    p.inputs["Roughness"].default_value = 0.515
    p.inputs["Metallic"].default_value = 0.055
    # A radial cutoff gives the studio sweep a soft horizon in any view.
    nt = m.node_tree
    pos = nt.nodes.new("ShaderNodeNewGeometry")
    d = nt.nodes.new("ShaderNodeVectorMath")
    d.operation = "DISTANCE"
    nt.links.new(pos.outputs["Position"], d.inputs[0])
    d.inputs[1].default_value = (2.5, 0, 0)
    f = nt.nodes.new("ShaderNodeMapRange")
    f.interpolation_type = "SMOOTHSTEP"
    f.inputs["From Min"].default_value = 4
    f.inputs["From Max"].default_value = 19
    f.inputs["To Min"].default_value = 1.0
    f.inputs["To Max"].default_value = 0.0
    nt.links.new(d.outputs["Value"], f.inputs["Value"])
    nt.links.new(f.outputs[0], p.inputs["Alpha"])
    o.data.materials.append(m)


def steer(angle):
    """Rotate complete wheel assemblies about their hubs. Leave the red car's ride height."""
    from alignment import setup

    for side, name in [(-1, "LH"), (1, "RH")]:
        center, frame = setup(side, 0)
        initial = np.arctan2(frame[1, 0], frame[0, 0])
        t = Matrix.Translation(Vector(center * 0.001))
        a = t @ Matrix.Rotation(np.deg2rad(angle) - initial, 4, "Z") @ t.inverted()
        for collection in b.data.collections:
            if collection.name.endswith(" front " + name):
                for part in collection.objects:
                    part.matrix_world = a @ part.matrix_world


def output(path, name, source, camera):
    raw = Image.open(path / ("raw-" + name + ".png")).convert("RGBA")
    rgb = Image.fromarray(shoot.distort_frame(np.asarray(raw), camera))
    bg = Image.new("RGB", rgb.size, (30, 33, 37))
    bg.paste(rgb, mask=rgb.getchannel("A"))
    image = Image.open(source).convert("RGB")
    # The photographic frame occupies the middle 960 rows of the 1080 calibration board.
    margin = round(bg.height / 18)
    pred = bg.crop((0, margin, bg.width, bg.height - margin)).resize(
        image.size, Image.Resampling.LANCZOS
    )
    pred.save(path / (name + ".png"))
    Image.blend(image, pred, 0.5).save(path / (name + "-overlay.png"))
    side = Image.new("RGB", (image.width * 2, image.height))
    side.paste(image)
    side.paste(pred, (image.width, 0))
    side.save(path / (name + "-pair.jpg"), quality=95, subsampling=0)


def render(args):
    g = survey()
    args.out.mkdir(parents=True, exist_ok=True)
    args.env = "loft"
    args.paint = ["c1c0ba", 0.565, 0.255, 0.935, 0.044]
    stage = shoot.setup(args)
    sc = stage[0]
    steer(g["steering"])
    floor()
    for i in args.views:
        if not 131 <= i <= 135:
            raise ValueError("Choose views 131 through 135")
        name = NAMES[i - 131]
        shoot.place(*stage, i, args)
        sc.render.filepath = str((args.out / ("raw-" + name + ".png")).resolve())
        b.ops.render.render(write_still=True)
        output(args.out, name, g["views"][name]["image"], shoot.C[i])


if __name__ == "__main__":
    if "--views" not in sys.argv:
        sys.argv.extend(["--views", "131", "132", "133", "134", "135"])
    with threadpool_limits(limits=1):
        render(shoot.options())
