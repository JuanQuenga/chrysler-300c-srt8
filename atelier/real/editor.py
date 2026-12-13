"""Create the editable red studio scene and optional Cycles cover image.

The silver photos are visible in camera view as viewport-only background
overlays. Blender renders the model and the lighting rig alone.
"""

import os
from pathlib import Path
import sys

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

import shoot
from photodeck import NAMES, floor, survey
from shoot import b, Vector, Matrix


def rectified(frame, cam):
    # Blender's pinhole camera does not have the survey lens distortion.
    # Resample the plate once, so the comparison is meaningful in the viewport.
    y, x = np.indices((1080, 1440), dtype=np.float32)
    u = (x - cam[9]) / cam[6]
    v = (y - cam[10]) / cam[6]
    radius = u * u + v * v
    k = 1 + radius * (cam[7] + cam[8] * radius)
    pixels = np.stack([cam[9] + cam[6] * u * k, cam[10] + cam[6] * v * k - 60], -1)
    return cv2.remap(frame, pixels.astype("f"), None, cv2.INTER_LANCZOS4)


def cameras(stage, out):
    sc, _, _, hero = stage
    group = b.data.collections.new("Survey · select a camera for its overlay")
    sc.collection.children.link(group)
    g = survey()
    for i, key in enumerate(NAMES, 131):
        label = "Silver LX · " + key
        data = b.data.cameras.new(label)
        data.clip_start = 0.006
        data.sensor_width = 36
        data.display_size = 0.28
        obj = shoot.obj(label, data, group)
        shoot.camera_data(shoot.C[i], obj)
        v = g["views"][key]
        path = out / (key + "-rectified.png")
        frame = cv2.imread(v["image"])
        cv2.imwrite(str(path), rectified(frame, shoot.C[i]))
        photo = b.data.images.load(str(path.resolve()))
        photo.pack()
        data.show_background_images = True
        overlay = data.background_images.new()
        overlay.image = photo
        overlay.alpha = 0.46
        overlay.display_depth = "FRONT"
        overlay.frame_method = "FIT"
        obj["image_credit"] = "OWS Photography · CC BY 4.0 · See READ ME"
    hero.name = "Studio · primary"
    sc.camera = hero
    hero.data.display_size = 0.35
    return hero


def pack(args, stage):
    sc = stage[0]
    camera = cameras(stage, args.out)
    for img in b.data.images:
        if img.packed_file:
            rel = "//packed/" + Path(img.filepath).name
            for f in img.packed_files:
                f.filepath = rel
            img.filepath_raw = rel
    sc.render.filepath = "//renders/300C-"
    sc.render.use_persistent_data = False
    sc.render.threads_mode = "AUTO"
    sc["title"] = "2010 Chrysler 300C SRT8 · Round 9 · Juan Quenga"
    sc["license"] = "CC BY 4.0"
    sc.render.resolution_x = 1920
    sc.render.resolution_y = 1440
    t = b.data.texts.new("READ ME")
    t.write("""2010 Chrysler 300C SRT8   /   Work in progress   /   Juan Quenga
https://github.com/JuanQuenga/chrysler-300c-srt8

The model and original rig use CC BY 4.0. See the credits below.
All units are displayed in millimeters. X rearward from the nose, Y right, Z up.
The front axle is at X = 863 mm. Named collections contain editable meshes.
Shared finishes are identified on the objects by finish_id. The car is in
the red subject's parked pose. The studio view renders the red car.

To inspect an additional camera, select it under Survey, then use Ctrl+Numpad 0.
The silver car is a different specimen with different steering and trim.
Its pictures are rectified overlays at 46% opacity for camera view only.
Keep a 4:3 render frame. The central 3:2 is the comparison area.
The lens close-up is approximate. See examples/srt8 for the fit residuals.

""")
    t.write(Path("CREDITS.md").read_text())
    b.ops.object.select_all(action="DESELECT")
    b.context.view_layer.objects.active = camera
    for screen in b.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                s = area.spaces.active
                s.overlay.show_overlays = False
                s.shading.color_type = "MATERIAL"
                s.shading.light = "STUDIO"
                s.shading.show_cavity = True
                s.region_3d.view_location = (2.42, 0, 0.725)
                s.region_3d.view_distance = 6.0
                s.region_3d.view_rotation = camera.rotation_quaternion
                s.region_3d.view_perspective = "CAMERA"
                s.region_3d.view_camera_zoom = 8.0
    b.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()), compress=True)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    args.env = "loft"
    shoot.C[180] = shoot.camera([-4880, -6920, 1750], [2220, 0, 708], 2490.0)
    stage = shoot.setup(args)
    floor()
    sc = stage[0]
    for i in args.views:
        shoot.place(*stage, i, args)
        if args.save:
            pack(args, stage)
            return
        sc.render.filepath = str((args.out / f"raw-{i}.png").resolve())
        b.ops.render.render(write_still=True)
        shoot.develop(sc.render.filepath, args.out / f"{i}.png", shoot.C[i], black=True)


if __name__ == "__main__":
    if "--views" not in sys.argv:
        sys.argv.extend(["--views", "180"])
    with threadpool_limits(limits=1):
        run(shoot.options())
