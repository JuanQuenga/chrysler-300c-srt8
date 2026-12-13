"""A procedural version of the two facades beside the photographed car, in metres.
Rib pitch, opening locations and normals are read from the measured planes. The
surrounds are bounce geometry, separate from the car and excluded from its export.
"""

from daylight import *
from math import radians, cos, sin, atan2


def materials(visible=False):
    mats = {}
    colors = {
        "siding": ("ebdfc3", 0.621),
        "lit": ("fff8e9", 0.632),
        "roof": ("735745", 0.71),
        "fold": ("aba79c", 0.84),
        "downpipe": ("624635", 0.54),
        "door": ("7b6154", 0.819),
        "frame": ("352d28", 0.32),
        "seal": ("0f1014", 0.88),
        "bay": ("dadfe3", 0.572),
        "bright": ("f5f5eb", 0.51),
        "window": ("131e32", 0.132),
        "shade": ("292536", 0.743),
        "end": ("6286a5", 0.788),
        "coal": ("292929", 0.818),
        "snow": ("feffff", 0.74),
        "green": ("1a2528", 0.75),
        "needle": ("425035", 0.83),
        "pine": ("303c34", 0.92),
        "bark": ("302923", 0.874),
        "white": ("f3f5f7", 0.483),
        "blue": ("4378a3", 0.62),
        "slate": ("1b212f", 0.294),
        "silver": ("aeb6b8", 0.273),
        "wheel": ("34353a", 0.93),
        "cloud": ("9ea7b1", 0.79),
        "steel": ("b4bac0", 0.353),
        "ink": ("19212b", 0.352),
        "umber": ("6c5548", 0.871),
        "asphalt": ("3d3a34", 0.984),
        "cold": ("89a1af", 0.75),
        "blue2": ("477b9a", 0.81),
        "ochre": ("e4ba49", 0.5),
        "rust": ("906862", 0.74),
        "glass": ("122437", 0.078),
        "lamp": ("9c1e20", 0.25),
        "twig": ("514137", 0.895),
        "pine2": ("2d4737", 0.976),
        "limb": ("544d40", 0.91),
        "leaf": ("344626", 0.797),
        "branch": ("1c332b", 0.882),
        "sand": ("b7a890", 0.78),
    }
    for k, (color, r) in colors.items():
        m, n, link, p = shader("Structure • " + k)
        rgb = (np.frombuffer(bytes.fromhex(color), dtype="uint8").astype("f") / 255.0) ** 2.2
        p.inputs["Base Color"].default_value = (*rgb, 1.0)
        p.inputs["Roughness"].default_value = r
        p.inputs["Specular IOR Level"].default_value = 0.2 if k != "window" else 0.42
        # The camera sees a neutral background around the car. Glass gets the
        # actual geometry through it and in reflections, as do all the metal surfaces.
        if not visible:
            path = n.new("ShaderNodeLightPath")
            depth = n.new("ShaderNodeMath")
            depth.operation = "LESS_THAN"
            link(path.outputs["Transparent Depth"], depth.inputs[0])
            depth.inputs[1].default_value = 0.5
            mul = n.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            link(depth.outputs[0], mul.inputs[0])
            link(path.outputs["Is Camera Ray"], mul.inputs[1])
            t = n.new("ShaderNodeBsdfTransparent")
            q = n.new("ShaderNodeMixShader")
            link(mul.outputs[0], q.inputs[0])
            link(p.outputs[0], q.inputs[1])
            link(t.outputs[0], q.inputs[2])
            link(q.outputs[0], n["Material Output"].inputs[0])
        m["show"] = visible
        mats[k] = m
    return mats


class Facade:
    def __init__(self, rig, mats, k=0, b=0, side=1):
        self.rig = rig
        self.mats = mats
        self.k = k
        self.b = b
        self.side = side
        self.geom = []
        self.cells = []
        self.ids = []

    def facet(self, key, *vertices):
        j = len(self.geom)
        self.cells.append(tuple(range(j, j + len(vertices)))[:: self.side])
        self.ids.append(key)
        self.geom.extend([(x, self.k * x + self.b - self.side * d, z) for x, d, z in vertices])

    def flat(self, x, r, z, t, d, mat):
        self.facet(mat, (x, d, z), (r, d, z), (r, d, t), (x, d, t))

    def box(self, x, r, z, t, d, e, mat):
        self.flat(x, r, z, t, d, mat)
        self.flat(r, x, z, t, e, mat)
        for y, w in [(d, e), (e, d)]:
            a = x if y == d else r
            self.facet(mat, (a, y, z), (a, y, t), (a, w, t), (a, w, z))
            h = t if y == d else z
            self.facet(mat, (x, y, h), (r, y, h), (r, w, h), (x, w, h))

    def wall(self, x, r, z, t, pitch, tone):
        self.flat(x, r, z, t, 0.0, tone)
        for x0 in np.arange(x, r, pitch):
            for a, b, depth, length, mat in [
                (0, 0.028, 0.001, 0.035, "fold"),
                (0.028, 0.071, 0.035, 0.035, "lit"),
                (0.071, 0.095, 0.035, 0.001, tone),
                (0.125, 0.136, 0.001, 0.009, "fold"),
                (0.136, 0.143, 0.009, 0.001, tone),
                (0.218, 0.226, 0.001, 0.011, "lit"),
                (0.226, 0.234, 0.011, 0.001, "fold"),
            ]:
                self.facet(
                    mat,
                    (x0 + a, depth, z),
                    (x0 + b, length, z),
                    (x0 + b, length, t),
                    (x0 + a, depth, t),
                )
        self.box(x - 0.15, r + 0.13, t - 0.07, t + 0.123, 0.127, -0.68, "roof")
        self.box(x - 0.19, r + 0.16, t + 0.055, t + 0.135, 0.294, 0.075, "downpipe")
        self.box(x - 0.24, r + 0.23, t - 0.065, t - 0.035, 0.241, -0.02, "frame")
        self.box(x, r, z, 0.087, 0.058, -0.03, "shade")
        for j in np.arange(x, r, 0.636):
            self.box(j, j + 0.105, t + 0.124, t + 0.175, 0.33, -0.08, "roof")

    def window(self, x, r, z, t):
        self.box(x - 0.05, r + 0.05, z - 0.045, t + 0.055, 0.087, -0.015, "fold")
        self.flat(x, r, z, t, 0.098, "bright")
        self.flat(x + 0.028, r - 0.028, z + 0.028, t - 0.031, 0.104, "shade")
        self.flat(x + 0.075, r - 0.076, z + 0.096, t - 0.073, 0.106, "window")
        self.box(x - 0.048, r + 0.043, z - 0.07, z + 0.022, 0.153, 0.034, "bright")
        if r - x > 1.4:
            self.box(r - 0.444, r - 0.365, z, t, 0.17, 0.075, "frame")

    def garage(self, x, r, t, hue="door"):
        self.box(x - 0.075, r + 0.075, 0.0, t + 0.145, 0.083, -0.035, "downpipe")
        self.flat(x, r, 0.0, t, 0.09, "frame")
        self.flat(x + 0.062, r - 0.062, 0.0, t - 0.036, 0.094, hue)
        for z in np.arange(0.39, t, 0.402):
            self.box(
                x + 0.055,
                r - 0.055,
                z - 0.01,
                z + 0.009,
                0.097,
                0.082,
                "fold" if hue != "door" else "downpipe",
            )
        self.box(x - 0.151, r + 0.109, t - 0.045, t + 0.086, 0.27, 0.061, "roof")

    def entry(self, x, r, t):
        self.box(x - 0.071, r + 0.08, 0.0, t + 0.081, 0.082, -0.085, "frame")
        self.flat(x, r, 0.0, t, 0.097, "siding")
        self.box(x + 0.073, x + 0.138, 0.84, 0.918, 0.146, 0.078, "frame")
        self.box(x + 0.143, x + 0.168, 0.928, 0.977, 0.157, 0.081, "downpipe")

    def make(self, name):
        o = mesh(name, self.geom, self.cells, self.rig)
        o.visible_camera = self.mats["siding"].get("show", True)
        for k in self.mats:
            o.data.materials.append(self.mats[k])
        ids = {k: i for i, k in enumerate(self.mats)}
        o.data.polygons.foreach_set("material_index", np.array([ids[k] for k in self.ids], "i"))
        return o


def buildings(rig, visible=False):
    mats = materials(visible)
    front = Facade(rig, mats, -0.1832458, 7.9648, 1)
    front.wall(-8.12, 21.94, 0.0, 3.709, 0.304, "siding")
    front.box(-8.28, -7.92, 0.0, 3.734, 0.08, -8.0, "fold")
    front.window(-0.238, 0.239, 1.035, 2.29)
    front.window(4.034, 4.527, 1.037, 2.288)
    front.window(13.02, 14.81, 1.53, 2.33)
    for x, r, h in [(-4.88, -2.31, 2.129), (10.15, 12.469, 2.117), (16.83, 19.89, 2.931)]:
        front.garage(x, r, h)
    for x in [-7.74, 4.94, 15.68, 20.93]:
        front.box(x, x + 0.177, 0.0, 3.68, 0.162, 0.058, "downpipe")
        front.box(x - 0.005, x + 0.201, 0.2, 0.294, 0.167, 0.123, "frame")
    front.entry(7.243, 8.234, 2.246)
    front.facet(
        "siding",
        (6.825, 1.15, 2.338),
        (8.838, 1.15, 2.338),
        (8.838, 0.044, 3.036),
        (6.825, 0.044, 3.036),
    )
    for j in np.arange(6.81, 8.86, 0.123):
        front.facet(
            "fold",
            (j, 1.164, 2.357),
            (j + 0.028, 1.164, 2.357),
            (j + 0.028, 0.066, 3.068),
            (j, 0.066, 3.068),
        )
    front.box(6.785, 8.88, 2.259, 2.355, 1.19, 1.091, "door")
    front.box(4.056, 4.48, 2.832, 2.94, 0.46, 0.057, "lit")
    front.box(4.056, 4.48, 2.822, 2.834, 0.47, 0.051, "shade")
    front.make("Sunlit metal building")
    back = Facade(rig, mats, 0.20783, -15.221, -1)
    back.wall(-12.53, 26.02, 0.0, 4.661, 0.299, "bay")
    for x, r, h in [
        (-3.68, 0.30, 4.14),
        (1.816, 5.15, 2.957),
        (14.95, 19.57, 2.733),
        (20.8, 24.92, 3.946),
    ]:
        back.garage(x, r, h, "bay")
    for x in [-4.07, 7.1, 24.821]:
        back.box(x, x + 0.16, 0.18, 4.86, 0.162, 0.021, "downpipe")
    back.box(-12.5, 26.0, 0.0, 0.361, 0.067, 0.049, "roof")
    back.entry(-7.95, -6.965, 2.139)
    back.entry(12.018, 13.053, 2.09)
    back.window(-5.97, -5.026, 1.31, 2.175)
    back.window(13.48, 14.23, 1.21, 2.08)
    back.make("Shaded steel bays")
    from environs import surround

    surround(rig, mats, Facade)
    return mats


def lot(sc, rig, args):
    sc.render.film_transparent = False
    import os

    solar = np.array([float(os.getenv("SUN_X", "-2.13")), float(os.getenv("SUN_Y", "-.878")), 1.0])
    solar = solar / np.linalg.norm(solar)
    sun = b.data.lights.new("Low January sunlight", "SUN")
    sun.angle = getattr(args, "solar_disk", 0.01073)
    sun.energy = args.sun
    sun.color = (1.0, 0.93, 0.845)
    ob = new("Sun at surveyed azimuth", sun, rig)
    ob.rotation_euler = (-Vector(solar)).to_track_quat("-Z", "Y").to_euler()
    sky(sc, args, solar)
    buildings(rig, args.context)
    pavement(rig, "aggregate" if args.context else "concrete")


def compensate(i):
    # One exposure shift per position, accounting for the phone's exposure
    # adaptation as it turns from the direct sun toward the shaded side.
    return (
        [
            -0.207,
            -0.3,
            -0.238,
            0.048,
            0.178,
            0.532,
            0.186,
            0.544,
            0.767,
            1.143,
            1.219,
            0.972,
            1.441,
            1.646,
            1.602,
            1.495,
            1.111,
            0.561,
            0.452,
            0.072,
            -0.131,
            0.348,
            1.348,
            1.082,
            -0.131,
        ][i]
        if 0 <= i < 25
        else {25: 1.437, 26: 0.16}.get(i, 0.0)
    )
