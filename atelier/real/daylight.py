"""A daylight rig for comparison renders. Photo measurements drive sun and bounce geometry.
The sky, pavement and the surrounding reflection geometry are procedural.
"""

import numpy as np, math, bpy as b
from mathutils import Vector
from pathlib import Path
from optics import WORK


def new(name, data, folder):
    o = b.data.objects.new(name, data)
    folder.objects.link(o)
    return o


def mesh(name, pos, faces, folder):
    data = b.data.meshes.new(name)
    data.from_pydata(pos, [], faces)
    data.update()
    return new(name, data, folder)


def shader(name):
    m = b.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    return m, nt.nodes, nt.links.new, nt.nodes["Principled BSDF"]


def sky(sc, args, solar):
    nt = sc.world.node_tree
    n = nt.nodes
    link = nt.links.new
    # Create an original 32-bit environment for a clear winter afternoon. The sun is separate.
    w = 1024
    h = w // 2
    theta = math.tau * (np.arange(w) + 0.5) / w - math.pi
    alt = math.pi * ((np.arange(h) + 0.5) / h - 0.5)
    a, t = np.meshgrid(alt, theta, indexing="ij")
    # Cycles texture mapping is clockwise as seen from above
    d = np.stack((np.cos(t) * np.cos(a), -np.sin(t) * np.cos(a), np.sin(a)), axis=-1)
    dot = d @ solar
    sun = np.arccos(dot.clip(-1, 1))
    air = np.exp(-6.0 * np.maximum(np.sin(a), 0))
    ambient = np.array([0.078, 0.281, 0.791]) + air[..., None] * np.array([0.362, 0.603, 0.644])
    ambient += np.exp(-sun[..., None] * 2.65) * [0.457, 0.529, 0.239] + 0.036 / (
        (0.119 + sun[..., None]) ** 1.51
    ) * [1.0, 0.915, 0.763]
    # A distant low treeline and shaded ground
    rng = np.random.default_rng(300)
    height = (
        0.037
        + 0.012 * np.cos(19.0 * theta)
        + 0.006 * np.sin(31 * theta)
        + 0.004 * rng.normal(size=w)
    )
    distance = 1.0 / (1 + np.exp(np.clip((a - height[None]) * 215.0, -110, 110)))
    ambient = ambient * (1.0 - distance[..., None]) + distance[..., None] * (
        0.046 + (0.05 + 0.043 * rng.random(w))[:, None] + np.array([0.022, 0.017, 0.013])
    )
    ambient[a < -0.01] = [0.254, 0.242, 0.218]
    img = b.data.images.new("Winter skylight", width=w, height=h, float_buffer=True)
    img.pixels.foreach_set(np.dstack([ambient, np.ones_like(a)]).astype("f").ravel())
    img.update()
    if args.save:
        img.pack()
    tex = n["Environment Texture"]
    tex.image = img
    bg = n["Background"]
    bg.inputs["Strength"].default_value = args.gain
    if getattr(args, "context", False):
        link(tex.outputs[0], bg.inputs[0])
        return
    # Restrict the visible backdrop to a simple neutral horizon.
    col = n.new("ShaderNodeMixRGB")
    col.inputs[2].default_value = (*[v / args.gain for v in (0.596, 0.640, 0.681)], 1.0)
    path = n.new("ShaderNodeLightPath")
    link(path.outputs["Is Camera Ray"], col.inputs[0])
    link(tex.outputs["Color"], col.inputs[1])
    link(col.outputs[0], bg.inputs[0])
    path.location = (-620, 780)
    col.location = (-300, 420)


def yard(rig):
    # Inferred from the plane at the base of the garage wall in photographs 00, 04 and 07.
    # This is just off-camera bounce geometry seen in the curved paint.
    mats = {}
    for k, rgb in {
        "ecru": (0.79, 0.716, 0.584),
        "ridge": (0.37, 0.367, 0.352),
        "door": (0.303, 0.234, 0.211),
        "post": (0.093, 0.076, 0.065),
        "window": (0.022, 0.035, 0.06),
        "light": (0.765, 0.748, 0.702),
        "white": (0.81, 0.87, 0.91),
    }.items():
        m, n, link, p = shader("Lot · " + k)
        p.inputs[0].default_value = (*rgb, 1.0)
        p.inputs["Roughness"].default_value = 0.82
        mats[k] = m

    def build(name, faces, location=(0.0, 0.0, 0.0), az=0.0):
        pos = []
        cells = []
        slots = []
        for mat, verts in faces:
            slots.append(list(mats).index(mat))
            cells.append(tuple(range(len(pos), len(pos) + len(verts))))
            pos.extend(verts)
        ob = mesh(name, pos, cells, rig)
        ob.visible_camera = False
        ob.location = location
        ob.rotation_euler[2] = az
        for k in mats:
            ob.data.materials.append(mats[k])
        ob.data.polygons.foreach_set("material_index", np.array(slots, "i"))
        return ob

    wall = []

    def board(x, x1, lo, hi, z, k):
        wall.append((k, [(x, z, lo), (x1, z, lo), (x1, z, hi), (x, z, hi)]))

    board(-21, 23.0, 0.0, 3.78, 0.17, "ecru")
    for x in np.arange(-21.0, 23.0, 0.306):
        for a, c, s, t, k in [
            (0, 0.032, 0.17, 0.114, "ridge"),
            (0.032, 0.073, 0.114, 0.114, "ecru"),
            (0.073, 0.110, 0.114, 0.17, "light"),
        ]:
            wall.append((k, [(x + a, s, 0), (x + c, t, 0), (x + c, t, 3.78), (x + a, s, 3.78)]))
    for x, x1 in [(-15.5, -12.0), (-10.0, -7.0), (-5.5, -2.78), (10.9, 14.2), (15.0, 18.7)]:
        board(x - 0.12, x1 + 0.12, 0.0, 2.55, 0.08, "post")
        board(x, x1, 0.0, 2.21, 0.04, "door")
    for x in (-0.37, 4.23, 7.64):
        base = 1.0 if x < 6 else 0.0
        end = x + 0.54 if x < 6 else x + 1.2
        board(x - 0.045, end + 0.045, base, 2.34, 0.01, "light")
        board(x, end, base + 0.03, 2.3, 0.0, "window" if x < 6 else "ecru")
    board(-21.0, 23.0, 3.68, 3.84, 0.0, "door")
    build("Corrugated bounce wall", wall, (0.0, 8.58, 0.0), -0.126)
    wall = []
    board(-17, 19, 0.0, 3.47, 0.15, "ridge")
    for x in np.arange(-15.0, 18.0, 0.44):
        board(x, x + 0.029, 0.07, 3.4, 0.08, "post")
    for x in np.arange(-13.0, 17.0, 4.23):
        board(x, x + 2.7, 0.0, 2.4, 0.03, "light")
        board(x + 3.0, x + 3.61, 0.89, 2.32, 0.03, "window")
    build("Covered bays", wall, (0.0, -16.84, 0.0), math.pi + 0.16)
    wall = []
    board(-13.0, 13.0, 0.0, 0.58, 0.0, "white")
    build("Snow bank", wall, (19.0, 0.0, 0.0), -math.pi / 2)


def pavement(rig, method="concrete"):
    ob = mesh(
        "Paving",
        [
            (-120.0, -120.0, -0.0006),
            (120.0, -120.0, -0.0006),
            (120.0, 120.0, -0.0006),
            (-120.0, 120.0, -0.0006),
        ],
        [(0, 1, 2, 3)],
        rig,
    )
    m, n, link, p = shader("Paving")
    ob.data.materials.append(m)
    p.inputs["Roughness"].default_value = 0.815
    p.inputs["Specular IOR Level"].default_value = 0.27
    tex = n.new("ShaderNodeTexCoord")
    tex.location = (-1240, 0)
    p.inputs["Base Color"].default_value = (0.246, 0.229, 0.214, 1)
    if method == "aggregate":
        from environs import aggregate

        aggregate(n, link, p, tex)
        return
    if method == "concrete":

        def noise(scale, detail, x, y):
            t = n.new("ShaderNodeTexNoise")
            link(tex.outputs["Object"], t.inputs["Vector"])
            t.location = (x, y)
            t.inputs["Scale"].default_value = scale
            t.inputs["Detail"].default_value = detail
            t.inputs["Roughness"].default_value = 0.718
            return t.outputs[0]

        a = noise(1.65, 5.0, -970, 450)
        d = noise(125.0, 1.5, -970, 110)
        mix = n.new("ShaderNodeMixRGB")
        link(a, mix.inputs[1])
        link(d, mix.inputs[2])
        mix.inputs[0].default_value = 0.43
        mix.location = (-738, 320)
        out = n.new("ShaderNodeMapRange")
        link(mix.outputs[0], out.inputs[0])
        out.location = (-551, 344)
        out.inputs[1].default_value = 0.28
        out.inputs[2].default_value = 0.72
        tone = n.new("ShaderNodeMixRGB")
        tone.inputs[1].default_value = (0.097, 0.090, 0.085, 1)
        tone.inputs[2].default_value = (0.443, 0.419, 0.396, 1)
        link(out.outputs[0], tone.inputs[0])
        link(tone.outputs[0], p.inputs["Base Color"])
        tone.location = (-369, 365)
        s = n.new("ShaderNodeBump")
        s.inputs["Strength"].default_value = 0.14
        s.inputs["Distance"].default_value = 0.00051
        s.location = (-531, 38)
        link(d, s.inputs["Height"])
        link(s.outputs[0], p.inputs["Normal"])
    # Rolling the pavement softly into the neutral horizon keeps all matte and camera frames comparable.
    g = n.new("ShaderNodeVectorMath")
    g.operation = "DISTANCE"
    link(tex.outputs["Object"], g.inputs[0])
    g.inputs[1].default_value = (2.5, 0.0, 0.0)
    path = n.new("ShaderNodeLightPath")
    value = n.new("ShaderNodeMapRange")
    value.interpolation_type = "SMOOTHERSTEP"
    g.location = (-882, -710)
    path.location = (-846, -950)
    value.location = (-655, -715)
    link(g.outputs[1], value.inputs[0])
    value.inputs[1].default_value = 3.1
    value.inputs[2].default_value = 10.6
    mul = n.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.location = (-405, -575)
    link(value.outputs[0], mul.inputs[0])
    link(path.outputs["Is Camera Ray"], mul.inputs[1])
    flat = n.new("ShaderNodeEmission")
    flat.location = (-145, -620)
    flat.inputs[0].default_value = (0.596, 0.64, 0.681, 1.0)
    mx = n.new("ShaderNodeMixShader")
    mx.location = (340, 0)
    link(p.outputs[0], mx.inputs[1])
    link(flat.outputs[0], mx.inputs[2])
    link(mul.outputs[0], mx.inputs[0])
    link(mx.outputs[0], n["Material Output"].inputs[0])
    n["Material Output"].location = (600, 0)


def day(sc, rig, args):
    sc.render.film_transparent = False
    solar = np.array([-2.01, -0.794, 1.0])
    solar /= np.linalg.norm(solar)
    sun = b.data.lights.new("Afternoon", "SUN")
    sun.angle = 0.0185
    sun.energy = args.sun
    sun.color = (1.0, 0.885, 0.753)
    ob = new("Direct sunlight", sun, rig)
    ob.rotation_euler = (-Vector(solar)).to_track_quat("-Z", "Y").to_euler()
    sky(sc, args, solar)
    yard(rig)
    pavement(rig)
