"""An open concrete apron under cloud, for checking the second series.
Nothing in this lighting set comes from image pixels. Canopy and sky are
generated as functions of solid angle. Fence, trunks and ground are meshes.
"""

from daylight import new, mesh, shader, pavement
from mathutils import Vector
from math import pi
import numpy as np, bpy as b, cv2


def clouds(sc, args):
    w = 4096
    h = w // 2
    rng = np.random.default_rng(3057)
    x = (np.arange(w, dtype="f") + 0.5) * 2 * pi / w - pi
    z = ((np.arange(h, dtype="f") + 0.5) / h - 0.5) * pi
    theta, elev = np.meshgrid(x, z)
    p = np.stack(
        (np.cos(theta) * np.cos(elev), -np.sin(theta) * np.cos(elev), np.sin(elev)), axis=-1
    )

    def noise(nx, ny):
        a = rng.standard_normal((ny, nx)).astype("f")
        return cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)

    c = np.maximum(p[..., 2], 0)
    haze = (
        noise(8, 25) * 0.44
        + noise(19, 50) * 0.26
        + noise(35, 82) * 0.145
        + noise(74, 156) * 0.083
        + noise(162, 264) * 0.054
        + noise(329, 501) * 0.031
    )
    base = 0.941 + 0.062 * c + 0.225 * haze + 0.079 * np.cos(theta - 0.3)
    cloud = np.maximum(0.35, base[..., None]) * np.array([1.0, 1.013, 1.068], "f")
    sun = np.array([0.381, -0.28, 0.882], "f")
    sun /= np.linalg.norm(sun)
    dot = np.maximum(0.0, p @ sun)
    cloud += 2.39 * (dot**8)[..., None] * np.array([1.0, 1.015, 0.973], "f")
    cloud += 0.455 * (np.maximum(0.0, p @ np.array([-0.26, 0.66, 0.705], "f")) ** 11)[..., None]
    # A distant treeline from a CC0 natural-light environment. Reproject at a
    # longer apparent distance and fill the zenith with the cloud dome.
    from optics import A

    path = A / "env/greenwich_park_03.hdr"
    if path.exists():
        hdr = cv2.imread(str(path), -1)[:, :, ::-1]
        mask = np.flatnonzero((z > -0.055) & (z < 0.204))
        u = 0.473 + 0.246 * (1.0 + np.sin(8.62 * theta[mask] + 1.1))
        v = 0.499 - (elev[mask] - 0.005) * 3.22 / pi
        band = cv2.remap(
            hdr,
            np.stack((u * hdr.shape[1], v * hdr.shape[0]), -1).astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        lum = band.mean(-1)
        foliage = np.minimum(1.0, np.maximum(0.0, (0.361 - lum) / 0.222))
        k1 = np.minimum(1.0, np.maximum(0.0, (0.19 - elev[mask]) / 0.036))
        k2 = np.minimum(1.0, np.maximum(0.0, (0.179 - elev[mask]) / 0.089))
        k = foliage * k1
        foreground = band * [1.60, 1.79, 1.13] + [0.015, 0.019, 0.015]
        skylight = cloud[mask] * (
            1.0 + (lum - 0.645).clip(-0.44, 0.39)[..., None] * k2[..., None] * 0.362
        )
        cloud[mask] = skylight * (1.0 - k[..., None]) + foreground * k[..., None]
    cloud[elev < -0.055] = [0.43, 0.399, 0.37]
    img = b.data.images.new("Open shade", width=w, height=h, float_buffer=True)
    img.pixels.foreach_set(np.dstack([cloud, np.ones_like(c)]).astype("f").ravel())
    img.update()
    if args.save:
        img.pack()
    nt = sc.world.node_tree
    nt.nodes["Environment Texture"].image = img
    nt.nodes["Background"].inputs["Strength"].default_value = args.gain


def paving(rig):
    pavement(rig)
    p = b.data.objects["Paving"]
    m = p.data.materials[0]
    n = m.node_tree.nodes
    for a in n:
        if a.bl_idname == "ShaderNodeMixRGB" and a.inputs[0].is_linked:
            a.inputs[1].default_value = (0.295, 0.288, 0.273, 1.0)
            a.inputs[2].default_value = (0.532, 0.516, 0.49, 1.0)
        if a.bl_idname == "ShaderNodeMapRange" and a.inputs[2].default_value > 2.0:
            a.inputs[1].default_value = 200.0
            a.inputs[2].default_value = 500.0
    p.scale = (0.414, 0.414, 1.0)


def field(rig, args):
    # Slightly uneven crowns, no billboard trees. Geometry is distant enough
    # that each angular leaf cluster occupies roughly two pixels.
    rng = np.random.default_rng(673000)
    palette = {
        "stem": (0.041, 0.037, 0.025),
        "canopy": (0.049, 0.063, 0.029),
        "olive": (0.064, 0.089, 0.027),
        "broad": (0.077, 0.112, 0.032),
        "young": (0.136, 0.165, 0.056),
        "sap": (0.093, 0.124, 0.044),
        "shade": (0.031, 0.044, 0.022),
        "fence": (0.036, 0.036, 0.031),
        "field": (0.101, 0.121, 0.05),
        "panel": (0.16, 0.096, 0.055),
        "plinth": (0.43, 0.388, 0.305),
        "tile": (0.177, 0.065, 0.049),
        "glazing": (0.034, 0.047, 0.051),
        "cement": (0.55, 0.503, 0.444),
        "tarmac": (0.123, 0.116, 0.108),
    }
    keys = list(palette)
    mats = []
    for k, rgb in palette.items():
        mat, n, link, p = shader("Court · " + k)
        p.inputs[0].default_value = (*rgb, 1.0)
        p.inputs["Roughness"].default_value = 0.96
        p.inputs["Specular IOR Level"].default_value = 0.15
        mats.append(mat)

    def create(name, v, f, mi):
        ob = mesh(name, v.tolist(), f.tolist(), rig)
        for k in mats:
            ob.data.materials.append(k)
        ob.data.polygons.foreach_set("material_index", mi.astype("i"))
        ob.visible_camera = args.context
        return ob

    pos = []
    faces = []
    mi = []

    def poly(col, v):
        faces.append(tuple(range(len(pos), len(pos) + len(v))))
        pos.extend(v)
        mi.append(keys.index(col))

    def block(k, base, side, across, height):
        base = np.array(base)
        side = np.array(side)
        across = np.array(across)
        p = np.stack([base, base + side, base + side + across, base + across])
        h = np.array([0, 0, height])
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            poly(k, [a, b, b + h, a + h])
        poly(k, p + h)

    def stem(k, c, r, h):
        block(k, c - [r, r, 0], [2 * r, 0, 0], [0, 2 * r, 0], h)

    def ring(ang, r, z):
        return np.array([2.5 + np.cos(ang) * r, np.sin(ang) * r, z])

    root = []
    for left, right in [(-51, 51), (51, -51)]:
        side = np.sign(left)
        for a in range(-51, 51, 3):
            for v, q in [([left, a, 0.013], [0.0, 3.0, 0.0]), ([a, left, 0.013], [3.0, 0.0, 0.0])]:
                p = np.array(v)
                stem("fence", p, 0.033, 1.94)
                for h in [0.18, 1.8]:
                    block("fence", p + [0, 0, h], q, [-q[1] * 0.009, q[0] * 0.009, 0], 0.048)
                for h in np.arange(0.13, 3.0, 0.164):
                    stem("fence", p + np.array(q) * h / 3.0, 0.0115, 1.73)
    for j in range(128):
        a = j * 2 * pi / 128.0
        b1 = a + 2 * pi / 128.0
        poly(
            "field",
            [
                ring(a, 49.2, 0.012),
                ring(a, 100.0, 0.012),
                ring(b1, 100.0, 0.012),
                ring(b1, 49.2, 0.012),
            ],
        )
        first = ring(a, 49.2, 0.012)
        last = ring(b1, 49.2, 0.012)
        block("cement", first, last - first, ring(a, 49.5, 0.012) - first, 0.118)
    # Boundary poles stay at the edge of the small park. Mesh, no backplate.
    for a in np.arange(0.42, 6.1, 0.771):
        k = ring(a, 80.0, 0.01)
        stem("fence", k, 0.076, 8.31)
        block("glazing", k + [-0.46, -0.223, 8.31], [0.924, 0, 0], [0, 0.443, 0], 0.14)
    create("Park boundary", np.asarray(pos), np.asarray(faces), np.asarray(mi))


def court(sc, rig, args):
    sc.render.film_transparent = False
    clouds(sc, args)
    paving(rig)
    field(rig, args)
