"""Triangulated metric forecourt and analytic paving. No textures from the shoot."""

from daylight import *
from tarmac import plane_uv
from mineral import root, field, origin, L
import os


def axis(d):
    return np.unique(
        np.round(
            np.r_[
                np.linspace(-124.0, 124.0, 23),
                np.arange(-24.0, 25.0, 0.461),
                np.arange(-5.5 + d, 6.5 + d, 0.124),
                np.arange(-1.3, 1.31, 0.041),
            ],
            4,
        )
    )


def road(rig, method="concrete"):
    if method != "aggregate":
        from daylight import pavement

        return pavement(rig, method)
    xs = axis(2.0)
    ys = axis(0.0)
    x, y = np.meshgrid(xs, ys, indexing="xy")
    q = plane_uv(x, y)
    q[..., 2] *= np.clip((120.0 - np.maximum(abs(x), abs(y))) / 60.0, 0.0, 1.0)
    a = np.arange(x.size).reshape(x.shape)
    f = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], 2).reshape(-1, 4)
    o = mesh("Forecourt · camber and paving joints", q.reshape(-1, 3).tolist(), f.tolist(), rig)
    o.data.polygons.foreach_set("use_smooth", np.ones(len(f), "?"))
    m, n, link, p = shader("Weathered asphalt · crushed stone and fine aggregate")
    o.data.materials.append(m)
    p.inputs["Roughness"].default_value = float(os.getenv("PAVEROUGH", ".883"))
    p.inputs["Specular IOR Level"].default_value = float(os.getenv("PAVESPEC", ".069"))
    p.inputs["Diffuse Roughness"].default_value = float(os.getenv("PAVEDIFF", ".068"))
    p.location = (181, 124)
    n["Material Output"].location = (507, 174)
    if not (root / "height.png").is_file():
        field(3840)

    def node(key, x, y):
        t = n.new("ShaderNode" + key)
        t.location = (x, y)
        return t

    tc = node("TexCoord", -1648, 93)
    st = node("VectorMath", -1403, 203)
    st.operation = "MULTIPLY_ADD"
    link(tc.outputs["Object"], st.inputs[0])
    st.inputs[1].default_value = (1.0 / L, 1.0 / L, 0.0)
    st.inputs[2].default_value = (0.5 - origin[0] / L, 0.5 - origin[1] / L, 0.0)

    def texture(name, y):
        img = b.data.images.load(str((root / (name + ".png")).resolve()), check_existing=True)
        img.colorspace_settings.name = "Non-Color"
        t = node("TexImage", -1154, y)
        link(st.outputs[0], t.inputs[0])
        t.image = img
        t.extension = "EXTEND"
        t.interpolation = "Linear"
        return t.outputs["Color"]

    base = texture("gravel", 521)
    h = texture("height", 102)
    k = node("VectorMath", -830, 512)
    k.operation = "MULTIPLY"
    link(base, k.inputs[0])
    link(base, k.inputs[1])
    tone = node("VectorMath", -333, 527)
    tone.operation = "SCALE"
    link(k.outputs[0], tone.inputs[0])
    tone.inputs["Scale"].default_value = float(os.getenv("PAVEGAIN", "1."))
    link(tone.outputs[0], p.inputs["Base Color"])
    fine = node("TexNoise", -1148, -277)
    fine.inputs["Scale"].default_value = 327.0
    fine.inputs["Detail"].default_value = 1.76
    link(tc.outputs["Object"], fine.inputs[0])
    mix = node("MixRGB", -771, -58)
    link(h, mix.inputs[1])
    link(fine.outputs[0], mix.inputs[2])
    mix.inputs[0].default_value = 0.37
    bump = node("Bump", -369, -61)
    bump.inputs["Strength"].default_value = float(os.getenv("PAVEBUMP", ".347"))
    bump.inputs["Distance"].default_value = 0.00189
    link(mix.outputs[0], bump.inputs["Height"])
    link(bump.outputs[0], p.inputs["Normal"])
