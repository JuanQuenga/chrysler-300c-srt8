"""Cycles studio and photo-camera renderer. No photo is used by the materials."""

import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
from quick import *
from optics import A, WORK
from pathlib import Path
import bpy as b
from mathutils import Matrix, Vector
import argparse, math, time
from PIL import Image
from math import atan2
from functools import lru_cache


def options():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out", type=Path)
    p.add_argument("--views", nargs="+", type=int, default=[0, 7, 19, 4, 9])
    p.add_argument("--env", default="factory_yard")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--size", type=int, default=1440)
    p.add_argument("--threads", type=int, default=13)
    p.add_argument("--exp", type=float, default=0.25)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--az", type=float, default=-1.7)
    p.add_argument("--transform", default="Khronos PBR Neutral")
    p.add_argument("--cards", type=float, default=1.0)
    p.add_argument("--black", action="store_true")
    p.add_argument("--garage", action="store_true")
    p.add_argument("--day", action="store_true")
    p.add_argument("--press", action="store_true")
    p.add_argument("--dekalb", action="store_true")
    p.add_argument("--lot", action="store_true")
    p.add_argument("--context", action="store_true")
    p.add_argument("--solar-disk", type=float, default=0.01073)
    p.add_argument("--sun", type=float, default=8.45)
    p.add_argument("--clay", action="store_true")
    p.add_argument("--save", type=Path)
    p.add_argument("--fixed", action="store_true")
    p.add_argument(
        "--paint",
        nargs=5,
        metavar=("sRGB", "METAL", "ROUGH", "COAT", "COAT_R"),
        help="global finish study",
    )
    p.add_argument("--qual", type=int, default=1)
    p.add_argument("--clip", nargs=4, type=int)
    p.add_argument("--focus", action="store_true")
    p.add_argument("--noref", action="store_true")
    p.add_argument("--linear", action="store_true")
    p.add_argument("--adaptive", type=float, default=0.027)
    p.add_argument("--minimum", type=int, default=0)
    p.add_argument("--no-denoise", action="store_true")
    return p.parse_args()


def obj(name, data, collection=None):
    ob = b.data.objects.new(name, data)
    (collection or b.context.scene.collection).objects.link(ob)
    return ob


def plug(node, label, value):
    if label in node.inputs:
        node.inputs[label].default_value = value


def thin(nt, key, rgb, ior, rough):
    n = nt.nodes
    link = nt.links.new
    out = n.get("Material Output")
    tint = {
        "enamelGlaze": (0.998, 0.998, 0.998),
        "imprint": (0.966, 0.786, 0.721),
        "bulbGlass": (0.866, 0.851, 0.821),
        "xenon": (0.739, 0.838, 0.933),
        "shutter": (0.96, 0.981, 0.996),
        "glass": (0.645, 0.809, 0.811),
        "rglass": (0.516, 0.716, 0.724),
        "sun": (0.132, 0.18, 0.211),
        "markerCover": (0.993, 0.824, 0.054),
        "fogGlass": (0.981, 0.979, 0.982),
        "lens": (0.914, 0.961, 0.978),
        "hid": (0.48, 0.65, 0.82),
        "film": (0.986, 0.049, 0.064),
    }[key]
    if os.environ.get("SOLAR_PANE") and key in ("glass", "rglass"):
        ior = float(os.getenv("SOLAR_PANE"))
        # Slight green bias of the solar-control laminate under daylight.
        tint = (
            tuple(map(float, os.environ.get("DOME_TINT", ".612 .783 .687").split()))
            if key == "glass"
            else tuple(map(float, os.getenv("DOME_REAR", ".473 .660 .574").split()))
        )
    if os.environ.get("SHOWROOM") and key == "rglass":
        tint = (0.224, 0.29, 0.29)
    trans = n.new("ShaderNodeBsdfTransparent")
    trans.inputs[0].default_value = (*tint, 1.0)
    refl = n.new("ShaderNodeBsdfAnisotropic")
    refl.inputs["Color"].default_value = (0.98, 0.99, 1.0, 1.0)
    refl.inputs["Roughness"].default_value = rough * (
        float(os.getenv("GLAZE", ".51")) if key in ("glass", "rglass") else 0.89
    )
    # Each transparent part is a single, two-sided sheet. Cycles inverts the supplied
    # IOR at back faces. Cancel that inversion for a ray entering the laminate in either
    # direction, so the far-side window never becomes a false internal mirror.
    fres = n.new("ShaderNodeFresnel")
    geom = n.new("ShaderNodeNewGeometry")
    geom.location = (-672, 349)
    val = n.new("ShaderNodeMath")
    val.operation = "MULTIPLY_ADD"
    val.location = (-377, 310)
    link(geom.outputs["Backfacing"], val.inputs[0])
    val.inputs[1].default_value = 1.0 / ior - ior
    val.inputs[2].default_value = ior
    link(val.outputs[0], fres.inputs[0])
    reflect = fres.outputs[0]
    if key in ("glass", "rglass", "lens", "fogGlass"):
        # The far surface contributes a second reflection, attenuated on both
        # traversals of the sheet. Include multiple bounces inside the laminate.
        def combine(kind, a, c, y):
            v = n.new("ShaderNodeMath")
            v.operation = kind
            v.location = (-344, y)
            for k, t in enumerate((a, c)):
                if isinstance(t, float):
                    v.inputs[k].default_value = t
                else:
                    link(t, v.inputs[k])
            return v.outputs[0]

        back = np.mean(tint) ** 2
        x = combine("SUBTRACT", 1.0, reflect, 700)
        through = combine("MULTIPLY", reflect, float(back), 860)
        den = combine("SUBTRACT", 1.0, combine("MULTIPLY", reflect, through, 1020), 1180)
        extra = combine(
            "MULTIPLY", combine("MULTIPLY", x, x, 1340), combine("DIVIDE", through, den, 1500), 1660
        )
        reflect = combine("ADD", reflect, extra, 1820)
    mx = n.new("ShaderNodeMixShader")
    link(trans.outputs[0], mx.inputs[1])
    link(refl.outputs[0], mx.inputs[2])
    link(reflect, mx.inputs[0])
    if key == "fogGlass" or (key in ("glass", "rglass") and os.getenv("PANE_DUST")):
        sc = n.new("ShaderNodeBsdfDiffuse")
        sc.location = (142, -314)
        sc.inputs[0].default_value = (0.901, 0.939, 0.965, 1.0)
        haze = n.new("ShaderNodeMixShader")
        haze.location = (372, -160)
        haze.inputs[0].default_value = (
            float(os.getenv("H10_VEIL", ".159"))
            if key == "fogGlass"
            else float(os.getenv("PANE_DUST"))
        )
        link(mx.outputs[0], haze.inputs[1])
        link(sc.outputs[0], haze.inputs[2])
        link(haze.outputs[0], out.inputs[0])
    else:
        link(mx.outputs[0], out.inputs[0])
    if n.get("Principled BSDF"):
        n.remove(n.get("Principled BSDF"))
    for node, x, y in [
        (out, 475, 0),
        (mx, 218, 0),
        (trans, -70, 0),
        (refl, -70, -150),
        (fres, -70, 165),
    ]:
        node.location = x, y


def cover(nt, key):
    # Two surfaces enclosing the 2.2 mm cover. A shallow scattered component
    # represents light passing through the injection molded outer hardcoat.
    n = nt.nodes
    link = nt.links.new
    out = n["Material Output"]
    n.remove(n["Principled BSDF"])
    g = n.new("ShaderNodeBsdfGlass")
    g.inputs["Color"].default_value = (0.997, 0.999, 0.999, 1.0)
    loss = float(os.getenv("COVER_TRANSMIT", "1."))
    mist = float(os.getenv("COVER_SOFT", "1."))
    g.inputs["Roughness"].default_value = (0.016 if key == "headLens" else 0.024) * mist
    if os.getenv("COVER_TRANSMIT"):
        age = float(os.getenv("OXIDATION", "1."))
        g.inputs["Color"].default_value = (
            (0.997 + 0.002 * age) * loss,
            (0.999 - 0.008 * age) * loss,
            (0.999 - 0.029 * age) * loss,
            1.0,
        )
    g.inputs["IOR"].default_value = 1.548
    g.location = (-382, 124)
    if key == "headBack":
        link(g.outputs[0], out.inputs[0])
        return
    d = n.new("ShaderNodeBsdfDiffuse")
    d.location = (-380, -80)
    d.inputs["Color"].default_value = (0.888, 0.913, 0.944, 1.0)
    d.inputs["Roughness"].default_value = 0.6
    t = n.new("ShaderNodeMixShader")
    t.location = (-66, 100)
    t.inputs[0].default_value = float(os.environ.get("DIFFUSION", ".032"))
    link(g.outputs[0], t.inputs[1])
    link(d.outputs[0], t.inputs[2])
    link(t.outputs[0], out.inputs[0])


def acrylic(nt, key):
    n = nt.nodes
    link = nt.links.new
    out = n["Material Output"]
    n.remove(n["Principled BSDF"])
    g = n.new("ShaderNodeBsdfGlass")
    if key == "tailRed":
        g.inputs["Color"].default_value = (0.869, 0.045, 0.036, 1.0)
    elif key == "tailLiner":
        g.inputs["Color"].default_value = (0.956, 0.953, 0.964, 1.0)
    else:
        g.inputs["Color"].default_value = (0.966, 0.979, 0.988, 1.0)
    g.inputs["Roughness"].default_value = 0.024 if key == "tailLiner" else 0.018
    g.inputs["IOR"].default_value = 1.493
    g.location = (-420, 100)
    if key != "tailRed":
        if key == "tailColorless" and os.getenv("ACRYL_FOG"):
            d = n.new("ShaderNodeBsdfDiffuse")
            d.location = (-340, -186)
            d.inputs[0].default_value = (0.816, 0.902, 0.956, 1.0)
            m = n.new("ShaderNodeMixShader")
            m.location = (-57, 147)
            m.inputs[0].default_value = float(os.getenv("ACRYL_FOG"))
            link(g.outputs[0], m.inputs[1])
            link(d.outputs[0], m.inputs[2])
            link(m.outputs[0], out.inputs[0])
        else:
            link(g.outputs[0], out.inputs[0])
        return
    # The outside of the red cover also has an undyed specular highlight.
    v = n.new("ShaderNodeFresnel")
    v.inputs[0].default_value = float(os.getenv("COVER_REFL", "1.493"))
    v.location = (-561, 379)
    # Keep white surface reflections spectrally separate from transmission.
    refr = n.new("ShaderNodeBsdfRefraction")
    refr.inputs["Color"].default_value = (
        float(os.getenv("ABS_RED", ".86")),
        float(os.getenv("TRANS", ".144")),
        float(os.getenv("BLUEABS", ".034")),
        1.0,
    )
    refr.inputs["Roughness"].default_value = 0.011
    refr.inputs["IOR"].default_value = 1.493
    refr.location = (-368, 67)
    refl = n.new("ShaderNodeBsdfAnisotropic")
    refl.inputs["Roughness"].default_value = 0.023
    refl.inputs["Color"].default_value = (0.967, 0.98, 0.986, 1.0)
    refl.location = (-342, -177)
    mx = n.new("ShaderNodeMixShader")
    mx.location = (26, 168)
    link(v.outputs[0], mx.inputs[0])
    link(refr.outputs[0], mx.inputs[1])
    link(refl.outputs[0], mx.inputs[2])
    veil = n.new("ShaderNodeBsdfDiffuse")
    veil.location = (41, -139)
    veil.inputs[0].default_value = (
        *tuple(map(float, os.getenv("RUBY_TINT", ".79 .012 .014").split())),
        1.0,
    )
    glaze = n.new("ShaderNodeMixShader")
    glaze.location = (254, 168)
    glaze.inputs[0].default_value = float(os.getenv("COVER_VEIL", ".023"))
    link(mx.outputs[0], glaze.inputs[1])
    link(veil.outputs[0], glaze.inputs[2])
    link(glaze.outputs[0], out.inputs[0])
    n.remove(g)


def material(key, clay=False, substrate=None):
    f = library[key]
    m = b.data.materials.new(f.name)
    m.use_nodes = True
    nt = m.node_tree
    n = nt.nodes
    p = n.get("Principled BSDF")
    rgb = f.rgb
    spec = 0.5
    if key in ("tailRed", "tailLiner", "tailColorless"):
        acrylic(nt, key)
        m.diffuse_color = (*rgb, f.alpha)
        return m
    if key == "xenon" and os.getenv("PROJECTION"):
        out = nt.nodes["Material Output"]
        nt.nodes.remove(p)
        k = n.new("ShaderNodeBsdfGlass")
        k.inputs["Color"].default_value = (0.891, 0.921, 0.973, 1.0)
        k.inputs["Roughness"].default_value = float(os.getenv("XENON_BLUR", ".0167"))
        if os.environ.get("XENON_BLUR"):
            k.inputs["Color"].default_value = (0.966, 0.961, 0.945, 1.0)
        k.inputs["IOR"].default_value = 1.535
        nt.links.new(k.outputs[0], out.inputs[0])
        m.diffuse_color = (*rgb, f.alpha)
        return m
    if key in ("headLens", "headBack"):
        cover(nt, key)
        m.diffuse_color = (*rgb, f.alpha)
        return m
    if f.alpha < 1:
        thin(nt, key, rgb, f.ior, f.rough)
        m.diffuse_color = (*rgb, f.alpha)
        return m
    metal, rough, coat, coatR = f.metal, f.rough, f.coat, f.coatRough
    if key == "red":
        spec = 0.27
    if os.getenv("PROJECTION"):
        if key == "projectorShade":
            rgb = (0.024, 0.029, 0.035)
            metal = 0.78
            rough = 0.121
            coat = 0.19
        if key == "projectorPool":
            rgb = (0.102, 0.121, 0.136)
            metal = 0.87
            rough = 0.094
            coat = 0.164
        if key in ("upperChamber", "outerChamber", "brightFlats", "opticalChassis"):
            rough = 0.043
            metal = 0.999
            coat = 0.009
            rgb = (0.942, 0.502, 0.228) if key == "upperChamber" else (0.948, 0.959, 0.97)
        if key in ("relay", "reflector"):
            rough = 0.046
            metal = 0.993
            rgb = (0.864, 0.884, 0.913)
        if key == "flute":
            metal = 0.978
            rough = 0.054
        if key == "lensEdge":
            rgb = (0.171, 0.167, 0.17)
            metal = 0.961
            rough = 0.069
    # Internal reflector surfaces are vacuum plated in the physical render.
    # The portable model stores their filtered appearance for raster viewers.
    if os.getenv("SILVERING") and key in (
        "upperChamber",
        "outerChamber",
        "brightFlats",
        "reflector",
        "opticalChassis",
        "relay",
    ):
        metal = float(os.environ["SILVERING"])
        if key == "upperChamber":
            metal = min(0.985, metal + 0.032)
        if key in ("relay", "reflector"):
            rough = max(0.039, rough * 0.743)
    if os.getenv("REFLECTOR_CAST") and key in (
        "upperChamber",
        "outerChamber",
        "brightFlats",
        "reflector",
        "opticalChassis",
        "relay",
    ):
        gain = float(os.getenv("REFLECTOR_CAST"))
        tone = float(os.getenv("OXIDATION", "1."))
        rgb = (
            rgb[0] * gain,
            rgb[1] * gain * (1.0 - 0.033 * tone),
            rgb[2] * gain * (1.0 - 0.069 * tone),
        )
        rough *= float(os.getenv("CAST_FROST", "1."))
        if key == "brightFlats":
            metal = min(1.0, float(os.getenv("FACET_COAT", str(metal))))
        if key == "upperChamber":
            rgb = (0.842, 0.331, 0.053)
            metal = 0.997
    if key in ("blackwire", "weave", "cooler", "condenser", "radiant"):
        from weavespec import plate

        rgb, metal, rough, coat, coatR = plate(key, rgb, metal, rough, coat, coatR)
    if key in ("gilt", "pebbled", "bronze") and not clay:
        pch = float(os.getenv("ELECTRUM", ".105"))
        silver = np.array([0.947, 0.94, 0.881])
        weight = {"gilt": 1.0, "pebbled": 0.722, "bronze": 0.466}[key]
        rgb = (1.0 - pch) * np.asarray(rgb) + pch * silver * weight
        metal = float(os.getenv("SEAL_METAL", ".797"))
        rough = float(os.getenv("SEAL_MIST", ".176"))
    if (
        key
        in (
            "sideEdge",
            "amberPrism",
            "sideBulb",
            "orange",
            "amber",
            "beamEdge",
            "fogRibs",
            "reflectorFoil",
        )
        and not clay
    ):
        from signalglass import adjust

        rgb, metal, rough, coat, coatR = adjust(key, p, rgb, metal, rough, coat, coatR)
    if key == "prismLedge":
        rgb = (0.551, 0.567, 0.581)
        metal = 0.942
        rough = 0.131
        coat = 0.24
        coatR = 0.038
    if key == "projectorShade" and os.environ.get("SHIELD"):
        value = float(os.environ["SHIELD"])
        rgb = (value * 0.814, value * 0.911, value * 1.169)
        metal = 0.61
        rough = 0.188
        coat = 0.147
        if os.getenv("XENON_BLUR"):
            rgb = (value * 0.998, value * 0.961, value * 0.976)
            metal = 0.466
            rough = 0.247
            coat = 0.061
    if os.getenv("PLATED") and key in ("rubyFoil", "hotFoil", "stopCavity"):
        rgb = {
            "rubyFoil": (0.908, 0.843, 0.73),
            "hotFoil": (0.96, 0.824, 0.671),
            "stopCavity": (0.852, 0.738, 0.653),
        }[key]
        metal = 0.993
        rough = 0.044
        coat = 0.077
        coatR = 0.025
    if os.getenv("PLATED") and key == "rubyEdge":
        rgb = (0.927, 0.088, 0.034)
        metal = 0.64
        rough = 0.041
        coat = 0.44
        coatR = 0.032
    if os.getenv("TIRE_UP") and key in ("tire", "tread", "flutes", "tireletter"):
        rgb = tuple(q * float(os.environ["TIRE_UP"]) for q in rgb)
    if key in ("rubyFoil", "stopCavity") and not os.getenv("PLATED"):
        k = 0.652 if key == "rubyFoil" else 0.421
        rgb = (k, 0.411 * k, 0.317 * k)
        metal = 0.99
        rough = 0.039
        coat = 0.0
    if key == "sleeve":
        rgb = (0.847, 0.807, 0.764)
        metal = 0.999
        rough = 0.041
        coat = 0.0
    if os.getenv("RUBY_METAL") and key in (
        "sleeve",
        "rubyFoil",
        "stopCavity",
        "rubyEdge",
        "reflectorCase",
        "sidePrism",
        "rearPrism",
    ):
        strength = float(os.getenv("RUBY_METAL"))
        rgb = (min(1.0, rgb[0] * strength), rgb[1] * 0.663, min(1.0, rgb[2] * 1.23))
        if key in ("rubyFoil", "stopCavity"):
            rough = 0.105
            metal = 0.927
        if key == "sleeve":
            rough = 0.094
            metal = 0.911
    if key == "lipSilver":
        rgb = (0.979, 0.952, 0.893)
        metal = 0.999
        rough = 0.047
        coat = 0.0
    if key in ("ruby", "lightred", "wine", "rubyEdge"):
        plug(p, "Emission Color", (*rgb, 1.0))
        plug(
            p,
            "Emission Strength",
            (
                0.119
                if key == "ruby"
                else (0.198 if key == "lightred" else (0.115 if key == "rubyEdge" else 0.036))
            ),
        )
    if key in ("sidePrism", "rearPrism", "hotFoil"):
        plug(p, "Emission Color", (*rgb, 1.0))
        plug(
            p, "Emission Strength", {"sidePrism": 0.215, "rearPrism": 0.091, "hotFoil": 0.118}[key]
        )
    if key in ("tire", "tread", "tireletter"):
        spec = 0.405
    if key in ("matte", "liner"):
        spec = 0.23
    if key in ("suede", "seat", "headliner"):
        spec = 0.17
    if key in ("glass", "lens"):
        spec = 0.54
    if clay and key not in (
        "glass",
        "rglass",
        "gap",
        "matte",
        "liner",
        "seal",
        "frit",
        "black",
        "tire",
        "tread",
        "trim",
        "lens",
        "film",
    ):
        rgb = (0.404, 0.415, 0.435)
        metal = 0.07
        rough = 0.344
        coat = 0.16
        coatR = 0.22
    for k, v in [
        ("Base Color", (*rgb, 1.0)),
        ("Metallic", metal),
        ("Roughness", rough),
        ("Coat Weight", coat),
        ("Coat Roughness", coatR),
        ("IOR", f.ior),
        ("Specular IOR Level", spec),
    ]:
        plug(p, k, v)
    m.diffuse_color = (*rgb, 1.0)
    m.roughness = rough
    m.metallic = metal
    if key == "red" and not clay and os.environ.get("PEARL"):
        from pearl import build

        build(nt, os.environ["PEARL"], substrate)
    if key in ("brake", "alloy") and not clay:
        from turning import brushed

        brushed(nt, key, rgb, rough)
    if key in ("tire", "tread", "leather", "dash", "seat", "tireletter", "liner") and not clay:
        tex = n.new("ShaderNodeTexCoord")
        noise = n.new("ShaderNodeTexNoise")
        bump = n.new("ShaderNodeBump")
        tex.location = (-950, 120)
        noise.location = (-730, 210)
        bump.location = (-470, 20)
        noise.inputs["Scale"].default_value = 1250.0 if key != "liner" else 390.0
        noise.inputs["Detail"].default_value = 2.2
        bump.inputs["Strength"].default_value = 0.33
        bump.inputs["Distance"].default_value = 0.00015
        nt.links.new(tex.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs[0], bump.inputs["Height"])
        nt.links.new(bump.outputs[0], p.inputs["Normal"])
    return m


def scene_objects(sc, model, clay=False, shop=False, press=False):
    root = b.data.collections.new("2010 Chrysler 300C SRT8")
    sc.collection.children.link(root)
    mats = {}
    cols = {}
    for label, key, v, faces, normal in model.merged(triangles=False):
        substrate = None
        if key == "red" and os.getenv("RESIN"):
            if label == "Plate recess":
                substrate = "inset"
            elif label.startswith("Rocker cladding") and os.getenv("CHIP_GUARD"):
                substrate = "guard"
            elif label in ("Rear bumper", "Bumper", "Front bumper") or label.startswith(
                ("Rear fascia", "Front fascia", "Front air dam", "Front valance", "Rear valance")
            ):
                substrate = "cover"
        k0 = (key, substrate)
        if k0 not in mats:
            mats[k0] = material(key, clay, substrate)
        if label not in cols:
            cols[label] = b.data.collections.new(label)
            root.children.link(cols[label])
        name = label + " · " + library[key].name
        data = b.data.meshes.new(name)
        data.vertices.add(len(v))
        data.vertices.foreach_set("co", (v * 0.001).ravel())
        data.loops.add(faces.size)
        data.loops.foreach_set("vertex_index", faces.ravel())
        data.polygons.add(len(faces))
        data.polygons.foreach_set(
            "loop_start", np.arange(0, faces.size, faces.shape[1], dtype=np.int32)
        )
        data.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
        data.update(calc_edges=True)
        data.normals_split_custom_set_from_vertices(normal.tolist())
        if key in ("brake", "alloy"):
            import turning

            turning.axes(data, label, v, shop, press)
        o = obj(name, data, cols[label])
        o.data.materials.append(mats[k0])
        o["finish_id"] = key
        if key in (
            "enamelGlaze",
            "imprint",
            "tailRed",
            "tailLiner",
            "tailColorless",
            "headLens",
            "headBack",
            "bulbGlass",
            "shutter",
            "xenon",
            "markerCover",
            "fogGlass",
            "lens",
            "film",
            "glass",
            "rglass",
            "hid",
            "sun",
        ):
            o.visible_shadow = bool(os.getenv("SOLAR_SHADOW")) and key in ("glass", "rglass", "sun")
    return root


def environment(sc, args):
    sc.world = b.data.worlds.new("Surround")
    sc.world.use_nodes = True
    nt = sc.world.node_tree
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = args.gain
    envi = nt.nodes.new("ShaderNodeTexEnvironment")
    img = b.data.images.load(str((A / "env" / (args.env + ".hdr")).resolve()))
    envi.image = img
    if args.save:
        img.pack()
    tex = nt.nodes.new("ShaderNodeTexCoord")
    orientation = nt.nodes.new("ShaderNodeMapping")
    nt.links.new(tex.outputs["Generated"], orientation.inputs["Vector"])
    nt.links.new(orientation.outputs["Vector"], envi.inputs["Vector"])
    nt.links.new(envi.outputs["Color"], bg.inputs[0])
    tex.location = (-1110, 230)
    orientation.location = (-890, 210)
    envi.location = (-610, 250)
    return orientation


def setup(args):
    if not os.getenv("LEGACY"):
        os.environ.setdefault("PROJECTION", "1")
        if args.lot:
            import sunlot

            sunlot.setup()
    b.ops.wm.read_factory_settings(use_empty=True)
    sc = b.context.scene
    sc.render.engine = "CYCLES"
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.length_unit = "MILLIMETERS"
    sc.render.resolution_x = args.size
    sc.render.resolution_y = round(args.size * 0.75)
    sc.render.resolution_percentage = 100
    r = sc.render
    r.film_transparent = True
    r.use_persistent_data = True
    r.threads_mode = "FIXED"
    r.threads = args.threads
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    if args.linear:
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "16"
        r.image_settings.exr_codec = "ZIP"
    r.filter_size = 1.1
    cy = sc.cycles
    cy.samples = args.samples
    cy.use_denoising = not args.no_denoise
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = max(0.001, args.adaptive)
    cy.adaptive_min_samples = args.minimum
    cy.use_adaptive_sampling = args.adaptive > 0
    cy.max_bounces = 12
    cy.glossy_bounces = 9
    cy.diffuse_bounces = 2
    cy.transparent_max_bounces = 14
    cy.transmission_bounces = 8
    cy.blur_glossy = float(os.getenv("FILTER_GLOSSY", ".065"))
    cy.sample_clamp_indirect = float(os.getenv("CLAMP_INDIRECT", "28"))
    cy.use_caustics_reflective = False
    cy.use_caustics_refractive = False
    vs = sc.view_settings
    vs.view_transform = args.transform
    vs.exposure = args.exp
    vs.gamma = args.gamma
    if args.transform == "AgX":
        vs.look = "AgX - Medium High Contrast"
    rig = b.data.collections.new("Illumination")
    sc.collection.children.link(rig)
    if args.press:
        from press import colors

        colors()
    if args.dekalb:
        from dekalb import colors

        colors()
        os.environ["SHOWROOM"] = "1"
        os.environ.setdefault("SCATTER", ".084")
        os.environ.setdefault("SPECULAR_FRACTION", ".902")
        os.environ.setdefault("MIRROR_ROUGHNESS", ".012")
        os.environ["PEARL"] = "obsidian"
    if args.lot:
        os.environ.setdefault("PEARL", "f")
        os.environ.setdefault("METAL", "a")
        os.environ.setdefault("FILM", "day6")
        if os.environ.get("METAL"):
            from finishes import outdoors

            outdoors(os.environ["METAL"])
    if args.paint:
        from finishes import mat

        mat("red", "Pearl trial", args.paint[0], *map(float, args.paint[1:]))
        rgb = bytes.fromhex(args.paint[0])
        for key, n, r in [("return", "Edge coat", 0.71), ("shade", "Recess coat", 0.43)]:
            mat(key, n, bytes([round(x * r) for x in rgb]).hex(), 0.384, 0.274, 0.45, 0.132)
        mat("gap", "Joint compound", "0d0c10", 0.11, 0.475)
    root = scene_objects(sc, read_model(args.src), args.clay, args.garage, args.press)
    orientation = environment(sc, args)
    if args.garage:
        from workshop import workshop

        workshop(sc, rig, args)
    elif args.dekalb:
        from showroom import stage

        stage(sc, rig, args)
    elif args.press:
        from court import court

        court(sc, rig, args)
    elif args.lot:
        from yard import lot

        lot(sc, rig, args)
    elif args.day:
        from daylight import day

        day(sc, rig, args)
    lights = []
    for label, where, w, h, power in [
        ("Left ceiling strip", (2.7, 4.7, 5.85), 5.6, 1.38, 490),
        ("Right kicker", (-2.25, -3.1, 3.67), 5.6, 0.88, 330),
        ("Edge highlight", (-4.4, 2.78, 2.68), 3.7, 1.65, 218),
        ("Camera fill", (5.8, -1.95, 3.1), 4.85, 2.65, 195),
    ]:
        light = b.data.lights.new(label, "AREA")
        light.shape = "RECTANGLE"
        light.size = w
        light.size_y = h
        light.energy = power * args.cards
        lights.append((obj(label, light, rig), where))
    cam = b.data.cameras.new("Calibrated perspective")
    cam.type = "PERSP"
    cam.sensor_width = 36
    cam.clip_start = 0.006
    cam.clip_end = 140
    handle = obj("Render camera", cam, rig)
    sc.camera = handle
    return sc, orientation, lights, handle


def camera_data(c, cam):
    x, y, z = position(c)
    cam.location = Vector((x * 0.001, y * 0.001, z * 0.001))
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = Matrix(
        (rotation(c) * np.array([1, -1, -1])[:, None]).T.tolist()
    ).to_quaternion()
    cam.data.lens = c[6] * 36 / 1440
    cam.data.shift_x = (719.5 - c[9]) / 1440
    cam.data.shift_y = (c[10] - 539.5) / 1440
    cam["focal_pixels"] = c[6]
    cam["lens_k1"] = c[7]
    cam["lens_k2"] = c[8]


def place(sc, room, lights, cam, i, args):
    c = C[i]
    x, y, z = position(c)
    a = atan2(y, x - 2500.0) if not args.fixed else 0.0
    room.inputs["Rotation"].default_value[2] = (
        0.0 if args.day or args.lot or args.press else args.az - a
    )
    if args.dekalb:
        from showroom import settings

        sc.view_settings.exposure = args.exp + settings(i)
    if args.lot:
        from yard import compensate

        sc.view_settings.exposure = args.exp + compensate(i)
    for light, p in lights:
        u, v, w = p
        light.location = Vector((2.5 + u * cos(a) - v * sin(a), u * sin(a) + v * cos(a), w))
        light.rotation_euler = (
            (Vector((2.5, 0, 0.73)) - light.location).to_track_quat("-Z", "Y").to_euler()
        )
    camera_data(c, cam)
    if args.dekalb and os.getenv("GALLERY"):
        # Actual sensor and aperture. The 24 mm eq. is a 9.4 mm lens.
        dof = cam.data.dof
        dof.use_dof = i <= 96
        dof.aperture_fstop = 1.8 * cam.data.lens / 9.4
        dof.focus_distance = {
            90: 3.42,
            91: 3.556,
            92: 2.16,
            93: 2.32,
            94: 0.146,
            95: 1.343,
            96: 1.553,
        }.get(i, 2.9)
    if os.getenv("CAMERA_PROP"):
        from operator_rig import operator

        operator(c, sc, i)
    r = sc.render
    box = args.clip
    if args.focus and i < 25:
        box = crop(i, 65)
    r.use_border = box is not None
    if box is not None:
        x0, y0, x1, y1 = box
        r.border_min_x = max(0, (x0 - 15) / 1440)
        r.border_max_x = min(1, (x1 + 15) / 1440)
        r.border_min_y = max(0.0, 1 - (y1 + 15) / 1080)
        r.border_max_y = min(1.0, 1 - (y0 - 15) / 1080)
        r.use_crop_to_border = False


def distort_frame(frame, c):
    h, w = frame.shape[:2]
    y, x = np.mgrid[:h, :w].astype("f")
    p = np.stack([(x + 0.5) * 1440 / w - 0.5, (y + 0.5) * 1080 / h - 0.5], -1)
    q = rays(c, p) @ rotation(c).T
    ref = (q[..., :2] * c[6] + c[9:11] + 0.5) * [w / 1440, h / 1080] - 0.5
    return cv2.remap(
        frame,
        ref.astype("f"),
        None,
        interpolation=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )


def develop(path, out, c, black=False):
    image = Image.open(path).convert("RGBA")
    data = distort_frame(np.asarray(image), c)
    im = Image.fromarray(data)
    bg = Image.new("RGB", image.size, (10, 11, 13) if black else (232, 234, 236))
    bg.paste(im, mask=im.getchannel("A"))
    bg.save(out)


def run(args):
    a = time.time()
    args.out.mkdir(exist_ok=True, parents=True)
    stage = setup(args)
    sc = stage[0]
    print("SETUP", time.time() - a, flush=True)
    stage_ray = None
    if args.dekalb and args.linear and os.getenv("ANALYTIC_STRIPS"):
        from strips import stage_from_scene, integrate

        stage_ray = stage_from_scene(args)
    for i in args.views:
        if args.linear and os.environ.get("PEARL_RESUME") and (args.out / f"{i:02}.png").exists():
            try:
                with Image.open(args.out / f"{i:02}.png") as old:
                    old.verify()
                continue
            except Exception:
                pass
        place(*stage, i, args)
        if args.save:
            save_file(args, stage)
            return
        start = time.time()
        path = args.out / (f"raw-{i:02}" + (".exr" if args.linear else ".png"))
        sc.render.filepath = str(path.resolve())
        b.ops.render.render(write_still=True)
        if args.linear:
            import film

            if stage_ray is not None:
                integrate(stage_ray, args, i, path)
            if args.lot and os.environ.get("SUBPIXELS"):
                from supersample import highres

                highres(sc, args, i, path)
            film.process(
                path,
                args.out / f"{i:02}.png",
                C[i],
                sc.view_settings.exposure,
                "black"
                if args.dekalb
                else "garage"
                if args.garage
                else "press"
                if args.press
                else "lot"
                if args.lot
                else "studio",
                i,
            )
        else:
            develop(path, args.out / f"{i:02}.png", C[i], args.black)
        print("SHOT", i, round(time.time() - start, 2), "seconds", flush=True)


def save_file(args, stage):
    b.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()), compress=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(options())
