"""Measure the pearl paint with a linear set of real, energy-bounded BSDFs.
The reference images are used in the fit only, never in the shader graph.
"""

import numpy as np
import os

keys = ("enamel", "clear", "fine", "flake", "scatter", "base")
roughness = (0.0, 0.016, 0.117, 0.212, 0.341, 0.514)


def lobe(n, j, rgb, loc):
    k = n.new("ShaderNodeBsdfDiffuse" if j == 0 else "ShaderNodeBsdfAnisotropic")
    k.inputs["Color"].default_value = (*rgb, 1.0)
    k.inputs["Roughness"].default_value = roughness[j]
    k.label = keys[j].title()
    k.location = loc
    return k


def build(nt, study, substrate=None):
    n = nt.nodes
    link = nt.links.new
    out = n["Material Output"]
    if study in keys:
        j = keys.index(study)
        flat = lobe(n, j, [0.48] * 3, (-112, -507))
        # Only measure the first bounce. Secondary reflections still see red paint.
        path = n.new("ShaderNodeLightPath")
        path.location = (-460, 600)
        q = n.new("ShaderNodeMixShader")
        link(path.outputs["Is Camera Ray"], q.inputs[0])
        link(n["Principled BSDF"].outputs[0], q.inputs[1])
        link(flat.outputs[0], q.inputs[2])
        link(q.outputs[0], out.inputs[0])
        return
    from optics import WORK

    file = WORK / f"pearl-{study}.npy"
    if study == "obsidian":
        fit = np.array(
            [
                0.0031,
                0.00348,
                0.0040,
                0.018,
                0.021,
                0.025,
                0.011,
                0.014,
                0.019,
                0.005,
                0.006,
                0.007,
                0.002,
                0.002,
                0.002,
                1.514,
                1.9,
                -0.83,
            ]
        )
        if os.getenv("EBONY"):
            fit[3:6] *= float(os.getenv("FINE_FLAKE", ".043"))
            fit[6:9] *= float(os.getenv("SOFT_FLAKE", ".089"))
            fit[9:12] *= float(os.getenv("WARM_FLAKE", ".369"))
            fit[:3] *= float(os.getenv("BODY_TONE", "1.346"))
    elif file.is_file():
        fit = np.load(file)
    else:
        fit = np.load(WORK.parent / "basecoats.npz")[study]
    coat = n.new("ShaderNodeFresnel")
    coat.inputs["IOR"].default_value = float(fit[15])
    coat.location = (150, 550)
    weights = fit[:15].reshape(-1, 3)
    stack = None
    for j, rgb in enumerate(weights):
        k = lobe(n, j + (j >= 1), rgb, (-990, -272 * j))
        if not j:
            stack = k
            continue
        g = n.new("ShaderNodeAddShader")
        g.location = (-692 + (j - 1) * 169, -204 * j)
        link(stack.outputs[0], g.inputs[0])
        link(k.outputs[0], g.inputs[1])
        stack = g
    if fit[-1] < 0:
        # The tinted basecoat is observed through lacquer. The longer optical path
        # attenuates the flake response toward grazing angles, under the clear.
        weight = n.new("ShaderNodeLayerWeight")
        weight.inputs["Blend"].default_value = 0.5
        weight.location = (-740, 695)
        t = n.new("ShaderNodeMath")
        t.operation = "POWER"
        t.location = (-524, 680)
        link(weight.outputs["Facing"], t.inputs[0])
        t.inputs[1].default_value = float(fit[16])
        u = n.new("ShaderNodeMath")
        u.operation = "MULTIPLY"
        u.location = (-324, 680)
        link(t.outputs[0], u.inputs[0])
        u.inputs[1].default_value = float(-fit[-1])
        night = lobe(n, 0, [0.0, 0.0, 0.0], (-62, -660))
        fade = n.new("ShaderNodeMixShader")
        fade.location = (153, -483)
        link(u.outputs[0], fade.inputs[0])
        link(stack.outputs[0], fade.inputs[1])
        link(night.outputs[0], fade.inputs[2])
        stack = fade
    if fit[-1] > 0:
        weight = n.new("ShaderNodeLayerWeight")
        weight.inputs["Blend"].default_value = 0.5
        weight.location = (-750, 693)
        t = n.new("ShaderNodeMath")
        t.operation = "POWER"
        t.location = (-544, 723)
        link(weight.outputs["Facing"], t.inputs[0])
        t.inputs[1].default_value = 2.0
        fade = n.new("ShaderNodeMixShader")
        fade.location = (126, -490)
        k = n.new("ShaderNodeAddShader")
        k.location = (-66, -798)
        link(stack.outputs[0], k.inputs[0])
        link(stack.outputs[0], k.inputs[1])
        u = n.new("ShaderNodeMath")
        u.operation = "MULTIPLY"
        u.location = (-331, 725)
        link(t.outputs[0], u.inputs[0])
        u.inputs[1].default_value = float(fit[-1])
        link(u.outputs[0], fade.inputs[0])
        link(stack.outputs[0], fade.inputs[1])
        link(k.outputs[0], fade.inputs[2])
        stack = fade
    clear = lobe(n, 1, [1.0] * 3, (125, 31))
    measured = study.startswith(("lacquer", "ruby", "inferno"))
    if measured:
        path = WORK / ("coat-" + study + ".npy")
        p = (
            np.load(path)
            if path.exists()
            else np.load(WORK.parent / "basecoats.npz")[study + "-coat"]
        )
        # Three colorless lobes share the Fresnel energy. The first is the
        # narrow surface reflection. The wider lobes represent substrate haze.
        clear.inputs["Roughness"].default_value = float(os.getenv("MIRROR_ROUGHNESS", ".016"))
        factor = float(os.getenv("HAZE", str(p[18])))
        scatter = float(os.getenv("SCATTER", str(p[19])))
        sample = lobe(n, 2, [1.0] * 3, (-125, 416))
        a = n.new("ShaderNodeMixShader")
        a.location = (215, 246)
        a.inputs[0].default_value = factor / (1.0 - scatter)
        link(clear.outputs[0], a.inputs[1])
        link(sample.outputs[0], a.inputs[2])
        b = lobe(n, 3, [1.0] * 3, (-125, 673))
        o = n.new("ShaderNodeMixShader")
        o.location = (432, 184)
        o.inputs[0].default_value = scatter
        link(a.outputs[0], o.inputs[1])
        link(b.outputs[0], o.inputs[2])
        clear = o
    if study in ("e", "f", "g", "h", "obsidian"):
        # A very narrow glint from the surface together with a wider neutral
        # lobe from the clear base. Integrated specular energy stays constant.
        clear.inputs["Roughness"].default_value = float(os.environ.get("GLOSS", ".064"))
        if study in ("f", "g", "h", "obsidian"):
            # High-gloss automotive lacquer resolves details several metres away.
            # An optical halo is kept separate so it does not blur the true reflection.
            gloss = lobe(n, 1, [1.0] * 3, (20, 426))
            gloss.inputs["Roughness"].default_value = float(
                os.environ.get("MIRROR_ROUGHNESS", ".016")
            )
            a = n.new("ShaderNodeMixShader")
            a.location = (247, 359)
            link(clear.outputs[0], a.inputs[1])
            link(gloss.outputs[0], a.inputs[2])
            a.inputs[0].default_value = float(os.environ.get("SPECULAR_FRACTION", ".795"))
            clear = a
        broad = lobe(n, 1, [1.0] * 3, (58, -265))
        broad.inputs["Roughness"].default_value = 0.193
        fade = n.new("ShaderNodeMixShader")
        fade.location = (289, 68)
        fade.inputs[0].default_value = float(os.environ.get("SCATTER", ".096"))
        link(clear.outputs[0], fade.inputs[1])
        link(broad.outputs[0], fade.inputs[2])
        clear = fade
    extra = 1.0
    if substrate is not None:
        inner = substrate == "inset"
        rr = float(os.getenv("RECESS_BLUR", ".102") if inner else os.getenv("RESIN", ".046"))
        extra = float(
            os.getenv("RECESS_PEEL", "4.14") if inner else os.getenv("BUMP_PAINT", "1.386")
        )
        if substrate == "guard":
            rr = float(os.getenv("CHIP_GUARD", ".064"))
            extra = 1.67
        for a in list(n):
            if (
                a.bl_idname == "ShaderNodeBsdfAnisotropic"
                and a.inputs["Color"].default_value[0] > 0.85
            ):
                a.inputs["Roughness"].default_value = max(rr, a.inputs["Roughness"].default_value)
    if os.environ.get("ORANGE"):
        finish_texture(nt, float(os.environ["ORANGE"]), extra)
    if os.getenv("GRAIN_BLACK") and study == "obsidian":
        from inclusion import flakes

        stack = flakes(nt, stack, float(os.environ["GRAIN_BLACK"]))
    top = n.new("ShaderNodeMixShader")
    top.location = (479, 207)
    link(coat.outputs[0], top.inputs[0])
    link(stack.outputs[0], top.inputs[1])
    link(clear.outputs[0], top.inputs[2])
    out.location = (764, 212)
    link(top.outputs[0], out.inputs[0])
    n.remove(n["Principled BSDF"])


def finish_texture(nt, intensity=1.0, extra=1.0):
    """Mild long wave and orange peel in millimetre space. Perturb the
    transparent lacquer separately from the metallic layer underneath it."""
    n = nt.nodes
    link = nt.links.new
    tex = n.new("ShaderNodeTexCoord")
    tex.location = (-2540, -1630)

    def add(name, x, y):
        a = n.new("ShaderNode" + name)
        a.location = (x, y)
        return a

    def grain(rate, y, detail):
        a = add("TexNoise", -2321, y)
        link(tex.outputs["Object"], a.inputs[0])
        a.inputs["Scale"].default_value = rate
        a.inputs["Detail"].default_value = detail
        a.inputs["Roughness"].default_value = 0.489
        return a.outputs["Fac"]

    waves = grain(13.91, -1450, 1.71)
    peel = grain(259.3, -1750, 1.21)
    spangle = grain(2633.0, -2073, 1.4)

    def height(a, y, d, prev=None):
        bump = add("Bump", -1910, y)
        bump.inputs["Strength"].default_value = 0.53 * intensity
        bump.inputs["Distance"].default_value = d
        if "Filter Width" in bump.inputs:
            bump.inputs["Filter Width"].default_value = 0.179
        link(a, bump.inputs["Height"])
        if prev is not None:
            link(prev, bump.inputs["Normal"])
        return bump.outputs[0]

    normal = height(waves, -1390, 0.000154 * extra)
    top = height(peel, -1730, 0.0000136 * extra**0.65, normal)
    flakes = height(spangle, -2150, 0.0000214, normal)
    for a in list(n):
        if a.bl_idname == "ShaderNodeBsdfAnisotropic":
            if a.inputs["Color"].default_value[0] > 0.85:
                link(top, a.inputs["Normal"])
            else:
                link(flakes, a.inputs["Normal"])
                mix = add("VectorMath", -1331, a.location.y)
                mix.operation = "SCALE"
                mix.inputs[0].default_value = tuple(a.inputs["Color"].default_value[:3])
                variance = add("Math", -1617, -2166)
                variance.operation = "MULTIPLY_ADD"
                variance.inputs[1].default_value = 0.972 * intensity
                variance.inputs[2].default_value = 1.0 - 0.486 * intensity
                link(spangle, variance.inputs[0])
                link(variance.outputs[0], mix.inputs["Scale"])
                link(mix.outputs["Vector"], a.inputs["Color"])
