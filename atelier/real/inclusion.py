"""Sub-millimetre pearl and metal particles scattered through tinted basecoat.
Evaluated in object coordinates so they stay attached to the painted panels.
"""


def flakes(nt, base, strength):
    n = nt.nodes
    l = nt.links.new

    def node(kind, x, y):
        o = n.new("ShaderNode" + kind)
        o.location = (x, y)
        return o

    def bind(k, t):
        if isinstance(k, (float, int, tuple)):
            t.default_value = k
        else:
            l(k, t)

    def math(a, b, mode, x, y):
        op = node("Math", x, y)
        op.operation = mode
        bind(a, op.inputs[0])
        bind(b, op.inputs[1])
        return op.outputs[0]

    def scatter(t, y, rate):
        pts = node("TexVoronoi", -2551, y)
        l(t.outputs["Object"], pts.inputs["Vector"])
        pts.feature = "F1"
        pts.inputs["Scale"].default_value = rate
        return pts.outputs["Distance"], pts.outputs["Color"]

    t = node("TexCoord", -2789, -2349)
    light, rgb = scatter(t, -2413, 1842.0)
    dust, pigment = scatter(t, -2840, 931.0)

    def point(d, r, y):
        r1 = math(d, 1.0 / r, "MULTIPLY", -2255, y)
        r2 = math(1.0, r1, "SUBTRACT", -2032, y)
        return math(0.0, r2, "MAXIMUM", -1802, y)

    a = point(light, 0.1793, -2388)
    b = point(dust, 0.0847, -2744)
    dusting = math(a, b, "MAXIMUM", -1576, -2501)
    c = node("LightPath", -1571, -2860)
    falloff = math(c.outputs["Ray Length"], 0.91, "MULTIPLY", -1297, -2920)
    fade = math(1.0, falloff, "SUBTRACT", -1082, -2821)
    fade = math(strength, fade, "MULTIPLY", -840, -2841)
    amount = math(dusting, fade, "MULTIPLY", -667, -2683)
    amount.node.use_clamp = True
    fine = node("BsdfAnisotropic", -841, -2461)
    hue = node("MixRGB", -1286, -2441)
    hue.inputs[0].default_value = 0.453
    hue.inputs[1].default_value = (0.95, 0.938, 0.9, 1.0)
    l(rgb, hue.inputs[2])
    l(hue.outputs[0], fine.inputs["Color"])
    fine.inputs["Roughness"].default_value = 0.219
    grit = node("BsdfDiffuse", -621, -2251)
    grit.inputs["Color"].default_value = (0.711, 0.711, 0.755, 1.0)
    coat = node("MixShader", -364, -2295)
    coat.inputs[0].default_value = 0.594
    l(fine.outputs[0], coat.inputs[1])
    l(grit.outputs[0], coat.inputs[2])
    a = node("MixShader", 116, -1581)
    l(amount, a.inputs[0])
    l(base.outputs[0], a.inputs[1])
    l(coat.outputs[0], a.inputs[2])
    return a
