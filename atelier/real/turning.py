"""Anisotropic radial brushing and concentric wear. Blender shading only.

A point attribute stores local radial vectors for every wheel, so the
turning axis follows steering and camber. The radius is evaluated *after*
interpolation, not barycentrically interpolated across long disc faces.
"""

from forge import *


def axes(data, label, v, shop=False, press=False):
    from alignment import pose

    side = 1 if label.endswith("RH") else -1
    rear = int(" rear " in label)
    origin, M = pose(side, rear, shop)
    import os

    if os.environ.get("SHOWROOM"):
        from dekalb import pose as turn

        origin, A = turn(side, rear)
        M = A @ np.column_stack([-side * X, Z, Y * side])
    if press:
        from press import pose as turn

        origin, A = turn(side, rear)
        M = A @ np.column_stack([-side * X, Z, Y * side])
    radial = ((v - origin) @ M) * [1, 1, 0]
    tangent = cross(Z, radial) @ M.T
    for name, w in [("Radial", radial), ("Brushing", tangent)]:
        a = data.attributes.new(name, "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", np.ascontiguousarray(w, "f").ravel())


def brushed(nt, key, rgb, rough):
    p = nt.nodes.get("Principled BSDF")
    link = nt.links.new
    iron = key == "brake"

    def add(node, x, y):
        a = nt.nodes.new("ShaderNode" + node)
        a.location = (x, y)
        return a

    def attr(name, y):
        a = add("Attribute", -1550, y)
        a.attribute_name = name
        return a.outputs["Vector"]

    def vect(kind, v, x, y):
        a = add("VectorMath", x, y)
        a.operation = kind
        link(v, a.inputs[0])
        return a.outputs["Value" if kind == "LENGTH" else "Vector"]

    def transform(v, scale, bias, x, y):
        a = add("Math", x, y)
        a.operation = "MULTIPLY_ADD"
        link(v, a.inputs[0])
        a.inputs[1].default_value = scale
        a.inputs[2].default_value = bias
        return a.outputs[0]

    v = attr("Radial", 280)
    radius = vect("LENGTH", v, -1345, 290)
    t = attr("Brushing", -340)
    tangent = vect("NORMALIZE", t, -1345, -350)
    link(tangent, p.inputs["Tangent"])
    p.inputs["Anisotropic"].default_value = 0.665 if iron else 0.389
    p.inputs["Anisotropic Rotation"].default_value = 0.25
    # Submillimetric cutter tracks sit under a weaker band of mottling.
    n = add("TexNoise", -1160, 310)
    n.noise_dimensions = "1D"
    n.inputs["Scale"].default_value = 1.06 if iron else 1.64
    n.inputs["Detail"].default_value = 2.69
    link(radius, n.inputs["W"])
    f = add("TexNoise", -1170, -37)
    f.inputs["Scale"].default_value = 1.39 if iron else 1.19
    f.inputs["Detail"].default_value = 2.26
    link(v, f.inputs["Vector"])
    r = add("MixRGB", -873, 250)
    r.inputs[0].default_value = 0.185 if iron else 0.412
    link(n.outputs["Fac"], r.inputs[1])
    link(f.outputs["Fac"], r.inputs[2])
    tex = r.outputs[0]
    # The local slope oscillates by minute amounts. The finish stays smooth
    # enough to show the broad reflected strip lights running over the alloy.
    b = add("Bump", -428, -104)
    b.inputs["Strength"].default_value = 0.372 if iron else 0.241
    b.inputs["Distance"].default_value = 0.000021 if iron else 0.000014
    link(tex, b.inputs["Height"])
    link(b.outputs[0], p.inputs["Normal"])
    color = add("MixRGB", -437, 303)
    color.inputs[1].default_value = (*[x * (0.32 if iron else 0.739) for x in rgb], 1.0)
    color.inputs[2].default_value = (*[x * (1.5 if iron else 1.27) for x in rgb], 1.0)
    link(tex, color.inputs[0])
    link(color.outputs[0], p.inputs["Base Color"])
    s = 0.324 if iron else 0.246
    link(transform(tex, s, rough - 0.5 * s, -651, 126), p.inputs["Roughness"])
