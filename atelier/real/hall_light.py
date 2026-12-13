"""The long banks of windows visible in the DeKalb survey. Geometry,
luminous glazing and much broader area sources for the indirect light."""

from showroom import world, strip, paint, pi, cos, sin, b
import numpy as np, os


def glazed(s, rig, mats):
    def scalar(key, v):
        return float(os.getenv(key, str(v)))

    for k, rgb, w in [
        ("clerestory", "f8fbff", scalar("FAR_LIGHT", 8.95)),
        ("daylight", "fffcf6", scalar("END_LIGHT", 31.9)),
        ("doorshine", "fdfefc", scalar("DOOR_LIGHT", 1.56)),
    ]:
        a = paint("Natural light · " + k, "d5d2d1", 0.15, 0.23)
        p = a.node_tree.nodes["Principled BSDF"]
        p.inputs["Emission Color"].default_value = (
            *(np.frombuffer(bytes.fromhex(rgb), dtype="uint8") / 255.0) ** 1.92,
            1.0,
        )
        p.inputs["Emission Strength"].default_value = w
        a.cycles.emission_sampling = "NONE"
        mats[k] = a

    def indirect(op, aim, dims, power, tint):
        lamp = strip(
            rig, "Diffuse skylight", world(op), world(aim), dims, power * scalar("FILL", 1.0), tint
        )
        lamp.visible_glossy = False
        if hasattr(lamp.data, "specular_factor"):
            lamp.data.specular_factor = 0.0

    cool = (0.894, 0.957, 1.0)
    warm = (1.0, 0.925, 0.836)
    for i in range(8):
        l = -16.821 + 4.047 * i
        s.box(l, l + 0.137, 0.0, 3.858, -20.86, -20.375, "charcoal")
        for j in range(4):
            x = l + 0.137 + j * 0.947
            for t, z in [(0.68, 1.768), (1.802, 2.991)]:
                s.box(x, x + 0.912, t, z, -20.863, -20.8, "clerestory")
        s.box(l, l + 4.0, 0.59, 0.66, -20.86, -20.631, "white")
        if i % 2 == 0:
            indirect(
                (l + 3.417, -20.41, 1.85), (l + 3.417, -5.41, 1.1), (7.951, 2.658), 661.0, cool
            )
    # West side of the workshop. A band of daylight at the end of the rows
    # is seen obliquely by the headlamp reflector in the first camera.
    for k in range(4):
        y0 = -7.7 + 3.052 * k
        l = y0 + 0.112
        s.box(-16.933, -16.857, 0.0, 3.902, y0, y0 + 0.108, "grey")
        for j in range(3):
            a = l + j * 0.957
            for h, z in [(0.226, 1.59), (1.638, 2.949)]:
                s.box(
                    -16.95,
                    -16.89,
                    h,
                    z,
                    a,
                    a + 0.907,
                    "daylight" if k in (1, 2, 3) else "clerestory",
                )
    for y in [-5.5, 0.88]:
        indirect((-16.48, y, 1.569), (-1.6, y, 1.0), (6.1, 3.01), scalar("WEST", 748.0), cool)
    # High doors behind the collection along the opposite wall.
    for y in [-11.12, -3.77, 0.121, 3.812]:
        s.box(15.989, 16.15, 0.0, 2.302, y - 1.777, y + 1.799, "grey")
        for z in [0.006, 1.93]:
            s.box(
                15.974,
                16.041,
                z,
                z + 1.94,
                y - 1.636,
                y + 1.654,
                "white" if z < 1.0 else "doorshine",
            )
        s.box(15.922, 16.053, 1.871, 2.022, y - 1.79, y + 1.807, "cement")
    for y in [-19.1, -9.0, -3.6, 3.41]:
        s.beam((-16.669, y, 3.391), (16.0, y, 3.391), 0.056, "oxpipe")
    for x in [-3.075, 4.41, 11.908]:
        for y in [-14.339, -6.416]:
            s.box(x - 0.077, x + 0.084, 0.0, 3.869, y - 0.083, y + 0.079, "white")
            s.box(x - 0.085, x + 0.091, 0.043, 1.409, y - 0.089, y + 0.086, "yellow")
    for j in range(6):
        x = -11.65 + j * 4.862
        s.box(x - 1.56, x + 1.56, 3.328, 3.491, -15.682, -15.51, "grey")
        s.box(x - 1.453, x + 1.453, 3.299, 3.352, -15.659, -15.523, "hot")
    # Stronger illumination in the two broad aisles on either side of the car.
    for y in [-3.94, 1.74]:
        indirect((1.0, y, 3.15), (1.4, y * 0.2, 0.5), (8.557, 1.758), scalar("AISLE", 333.0), warm)
    # Small shop windows set into the modelled facade.
    for x in [-2.605, 0.283]:
        for j in range(3):
            r = x + 0.094 + j * 0.243
            s.box(r, r + 0.206, 1.285, 1.481, 4.797, 4.808, "silver")
            s.box(r, r + 0.206, 1.504, 1.719, 4.797, 4.808, "grey")
            s.box(r, r + 0.206, 1.743, 1.939, 4.797, 4.808, "silver")
