"""Illumination for the two workshop close-ups, independent of the outside orbit.

The diamond-plate lift, hoist, walls, luminaires and shop shelving are separate
geometry, never part of the vehicle mesh. The dimensions of the unseen building
are estimates. Z zero is the ground plane of the wheels in the outdoor set.
"""

from yard import *


def strip(rig, name, where, target, size, power, color=(1.0, 0.945, 0.871)):
    light = b.data.lights.new(name, "AREA")
    light.shape = "RECTANGLE"
    light.size, light.size_y = size
    light.energy = power
    light.color = color
    ob = new(name, light, rig)
    ob.location = where
    ob.rotation_euler = (Vector(target) - Vector(where)).to_track_quat("-Z", "Y").to_euler()
    return ob


def paint(name, rgb, metal, rough):
    m, n, link, p = shader(name)
    c = (np.frombuffer(bytes.fromhex(rgb), dtype="uint8").astype("f") / 255.0) ** 2.17
    p.inputs["Base Color"].default_value = (*c, 1.0)
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    return m


def workshop(sc, rig, args):
    sc.render.film_transparent = False
    # Diffuse bounce in a two-bay workshop. The openings beyond the lift are
    # intentionally large to let the broad source outside the bay enter.
    nt = sc.world.node_tree
    bg = nt.nodes["Background"]
    nt.links.remove(bg.inputs[0].links[0])
    bg.inputs[0].default_value = (1.0, 0.922, 0.868, 1.0)
    bg.inputs[1].default_value = args.gain
    mats = materials(True)
    for name, color, metal, r in [
        ("platform", "a7262e", 0.29, 0.43),
        ("worn", "8c4036", 0.45, 0.405),
        ("gold", "edbf30", 0.21, 0.228),
        ("plaster", "ece4bb", 0.0, 0.73),
        ("tool", "7791ad", 0.345, 0.21),
        ("rack", "cc4245", 0.39, 0.34),
        ("brick", "c9ab8c", 0.008, 0.732),
        ("light", "eeeeeb", 0.377, 0.43),
        ("flat", "565359", 0.22, 0.536),
        ("cable", "282427", 0.19, 0.62),
        ("trolley", "625e56", 0.54, 0.35),
    ]:
        mats[name] = paint("Shop " + name, color, metal, r)
    # At this height the tread that projects below its loaded radius is
    # covered by the surface on the hoist.
    a = Facade(rig, mats, side=-1)
    # x-forward profile, d = minus world y
    for s in [1, -1]:

        def fill(x1, x2, d1, d2, z1, z2, hue):
            a.box(x1, x2, z1, z2, d1 * s, d2 * s, hue)

        fill(0.207, 4.994, 0.528, 1.053, -0.129, -0.0005, "platform")
        fill(0.21, 4.99, 0.536, 0.548, -0.08, 0.021, "platform")
        fill(0.212, 4.99, 1.047, 1.053, -0.082, -0.047, "rack")
        fill(0.15, 0.204, 0.524, 1.07, -0.09, 0.137, "gold")
        for x in [0.194, 4.981]:
            fill(x - 0.084, x + 0.096, 1.147, 1.347, -1.377, 1.26, "gold")
            fill(x - 0.083, x + 0.083, 0.08, 1.148, -0.2, -0.052, "platform")
            fill(x - 0.09, x + 0.098, 1.136, 1.36, -0.23, -0.026, "platform")
            for z in np.arange(-1.18, 1.15, 0.095):
                fill(x + 0.095, x + 0.097, 1.163, 1.312, z, z + 0.032, "rack")
    # Small raised lozenges. The unseen deck across the car remains simple.
    random = np.random.default_rng(308)
    for center in [0.863, 3.911]:
        for x in np.arange(center - 0.62, center + 0.62, 0.042):
            for j, y in enumerate(np.arange(0.616, 1.054, 0.022)):
                angle = (-1.0) ** j

                def p(u, v, h=0.0):
                    return (
                        x + (0.021 if j % 2 else 0.0) + 0.707 * (u + angle * v),
                        y + 0.707 * (u * angle - v),
                        -0.0005 + h,
                    )

                q = [
                    p(0.016, 0.0),
                    p(0.007, 0.0026),
                    p(-0.007, 0.0026),
                    p(-0.016, 0.0),
                    p(-0.007, -0.0026),
                    p(0.007, -0.0026),
                ]
                h = [p(0.01, 0.0, 0.002), p(-0.01, 0.0, 0.002)]
                key = "platform" if random.random() > 0.32 else "worn"
                for j in range(6):
                    if j in (1, 4):
                        a.facet(key, q[j], q[j + 1], h[1 if j == 1 else 0], h[0 if j == 1 else 1])
                    else:
                        a.facet(key, q[j], q[(j + 1) % 6], h[0 if j in (0, 5) else 1])
    a.make("Lift and chequer plate")
    a = Facade(rig, mats)
    a.box(-5.3, 11.1, -1.519, -1.45, 6.1, -6.0, "fold")
    a.box(-5.4, 11.2, 2.794, 2.856, 5.1, -5.55, "siding")
    a.box(-5.24, 10.5, -1.46, 2.89, -4.81, -4.96, "plaster")
    a.box(-5.24, 10.5, -1.49, 1.64, 4.74, 4.84, "plaster")
    for x in [-4.82, 9.65]:
        a.box(x, x + 0.09, -1.45, 2.795, 4.81, -4.992, "plaster")
    for s in (1.0, -1.0):
        for x in [0.87, 3.91]:
            a.box(x - 0.217, x + 0.134, -0.27, 0.605, s * 3.12, s * 3.18, "tool")
            for z in [-0.34, -0.137, 0.198, 0.26, 0.68]:
                a.box(x - 0.235, x + 0.145, z, z + 0.038, s * 3.11, s * 3.09, "bright")
            a.box(x - 0.247, x + 0.143, 0.646, 0.795, s * 3.08, s * 3.185, "rack")
            a.box(x - 0.184, x - 0.058, 0.337, 0.485, s * 3.028, s * 3.049, "trolley")
        if s > 0:
            for x in [0.86, 3.91]:
                a.box(x - 0.82, x + 0.783, -0.958, 1.485, 3.61, 3.68, "plaster")
                a.box(x - 0.69, x + 0.596, -0.051, 0.059, 3.55, 3.63, "tool")
                a.box(x - 0.68, x + 0.64, -0.511, -0.304, 3.54, 3.662, "rack")
                a.box(x - 0.41, x + 0.57, 0.122, 0.255, 3.55, 3.62, "light")
        for z in [-1.03, -0.525, -0.087, 0.297, 0.745, 1.27]:
            a.box(1.28, 3.76, z, z + 0.063, s * 4.08, s * 4.66, "flat")
            for x in np.arange(1.37, 3.7, 0.212):
                a.box(
                    x,
                    x + 0.142,
                    z + 0.063,
                    z + random.uniform(0.18, 0.36),
                    s * 4.18,
                    s * 4.43,
                    random.choice(["tool", "rack", "coal", "fold", "siding"]),
                )
        for x in [1.288, 2.52, 3.76]:
            a.box(x, x + 0.068, -1.45, 1.629, s * 4.118, s * 4.654, "gold")
        for x in [-0.8, 5.29]:
            a.box(x, x + 0.86, -1.45, 0.097, s * 3.482, s * 4.3, "rack")
            for z in np.arange(-1.37, 0.02, 0.126):
                a.box(x + 0.04, x + 0.82, z, z + 0.024, s * 3.452, s * 3.482, "bright")
            a.box(x - 0.18, x + 1.2, 0.097, 0.167, s * 3.452, s * 4.3, "trolley")
            a.box(x + 0.266, x + 0.741, 0.167, 0.678, s * 3.862, s * 4.3, "tool")
    for x in np.arange(-3.5, 9.0, 1.9):
        a.box(x, x + 0.079, 2.56, 2.8, 4.92, -4.8, "brick")
    a.make("Service bay surround")
    for i, x in enumerate([-2.82, -0.747, 1.55, 3.33, 5.85, 7.68]):
        for s in (1.0, -1.0):
            strip(
                rig,
                "Fluorescent row",
                (x, 2.58 * s, 2.475),
                (x, 2.57 * s, -0.19),
                (2.012, 0.128),
                168.0,
            )
    strip(
        rig,
        "Door spill",
        (2.83, 4.32, 2.45),
        (2.62, 0.0, 0.73),
        (5.32, 0.459),
        383.0,
        (1.0, 0.973, 1.0),
    )
    for x in (0.86, 3.91):
        strip(
            rig,
            "Low bounce",
            (x + 0.64, 1.717, -0.374),
            (x, 1.151, 0.13),
            (1.187, 0.68),
            18.0,
            (0.96, 0.978, 1.0),
        )
        strip(
            rig,
            "Wall wash",
            (x, 1.87, 1.61),
            (x, 3.61, 0.45),
            (1.88, 1.31),
            40.0,
            (1.0, 0.945, 0.889),
        )
        strip(
            rig, "Inspection fill", (x - 0.56, 1.622, 0.49), (x, 0.805, 0.532), (0.395, 0.291), 4.67
        )
        strip(
            rig,
            "Inspection accent",
            (x + 0.51, 1.772, 0.432),
            (x, 0.876, 0.284),
            (0.725, 0.245),
            4.71,
        )
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 6
    sc.cycles.max_bounces = 10
