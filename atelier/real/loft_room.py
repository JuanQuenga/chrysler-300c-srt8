"""Separate location of the two October photos in the indoor survey.
The light rows are located using the windshield, backlight, beams and column
bases. Units are metres. Only the reflections are relevant to the fit.
"""

from showroom import House, Facade, strip, paint, np, pi, cos, sin, os
from forecourt import fleet


class Bay(House):
    def make(self, name):
        return Facade.make(self, name)


def populate(s, rig, mats):
    def scalar(key, v):
        return float(os.getenv(key, str(v)))

    def lamp(k, power, temperature, rough=0.21):
        mats[k] = q = paint(k, "dbdad6", 0.042, rough)
        node = q.node_tree.nodes["Principled BSDF"]
        node.inputs["Emission Color"].default_value = (*temperature, 1.0)
        node.inputs["Emission Strength"].default_value = power
        q.cycles.emission_sampling = "NONE"

    def cast(where, look, size, power, temp, angle=0.0):
        a = strip(rig, "Indirect fill", where, look, size, power * scalar("WING_FILL", 1.0), temp)
        if look[:2] == where[:2]:
            a.rotation_euler = (0.0, pi if look[2] > where[2] else 0.0, angle)
        a.visible_glossy = False
        if hasattr(a.data, "specular_factor"):
            a.data.specular_factor = 0.0

    cold = (0.83, 0.907, 1.0)
    tube = (0.98, 1.0, 0.969)
    warm = (1.0, 0.968, 0.81)
    lamp("sky strip", scalar("WING_SKY", 6.48), cold)
    lamp("glazed walls", scalar("WING_WALL", 4.78), warm)
    lamp("tube", scalar("WING_TUBE", 58.0), tube)
    mats["fir"] = paint("Floor protection", "353533", 0.15, 0.31)
    mats["pine"] = paint("Rink siding", "c0a67d", 0.049, 0.37)
    mats["green"] = paint("Cloth", "278662", 0.01, 0.62)
    # Cold glazing along the driver's side, painted floor markings and uprights.
    s.box(-23.0, 64.0, -0.1, -0.0004, -14.12, 23.22, "concrete")
    s.box(-23.0, -22.95, 0.0, 6.0, -14.16, 23.26, "cement")
    s.box(63.99, 64.06, 0.0, 6.0, -14.16, 23.26, "cement")
    s.box(-23.0, 64.0, 0.0, 6.0, -14.14, -14.0, "concrete")
    s.box(-23.0, 64.0, 0.0, 6.0, 23.1, 23.29, "white")
    mats["ceiling"] = paint("Acoustic ceiling", "a29992", 0.013, 0.66)
    s.box(-23.0, 64.0, 5.62, 5.741, -14.0, 23.2, "ceiling")
    # Column feet resected under opposing views 97 and 98.
    for x in np.arange(-22.981, 62.4, 7.221):
        for y in [-1.661, 8.048, 17.757]:
            s.box(x - 0.109, x + 0.107, 0.0, 5.376, y - 0.087, y + 0.092, "white")
            s.box(x - 0.139, x + 0.141, 0.0, 0.09, y - 0.128, y + 0.123, "grey")
            if x > -2.0 and y < 0.0:
                s.box(x - 0.122, x + 0.124, 0.091, 1.471, y - 0.104, y + 0.104, "yellow")
                s.box(x - 0.141, x + 0.143, 1.279, 1.352, y - 0.114, y + 0.114, "fir")
        s.box(x - 0.077, x + 0.073, 4.893, 5.635, -14.0, 23.16, "silver")
        s.box(x - 0.085, x + 0.082, 4.715, 4.842, -14.0, 23.16, "white")
        for j, v in enumerate(np.arange(-13.971, 22.96, 0.731)):
            h = 4.771 if j % 2 else 5.401
            s.beam((x, v, h), (x, v + 0.735, 10.172 - h), 0.053, "white")
        for j in range(4):
            r = x + 0.14 + 1.719 * j
            s.box(r, r + 1.57, 1.52, 3.884, -13.996, -13.98, "sky strip")
            s.box(r, r + 1.57, 0.75, 3.61, 23.0, 23.09, "glazed walls")
        cast((x + 3.44, -13.93, 2.79), (x + 3.44, 2.0, 1.4), (6.818, 2.29), 1131.0, cold)
        cast((x + 3.44, 22.91, 2.05), (x + 3.44, 3.0, 1.4), (6.814, 2.87), 996.0, warm)
    for x in np.arange(-21.43, 59.0, 3.61):
        s.box(x - 0.006, x + 0.006, -0.00028, -0.00012, -13.97, 22.981, "fir")
    for y in np.arange(-12.817, 22.872, 1.227):
        s.beam((-22.97, y, 5.331), (63.862, y, 5.331), 0.055, "cement")
    # Reflections in the windshield, rear screen and deck face give the
    # same narrow daylight strip over the marked side of the display lane.
    roof_y = scalar("ROOF_GLASS", -1.84)
    roof_w = scalar("ROOF_BAND", 0.278)
    lamp("vault", scalar("ROOF_SKY", 14.8), (0.654, 0.835, 1.0))
    for x in np.arange(-21.48, 61.0, 3.615):
        s.box(x + 0.026, x + 3.581, 5.543, 5.619, roof_y - roof_w, roof_y + roof_w, "vault")
        for dy in (-roof_w, roof_w):
            s.box(x, x + 3.62, 5.409, 5.615, roof_y + dy - 0.033, roof_y + dy + 0.042, "iron")
        s.beam((x, roof_y - roof_w, 5.473), (x, roof_y + roof_w, 5.473), 0.066, "grey")
        cast(
            (x + 1.805, roof_y, 5.239),
            (x + 1.805, roof_y, 0.6),
            (3.6, roof_w * 2),
            scalar("SKY_THROUGH", 674.0),
            cold,
        )
    for y in [-0.376, 7.415, 16.196]:
        s.beam((-22.97, y, 4.428), (63.862, y, 4.428), 0.056, "oxide")
    for y in [-1.571, 1.562]:
        s.box(-14.03, 25.17, 0.00031, 0.00042, y - 0.069, y + 0.069, "yellow")
        for x in np.arange(-14.0, 23.0, 0.181):
            s.facet(
                "fir",
                (x, y - 0.045, 0.00057),
                (x + 0.048, y + 0.046, 0.00057),
                (x + 0.185, y + 0.046, 0.00057),
                (x + 0.136, y - 0.045, 0.00057),
            )
    for x in [2.231, -2.422]:
        s.box(x - 0.049, x + 0.049, 0.00047, 0.00053, -13.953, -1.665, "yellow")
    for j in range(6):
        x = 5.969 + j * 1.793
        s.box(x - 0.15, x + 0.15, 0.0, 0.043, -1.52, -1.246, "iron")
        s.box(x - 0.025, x + 0.026, 0.039, 0.92, -1.41, -1.36, "charcoal")
        s.box(x - 0.089, x + 0.089, 0.889, 0.946, -1.432, -1.339, "charcoal")
        s.box(x, x + 1.99, 0.812, 0.846, -1.391, -1.378, "charcoal")
    # High, segmented fluorescent rows.
    z = scalar("WING_Z", 4.122)
    for j, y in enumerate(
        [scalar("WING_CLOSE", -0.723), scalar("WING_FAR", -3.448), -10.751, 7.762, 16.684]
    ):
        if j == 1:
            z = scalar("FAR_THROUGH", z)
        elif j > 1:
            z = scalar("WING_Z", 4.122)
        for x in np.arange(-20.933, 61.0, 4.829):
            if j == 0 and 5.95 < x < 26.0:
                continue
            if j == 1 and x > 3.0 and x < 18.0:
                continue
            s.box(x - 1.216, x + 1.216, z + 0.026, z + 0.092, y - 0.102, y + 0.102, "grey")
            if j == 0 and x < 8.0 or j in (1, 3):
                w = 2.392 if j == 1 or j == 0 and x < 5.0 else 1.205
                s.box(x - w, x + w, z, z + 0.025, y - 0.032, y + 0.032, "tube")
            cast((x, y, z - 0.009), (x, y, 0.5), (2.311, 0.143), scalar("WING_ROW", 392.0), tube)
    # Reflections in the near wing show a second row over the outside
    # aisle and a continuation of the narrow tube near the glass.
    if os.getenv("BAY_SIDE"):
        y = scalar("BAY_SIDE", -10.75)
        z = scalar("BAY_HEIGHT", 3.51)
        for x in np.arange(-16.0, 43.0, 4.82):
            s.box(x - 2.398, x + 2.398, z, z + 0.062, y - 0.049, y + 0.049, "tube")
            s.box(x - 2.417, x + 2.417, z + 0.065, z + 0.115, y - 0.096, y + 0.096, "white")
        y = scalar("BAY_EXTENSION", -2.967)
        z = scalar("FAR_THROUGH", 3.046)
        for x in np.arange(0.82, 7.743, 2.4):
            s.box(x, x + 2.38, z, z + 0.041, y - 0.032, y + 0.032, "tube")
            s.box(x - 0.015, x + 2.397, z + 0.044, z + 0.112, y - 0.079, y + 0.079, "grey")
    # Fixtures beyond the car on the two suspended rows. The room
    # terminates one row at the aisle, leaving a break above the cameras.
    for x, length, y, z in [
        (
            scalar("FAR_START", 9.568) + 2.402,
            4.804,
            scalar("WING_FAR", -4.06),
            scalar("FAR_THROUGH", 3.938),
        ),
        (15.369, 2.475, -0.583, 4.178),
    ]:
        for d in [-0.034, 0.034]:
            s.box(
                x - length / 2, x + length / 2, z, z + 0.032, y + d - 0.019, y + d + 0.019, "tube"
            )
        s.box(
            x - length / 2 - 0.04,
            x + length / 2 + 0.04,
            z + 0.039,
            z + 0.101,
            y - 0.124,
            y + 0.126,
            "white",
        )
    # Ceiling bounce. Most of the daytime floor light is returned by the vault.
    for x in np.arange(-16.2, 39.7, 6.311):
        for y in [-5.22, 1.78]:
            cast((x, y, 2.599), (x, y, 5.35), (6.11, 4.829), scalar("BEAMS_FILL", 925.0), tube)
    # Floor-to-ceiling glass behind the collection, visible in the trunk.
    s.box(-22.884, -22.79, 0.029, 3.62, -7.281, -5.993, "sky strip")
    for y in [-10.0, -6.0, -2.81, 0.3, 4.0, 6.81, 10.853, 13.88]:
        s.box(-22.819, -22.786, 2.09, 3.336, y - 0.84, y + 0.84, "glazed walls")
        cast((-22.672, y, 2.879), (0.0, y, 0.992), (2.172, 1.551), 580.0, cold)
    # Ceiling ridge, steel brackets, colored fabric, wood and vertical screening.
    for j, y in enumerate([9.712, 13.989, 17.921, 21.432]):
        x = 5.087 + j * 0.358
        for k, col in enumerate(
            [
                ["yellow", "green", "oxide"],
                ["green", "white", "oxide"],
                ["blue", "white", "blue"],
                ["oxide", "white", "oxide"],
            ][j:][0]
        ):
            s.box(x, x + 0.006, 2.415, 4.097, y + 0.354 * k, y + 0.354 * (k + 1), col)
    s.box(-10.72, -10.61, 0.012, 2.882, -1.052, 2.904, "pine")
    for x in np.arange(-19.0, -5.74, 0.325):
        s.box(x, x + 0.35, 0.025, 3.666, 7.41, 7.528, "white")
    for x in [-8.37, -9.441]:
        for y in [2.483, 4.599]:
            s.box(x - 0.06, x + 0.06, 0.0, 2.33, y - 0.052, y + 0.061, "pine")
        s.beam((x, 2.325, 2.37), (x, 3.497, 3.225), 0.131, "pine")
        s.beam((x, 3.497, 3.225), (x, 4.654, 2.37), 0.131, "pine")
        s.box(x - 0.056, x + 0.053, 1.196, 1.33, 2.276, 4.572, "yellow")
    placements = [
        ("pickup", "oxide", -3.591, -6.579, -pi * 0.59, 0.986),
        ("saloon", "black", -5.862, -6.876, -pi / 2, 1.125),
        ("saloon", "teal", 7.632, 6.615, pi / 2, 1.142),
        ("pickup", "white", 3.331, 6.78, pi / 2, 0.954),
        ("cross", "marine", 11.945, 6.816, pi / 2, 1.02),
        ("saloon", "chili", 15.816, 6.481, pi / 2, 1.084),
    ]
    for j in range(6):
        placements.append(
            (
                ["pickup", "saloon", "cross"][j % 3],
                ["white", "teal", "slate", "chili"][j % 4],
                20.12 + j * 3.627,
                6.52,
                pi / 2,
                1.04,
            )
        )
    fleet(rig, mats, placements)


def eastwing(s, rig, mats):
    from showroom import world, yaw

    # Neighboring vehicles return daylight into the lower lacquer.
    layout = []
    for model, tint, x, y, a, scale in [
        ("stepside", "marine", -4.597, 2.887, 1.525, 1.0),
        ("saloon", "black", 9.426, 3.498, -1.56, 1.006),
        ("pickup", "oxide", -4.19, -9.02, 1.523, 0.96),
        ("saloon", "slate", -9.868, -10.862, 1.716, 1.055),
        ("cross", "marine", 7.92, -10.778, 1.477, 0.982),
        ("pickup", "white", 9.187, -15.427, 1.494, 1.041),
        ("saloon", "pale", -6.772, -12.359, 1.624, 0.985),
    ]:
        xx, yy, _ = world((x, y, 0.0))
        layout.append((model, tint, xx, yy, a + yaw, scale))
    fleet(rig, mats, layout)
