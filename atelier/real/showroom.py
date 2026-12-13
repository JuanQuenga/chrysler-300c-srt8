"""Procedural indoor reflection rig for the independent black-car checks.
The exhibit wall, floor joints and overhead tubes share a coordinate system.
Only physical opaque geometry and light sources take part in shading.
"""

from workshop import *
from math import atan, pi, cos, sin
import os

# measured from fixed shop points in dekwall.
yaw = -atan(0.496)


def world(t):
    x, y, z = t
    return (cos(yaw) * x - sin(yaw) * y, sin(yaw) * x + cos(yaw) * y, z)


def settings(i):
    if os.getenv("GALLERY"):
        if i > 96:
            return {97: -2.026, 98: -2.686}[i] + float(os.getenv("BAY_EXPOSURE", "0"))
        return {90: -0.413, 91: -0.162, 92: 0.563, 93: 1.104, 95: 1.115, 96: -0.263, 94: 1.32}.get(
            i, 0.0
        ) - 2.037
    return {
        90: -0.365,
        91: -0.16,
        92: 0.355,
        93: 0.72,
        95: 0.788,
        96: -0.06,
        97: 0.031,
        98: -0.18,
        94: 0.28,
    }.get(i, 0.0) - 2.037


def develop(v, s, i):
    from film import curve, blur, sharpen, luma, glare

    gallery = os.getenv("GALLERY")
    if gallery and i > 96:
        v = v * np.array([1.014, 1.046, 1.113], "f")
    elif gallery:
        v = v * np.array([0.972, 1.01, 1.093], "f")
    else:
        v = v * np.array([0.898, 0.998, 1.154], "f")
    if os.getenv("HALL_PROFILE"):
        from lightbanks import gains

        v *= np.asarray(gains(i > 96).get("balance", [1.0, 1.0, 1.0]), "f")
    # Chromatic glare is strongest in the white tube reflections.
    # Apply a short optical scattering kernel before the toe and shoulder.
    core = (np.minimum(v[..., 1], v[..., 2]) - 0.41).clip(0.0, 10.0)
    stain = (v - 0.96).clip(0.0, 7.5)
    flat = (v - 0.61).clip(0.0, 96.0)
    spill = (
        0.099 * blur(core, 1.45 * s) + 0.064 * blur(core, 3.25 * s) + 0.051 * blur(core, 8.21 * s)
    )
    flare_strength = float(os.getenv("SHOW_SPILL", "1."))
    v += flare_strength * spill[..., None] * np.array([0.97, 1.012, 1.488], "f")
    v += flare_strength * (
        0.086 * blur(stain, 1.58 * s)
        + 0.035 * blur(stain, 3.87 * s)
        + 0.024 * blur(stain, 12.4 * s)
        + 0.023 * blur(flat, 1.35 * s)
    )
    # Simulate a camera with overlapping sensor channels. In the linear
    # range the white-balance matrix inverts this mixing. Once one channel
    # clips, high-energy red glints shift toward amber.
    if os.getenv("SENSOR", "0.042") != "0":
        strength = float(os.getenv("SENSOR", ".042"))
        threshold = float(os.getenv("KNEE", "1.07"))
        d = np.maximum(v[..., 0] - np.maximum(v[..., 1], v[..., 2]) - threshold, 0.0)
        delta = blur(d.clip(0.0, 50.0), 0.54 * s)
        v[..., 1] += strength * (0.76 * delta + 0.36 * blur(delta, 1.97 * s))
        v[..., 2] += strength * 0.12 * blur(delta, 1.76 * s)
    y = luma(v)

    def encode(x):
        return curve(
            np.log(np.maximum(0.0001, x)),
            np.log(
                [
                    0.0001,
                    0.001,
                    0.003,
                    0.007,
                    0.012,
                    0.02,
                    0.032,
                    0.045,
                    0.065,
                    0.096,
                    0.136,
                    0.18,
                    0.255,
                    0.33,
                    0.425,
                    0.571,
                    0.743,
                    1.0,
                    1.34,
                    1.75,
                    2.3,
                    3.0,
                    5.5,
                    12.0,
                ]
            ),
            [
                2.0,
                6.0,
                12.0,
                17.0,
                23.0,
                31.0,
                38.0,
                44.0,
                54.0,
                68.0,
                89.0,
                112.0,
                142.0,
                162.0,
                184.0,
                205.0,
                221.0,
                233.0,
                240.0,
                246.0,
                249.0,
                251.0,
                253.0,
                255.0,
            ],
        )

    q = encode(v)
    # Wide lens flare brightens shadows in direct line with the showroom tubes.
    q = np.sqrt(q * q + 0.0037 * blur(y.clip(0.0, 1.1), 125.0 * s)[..., None])
    if i == 90 or i == 96:
        q += 0.0177 * blur(q, 14.0 * s)
    if gallery and 90 <= i <= 96:
        # Thin flare veil in the Sony 1-inch zoom. Keep its influence
        # restricted to bright areas of the field and open shadow values.
        p = blur(np.minimum(y, 0.63), 44.0 * s)
        q = np.sqrt(
            np.maximum(
                0.0,
                q * q + 0.018 * blur(y.clip(0.0, 2.0), 13.6 * s)[..., None] + 0.009 * p[..., None],
            )
        )
        q *= np.array([0.992, 1.0, 1.021], "f")
        if i == 94:
            q = blur(q, 1.237 * s)
    elif gallery and i > 96:
        mid = blur(q, 55.0 * s)
        q = (q - 0.066).clip(0.0, 1.0) * 1.08
        q *= 1.504 - 0.611 * mid
        q += 0.057 * blur(q.clip(0.0, 1.0), 0.48 * s)
    q = sharpen(blur(q, 0.623 * s), s)
    return q + np.random.default_rng(519).normal(size=(*q.shape[:2], 1)).astype("f") * 0.0057


class House(Facade):
    def __init__(self, rig, mats):
        super().__init__(rig, mats, side=-1)

    def make(self, name):
        o = super().make(name)
        o.rotation_euler[2] = yaw
        return o

    def beam(self, a, c, d, key):
        t = np.array(c) - a
        t /= np.linalg.norm(t)
        e = np.cross(t, [0.0, 0.0, 1.0] if abs(t[2]) < 0.98 else [0.0, 1.0, 0.0])
        e = e / np.linalg.norm(e) * d * 0.5
        f = np.cross(t, e)
        p = np.array([a, c])
        u = np.array([p + e + f, p - e + f, p - e - f, p + e - f])
        for j in range(4):
            self.facet(key, *u[j], *u[(j + 1) % 4, ::-1])


def concrete():
    m, n, l, p = shader("Exhibit floor")
    v = n.new("ShaderNodeTexCoord").outputs["Object"]

    def noise(scale, detail):
        a = n.new("ShaderNodeTexNoise")
        l(v, a.inputs["Vector"])
        a.inputs["Scale"].default_value = scale
        a.inputs["Detail"].default_value = detail
        a.inputs["Roughness"].default_value = 0.639
        return a.outputs[0]

    def mix(a, b, f, kind="MIX"):
        out = n.new("ShaderNodeMixRGB")
        out.blend_type = kind
        for s, t in zip([f, a, b], out.inputs):
            if isinstance(s, (tuple, float)):
                t.default_value = s
            else:
                l(s, t)
        return out.outputs[0]

    tonal = mix(noise(0.861, 5.0), noise(8.7, 7.0), 0.517)
    color = n.new("ShaderNodeValToRGB")
    for key, rgb, pos in zip(
        color.color_ramp.elements,
        (
            [(0.098, 0.072, 0.061, 1.0), (0.326, 0.269, 0.224, 1.0)]
            if os.getenv("GALLERY")
            else [(0.097, 0.071, 0.043, 1.0), (0.521, 0.488, 0.437, 1.0)]
        ),
        [0.282, 0.731],
    ):
        key.position = pos
        key.color = rgb
    l(tonal, color.inputs[0])
    grain = noise(256.0, 3.1)
    l(mix(color.outputs[0], grain, 0.073, "MULTIPLY"), p.inputs["Base Color"])
    l(mix((0.175, 0.175, 0.175, 1.0), (0.69, 0.69, 0.69, 1.0), tonal), p.inputs["Roughness"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.33
    bump.inputs["Distance"].default_value = 0.00126
    l(mix(noise(18.9, 6.0), grain, 0.088), bump.inputs["Height"])
    l(bump.outputs[0], p.inputs["Normal"])
    return m


def walltrim(s):
    # The photographed period signs also give several independent straight
    # edges against which to check the reflected register of the sill.
    from emblem import glyphs
    from sheet import tri

    def label(mat, text, x, y, z, w, h, font="Liberation Sans"):
        for a, holes in glyphs(text, True, True, font, reduce=0.002):
            v, f = tri(a, holes)
            v = v * [w, h] + [x, z]
            for face in f:
                s.facet(mat, *[(vx, y, vz) for vx, vz in v[face]])

    def disk(mat, x, y, z, w, h):
        a = np.linspace(0.0, 2 * pi, 60, endpoint=False)
        s.facet(mat, *[(x + w * cos(t), y, z + h * sin(t)) for t in a])

    s.box(0.267, 1.18, 0.692, 1.082, 4.821, 4.852, "siding")
    label("burgundy", "Dr Pepper", 0.72, 4.815, 0.911, 0.809, 0.213, "Liberation Serif")
    disk("oxide", 0.721, 4.817, 0.762, 0.399, 0.037)
    label("siding", "DRINK", 0.724, 4.815, 1.031, 0.144, 0.031)
    label("siding", "10  •  2  •  4", 0.709, 4.813, 0.764, 0.389, 0.034)
    for x, z, r, n in [
        (1.423, 1.383, 0.162, "Gulf"),
        (-0.005, 1.682, 0.18, "V"),
        (-1.47, 1.942, 0.143, "Cola"),
        (0.716, 2.207, 0.209, "STP"),
    ]:
        disk("teal", x, 4.806, z, r, r * 0.966)
        disk("white", x, 4.805, z, r * 0.94, r * 0.891)
        if n != "V":
            disk("oxide", x, 4.804, z, r * 0.845, r * 0.81)
            if n == "Gulf":
                s.flat(x - r * 0.96, x + r * 0.96, z - r * 0.39, z + r * 0.39, 4.803, "white")
        label(
            "window" if n in ("V", "Gulf") else "white",
            n,
            x,
            4.801,
            z,
            r * (1.56 if n != "V" else 0.85),
            r * (0.985 if n == "V" else 0.563),
        )
    s.box(-0.262, -0.129, 0.99, 1.297, 4.742, 4.859, "ink")
    s.flat(-0.243, -0.149, 1.04, 1.264, 4.73, "siding")
    disk("oxide", -0.197, 4.717, 1.296, 0.077, 0.071)
    # The long sill is partly interrupted by the silhouettes of two seats.
    for x in [0.114, 1.438]:
        s.box(x - 0.205, x + 0.205, 0.45, 0.793, 4.372, 4.477, "aqua")
        s.box(x - 0.204, x + 0.204, 0.408, 0.454, 3.982, 4.449, "aqua")
        for a in (-1, 1):
            y = x + a * 0.225
            s.beam((y, 3.994, 0.0), (y, 3.994, 0.566), 0.021, "silver")
            s.beam((y, 3.994, 0.566), (y, 4.408, 0.598), 0.021, "silver")
            s.beam((y, 4.408, 0.58), (y, 4.496, 0.0), 0.021, "silver")


def facade(s):
    # Main wall and the smaller painted storefront visible from the left.
    s.box(-15.0, 19.8, 0.0, 5.06, 5.431, 5.511, "white")
    s.box(-3.32, 1.813, 0.004, 2.644, 4.863, 5.439, "white")
    for x in np.arange(-3.26, 1.81, 0.131):
        s.box(x, x + 0.006, 0.055, 2.466, 4.86, 4.87, "cement")
    s.box(-3.31, 1.82, 2.444, 2.55, 4.67, 5.34, "oxide")
    walltrim(s)
    for x in [-3.302, 1.664]:
        s.box(x, x + 0.083, 0.0, 2.58, 4.802, 4.95, "oxide")
    for x in [-3.39, 1.92]:
        s.beam((x, 4.667, 2.578), (x, 5.374, 3.21), 0.062, "silver")
    s.facet(
        "grey",
        (-3.436, 4.641, 2.569),
        (-3.436, 5.392, 3.19),
        (1.945, 5.392, 3.19),
        (1.945, 4.641, 2.569),
    )
    for x in np.arange(-3.424, 1.949, 0.093):
        s.beam((x, 4.65, 2.578), (x, 5.39, 3.199), 0.029, "silver")
    for x in [-2.605, 0.283]:
        s.box(x, x + 0.881, 1.192, 2.012, 4.831, 4.914, "oxide")
        s.box(x + 0.072, x + 0.812, 1.269, 1.951, 4.806, 4.845, "teal")
        for j in range(4):
            r = x + 0.075 + j * 0.243
            s.box(r, r + 0.014, 1.269, 1.951, 4.787, 4.81, "bright")
            z = 1.269 + j * 0.226
            s.box(x + 0.071, x + 0.815, z, z + 0.014, 4.777, 4.81, "bright")
    s.box(-1.23, -0.219, 0.0, 2.22, 4.758, 4.934, "oxide")
    s.box(-1.15, -0.29, 0.0, 2.109, 4.74, 4.81, "burgundy")
    s.box(-1.129, -0.306, 0.014, 2.091, 4.71, 4.76, "oxide")
    s.box(-1.009, -0.428, 0.868, 1.965, 4.691, 4.734, "grey")
    s.box(-1.105, -1.066, 0.734, 1.14, 4.634, 4.721, "iron")
    for x in [-1.028, -0.689]:
        s.box(x, x + 0.285, 0.091, 0.741, 4.692, 4.711, "burgundy")
        s.box(x + 0.013, x + 0.274, 0.118, 0.718, 4.688, 4.706, "oxide")
    # Brick courses and openings for the two roll-up garage doors.
    hs = 3.487
    yc = 5.382
    rng = np.random.default_rng(1980)
    s.box(1.735, 8.469, 0.0, hs, yc + 0.004, yc + 0.056, "stone")
    doors = [(2.615, 5.036), (5.704, 8.097)]
    for i, h in enumerate(np.arange(0.024, hs, 0.075)):
        for a in np.arange(1.57 + (i % 2) * 0.099, 8.41, 0.201):
            if h < 2.54 and any(l - 0.048 < a < r for l, r in doors):
                continue
            s.box(
                max(a, 1.735),
                a + 0.191,
                h,
                h + 0.065,
                yc - 0.028,
                yc + 0.009,
                "brick" + str(rng.integers(0, 4)),
            )
    for a, c in doors:
        s.box(a - 0.083, c + 0.096, 0.0, 2.634, yc - 0.105, yc + 0.045, "oxide")
        s.box(a, c, 0.0, 2.546, yc - 0.12, yc - 0.09, "dark")
        for z in np.arange(0.0, 2.44, 0.424):
            s.box(a + 0.021, c - 0.028, z + 0.006, z + 0.423, yc - 0.128, yc - 0.104, "blueblack")
            for x in np.linspace(a + 0.047, c - 0.044, 5)[:-1]:
                s.box(
                    x, x + (c - a) * 0.221, z + 0.062, z + 0.360, yc - 0.131, yc - 0.112, "charcoal"
                )
    s.box(1.721, 8.519, hs - 0.062, hs + 0.035, yc - 0.105, yc + 0.14, "oxide")
    s.box(4.061, 6.51, 2.733, 3.422, 5.246, 5.4, "dark")
    s.box(4.093, 6.482, 2.778, 3.387, 5.215, 5.28, "burgundy")
    if os.getenv("GALLERY"):
        from emblem import glyphs
        from sheet import tri

        for a, holes in glyphs("Firestone", True, True, "Liberation Serif", reduce=0.0015):
            v, f = tri(a, holes)
            v = v * [2.201, 0.433] + [5.282, 3.093]
            for face in f:
                s.facet("white", *[(vx, 5.212, vz) for vx, vz in v[face]])
    # The two service pumps are important as vertical reflections in the paint.
    if os.getenv("EXHIBIT_SCALE"):
        from exhibits import pumps

        pumps(s)
        return
    s.box(-2.294, -0.352, 0.0, 0.107, 1.141, 1.997, "dark")
    for x, name in [(-1.884, "white"), (-0.919, "blue")]:
        s.box(x - 0.32, x + 0.32, 0.119, 1.271, 1.214, 1.859, name)
        s.box(x - 0.326, x + 0.326, 1.272, 1.292, 1.205, 1.89, "silver")
        for y in [1.202, 1.854]:
            s.box(x - 0.297, x + 0.29, 0.273, 0.765, y - 0.019, y + 0.014, "blueblack")
            s.box(x - 0.24, x + 0.23, 0.891, 1.155, y - 0.022, y + 0.01, "teal")
            s.box(x - 0.224, x + 0.206, 1.101, 1.119, y - 0.025, y + 0.024, "white")
        s.box(x - 0.326, x + 0.33, 0.79, 0.814, 1.192, 1.898, "silver")
        s.box(x - 0.378, x - 0.354, 0.661, 1.251, 1.3, 1.566, "iron")


def hall(s):
    s.box(-17.0, 21.0, -0.085, -0.0006, -21.0, 5.571, "concrete")
    s.box(-0.035, 1.683, 0.0001, 0.005, 3.368, 4.769, "carpet")
    for x in [3.154, -1.672, 7.974]:
        s.box(x - 0.045, x + 0.044, -0.002, -0.0004, -19.0, 5.379, "patch")
        s.box(x + 0.013, x + 0.022, -0.001, -0.0001, -19.0, 5.379, "stone")
    for y in [-3.744, 0.048, 4.049]:
        s.box(-16.0, 16.0, -0.002, -0.0004, y - 0.007, y + 0.003, "patch")
    s.box(16.17, 16.31, 0.0, 5.0, -21.0, 5.51, "white")
    s.box(-17.14, -16.97, 0.0, 5.0, -21.0, 5.51, "white")
    s.box(-17.14, 16.31, 0.0, 5.0, -21.01, -20.9, "cement")
    s.box(-17.08, 16.24, 4.128, 4.167, -21.02, 5.561, "cement")
    for y in [-2.348, -10.12, -17.69]:
        for x in [-10.0, -3.46, 4.11, 11.82]:
            if y > -3.0 and x < 10.0:
                continue
            s.box(x - 0.068, x + 0.068, 0.0, 3.96, y - 0.076, y + 0.076, "white")
            s.box(x - 0.076, x + 0.076, 0.09, 1.37, y - 0.083, y + 0.083, "yellow")
    # Light-coloured steel roof trusses.
    for y in np.arange(-18.43, 5.51, 3.81):
        for z in [3.48, 4.09]:
            s.beam((-16.77, y, z), (16.24, y, z), 0.079, "grey")
        for j, x in enumerate(np.arange(-16.5, 16.2, 0.817)):
            h = 3.52 if j % 2 else 4.071
            s.beam((x, y, h), (x + 0.815, y, 7.591 - h), 0.035, "white")
    for x in np.arange(-16.18, 16.13, 1.39):
        s.beam((x, -19.0, 3.96), (x, 5.41, 3.96), 0.083, "white")
    for y in [-4.0, 1.83]:
        s.beam((-15.9, y, 3.34), (16.11, y, 3.34), 0.03, "oxpipe")


def lamps(rig, s, gain):
    z = float(os.getenv("ROW_Z", "3.26"))
    tube = float(os.getenv("TUBE_W", ".038"))
    strip_y = float(os.getenv("WINGSTRIP", "0."))
    for n, y in enumerate(
        [
            float(os.getenv("ROW_PLUS", "2.862")),
            float(os.getenv("ROW_MINUS", "-1.58")),
            -6.48,
            -11.128,
        ]
    ):
        for j, x in enumerate(np.arange(-11.64, 15.56, 2.41)):
            last = float(os.getenv("ROW_END", "15.56"))
            if x - 1.17 > last:
                continue
            s.box(x - 1.206, x + 1.204, z + 0.014, z + 0.106, y - 0.071, y + 0.071, "white")
            s.box(
                x - 1.174,
                min(last, x + 1.174),
                z - 0.004,
                z + 0.014,
                y - tube,
                y + tube,
                "hot" if n < 2 or not strip_y else "white",
            )
            if n > 1 and j % 2:
                continue
            o = strip(
                rig,
                "Continuous tube",
                world((x, y, z - 0.012)),
                world((x, y, z - 3.0)),
                (2.349, 0.079),
                gain * (132.0 if n < 2 else 212.0),
                (0.931, 0.971, 1.0),
            )
            o.rotation_euler = (0.0, 0.0, yaw)
            o.visible_glossy = False
            if hasattr(o.data, "specular_factor"):
                o.data.specular_factor = 0.0
    if strip_y:
        # Secondary bank, fitted to its shorter reflection on the driver side.
        # Its effective plane is estimated. The two long rows are measured.
        reach = float(os.getenv("STRIPLEN", "1.427"))
        mid = float(os.getenv("STRIPX", "1.354"))
        r = tube * 0.862
        left = mid - reach * 0.5
        for k in range(2):
            u = left + k * reach * 0.5
            s.box(
                u,
                u + reach * 0.5 - 0.009,
                z + 0.009,
                z + 0.075,
                strip_y - 0.043,
                strip_y + 0.043,
                "white",
            )
            s.box(
                u + 0.014,
                u + reach * 0.5 - 0.016,
                z - 0.004,
                z + 0.013,
                strip_y - r,
                strip_y + r,
                "hot",
            )
    for x in [-7.0, 2.0, 8.0]:
        h = strip(
            rig,
            "North light",
            world((x, -12.0, 2.61)),
            world((x, -2.0, 1.25)),
            (6.819, 2.211),
            gain * 693.0,
            (0.824, 0.889, 1.0),
        )
        if os.getenv("HIDE_NORTH"):
            h.visible_glossy = False
    # Aisle return between the showroom exhibits. Its existence is inferred
    # from reflection arcs only and is switched off for the measured rows test.
    if os.getenv("CROSSBAR"):
        x = float(os.environ["CROSSBAR"])
        y = float(os.getenv("CROSSSTART", ".602"))
        z = float(os.getenv("CROSSZ", "3.183"))
        for j in range(2):
            a = y + 1.951 * j
            s.box(x - 0.058, x + 0.058, z + 0.015, z + 0.072, a, a + 1.946, "white")
            s.box(x - 0.035, x + 0.035, z - 0.005, z + 0.015, a + 0.013, a + 1.932, "hot")
    # Bounce into the dark ceiling.
    for x in [-1.0, 5.0]:
        o = strip(
            rig,
            "Ceiling fill",
            world((x, -0.04, 3.06)),
            world((x, -0.04, 4.12)),
            (5.91, 4.75),
            gain * 228.0,
            (0.983, 0.959, 0.901),
        )
        o.visible_glossy = False


def stage(sc, rig, args):
    sc.render.film_transparent = False
    nt = sc.world.node_tree
    bg = nt.nodes["Background"]
    nt.links.remove(bg.inputs[0].links[0])
    bg.inputs[0].default_value = (0.612, 0.689, 0.744, 1.0)
    bg.inputs[1].default_value = args.gain
    mats = materials(True)
    colors = {
        "oxide": "c33420",
        "oxpipe": "8b281d",
        "white": "f3f0e6",
        "dark": "0a0d12",
        "burgundy": "90251c",
        "teal": "484a4c",
        "cement": "c9c9c7",
        "silver": "bbbdbd",
        "grey": "989ea0",
        "stone": "9e9286",
        "brick0": "ac7155",
        "brick1": "c28c72",
        "brick2": "b48262",
        "brick3": "a16b51",
        "blueblack": "24292f",
        "charcoal": "22262c",
        "aqua": "7fa9ab",
        "iron": "454549",
        "blue": "3b6b97",
        "yellow": "fcb320",
        "hot": "ffffff",
        "patch": "ada092",
        "carpet": "436628",
    }
    for key, t in colors.items():
        mats[key] = paint(
            "Showroom " + key,
            t,
            0.33 if key in ("silver", "blue", "oxpipe", "iron") else 0.017,
            0.38 if key in ("silver", "teal", "blue") else 0.58,
        )
    mats["concrete"] = concrete()
    panel = mats["hot"]
    node = panel.node_tree.nodes["Principled BSDF"]
    node.inputs["Emission Color"].default_value = (0.912, 0.98, 1.0, 1.0)
    node.inputs["Emission Strength"].default_value = float(os.getenv("TUBES", "129")) * args.gain
    panel.cycles.emission_sampling = "NONE"
    large = os.getenv("GALLERY") and min(args.views) >= 97
    if large:
        from loft_room import Bay, populate

        s = Bay(rig, mats)
        populate(s, rig, mats)
    else:
        s = House(rig, mats)
        hall(s)
        facade(s)
        lamps(rig, s, args.gain)
        if os.getenv("GALLERY"):
            from hall_light import glazed

            glazed(s, rig, mats)
            if os.getenv("EXHIBITS"):
                from loft_room import eastwing

                eastwing(s, rig, mats)
    # With lamps represented by matching luminous geometry and area emitters,
    # exclude duplicate area-light reflections from the visible tubes.
    if os.getenv("LIGHT_BANKS") or os.getenv("HALL_PROFILE"):
        from lightbanks import arrange

        arrange(sc, rig, s, large)
    s.make("Brick bays and continuous light rows")
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 7
    sc.cycles.sample_clamp_indirect = float(os.getenv("CLAMP", "76."))
    sc.cycles.blur_glossy = float(os.getenv("BLUR_SPEC", ".065"))
    if os.getenv("SPECULAR"):
        sc.cycles.use_caustics_reflective = True
        sc.cycles.use_caustics_refractive = True
