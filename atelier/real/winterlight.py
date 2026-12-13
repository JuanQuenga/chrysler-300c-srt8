"""Clear afternoon light for the surveyed lot. Geometry and shaders only."""

from daylight import *
import os
import finishes
import yard, daylight


def number(k, v):
    return float(os.environ.get(k, str(v)))


def illuminate(d, solar):
    h = d[..., 2]
    c = (d @ solar).clip(-1.0, 1.0)
    sep = np.arccos(c)
    # Aerosol layer and angle-dependent Rayleigh component, with a separate
    # forward lobe. Direct sun uses its own disk, never duplicated in the sky.
    air = np.exp(-6.62 * np.maximum(h, 0))
    phase = 0.851 + 0.399 * c**2
    rad = phase[..., None] * [0.078, 0.226, 0.637]
    rad += air[..., None] * [0.218, 0.397, 0.476]
    rad += np.exp(-2.74 * sep[..., None]) * [0.244, 0.321, 0.27]
    rad += 0.022 / ((0.108 + sep[..., None]) ** 1.86) * [1.0, 0.917, 0.826]
    return rad * number("LIGHT", 1.0)


def sky(sc, args, solar):
    nt = sc.world.node_tree
    n = nt.nodes
    link = nt.links.new
    w = 1536
    h = w // 2
    theta = math.tau * (np.arange(w) + 0.5) / w - math.pi
    alt = math.pi * ((np.arange(h) + 0.5) / h - 0.5)
    a, t = np.meshgrid(alt, theta, indexing="ij")
    d = np.stack((np.cos(t) * np.cos(a), -np.sin(t) * np.cos(a), np.sin(a)), axis=-1)
    if os.getenv("ATMOSPHERE"):
        from sky_response import rgb

        tag = os.environ["ATMOSPHERE"]
        path = WORK.parent / (tag + ".npy")
        param = np.load(path if path.is_file() else WORK / (tag + ".npy"))
        ambient = rgb(d, param) * number("LIGHT", 1.0)
    else:
        ambient = illuminate(d, solar)
    rng = np.random.default_rng(300)
    height = (
        0.026
        + 0.006 * np.cos(19.0 * theta)
        + 0.003 * np.sin(31 * theta)
        + 0.003 * rng.normal(size=w)
    )
    distance = 1.0 / (1 + np.exp(np.clip((a - height[None]) * 315.0, -100, 100)))
    horizon = (0.027 + 0.032 * rng.random(w))[:, None] * [1.05, 1.07, 1.19]
    ambient = ambient * (1.0 - distance[..., None]) + distance[..., None] * horizon
    ambient[a < -0.01] = [0.147, 0.142, 0.136]
    img = b.data.images.new("December sky", width=w, height=h, float_buffer=True)
    img.pixels.foreach_set(np.dstack([ambient, np.ones_like(a)]).astype("f").ravel())
    img.update()
    if args.save:
        img.pack()
    tex = n["Environment Texture"]
    tex.image = img
    bg = n["Background"]
    bg.inputs["Strength"].default_value = args.gain
    link(tex.outputs[0], bg.inputs[0])


def metal():
    from finishes import library

    def alter(keys, fac, metal=None, rough=None):
        for name in keys:
            a = library[name]
            library[name] = a._replace(
                rgb=tuple(v * fac for v in a.rgb),
                metal=a.metal if metal is None else metal,
                rough=a.rough if rough is None else rough,
            )

    alter(["alloy"], number("ALLOY", 0.837), number("FRACTION", 0.896), number("GRAIN", 0.106))
    alter(["recess"], 0.89, 0.682, 0.238)
    alter(["chrome", "bright"], number("CHROME", 0.647), 0.998, 0.072)
    alter(["surround"], 0.823, 1.0, 0.061)
    alter(["beltChrome"], 0.884, 0.995, 0.083)
    alter(["relay", "reflector", "facets", "reflectorFoil"], 0.814, 0.986, 0.071)
    alter(["tire", "flutes", "tireletter"], 0.733)
    alter(["tread"], 0.804)
    if os.getenv("BURNISH"):
        setup = number("BURNISH", 0.61)
        for keys, primary, fac in [
            (["alloy"], [0.798, 0.913, 1.078], 1.0),
            (["recess"], [0.713, 0.79, 0.931], 1.0),
            (["tire", "tireletter", "flutes"], [0.732, 0.805, 1.125], 1.0),
            (["tread"], [0.663, 0.779, 1.121], 1.0),
            (["beltChrome"], [1.175, 1.131, 1.188], 1.0),
            (["chrome", "bright"], [0.86, 0.975, 1.05], 1.0),
            (["caliper"], [1.0, 0.966, 0.998], 1.0),
        ]:
            for name in keys:
                a = library[name]
                val = np.array(a.rgb) * ((1.0 - setup) + setup * np.array(primary)) * fac
                library[name] = a._replace(rgb=tuple(val.clip(0.0, 1.0)))
        alter(["alloy"], 1.0, number("FRACTION", 0.946), number("GRAIN", 0.147))
        alter(["recess"], number("POCKET", 0.743), 0.752, 0.249)
        alter(["caliper"], 1.0, 0.076, 0.298)
        alter(["brake"], 1.23, 0.73, 0.252)
        alter(["tire", "flutes", "tireletter"], 1.0, 0.0, 0.286)
        alter(["tread"], 1.0, 0.0, 0.485)


def overcast():
    yard.sky = sky


def configure():
    overcast()
    outdoors = finishes.outdoors

    def setup(mode):
        outdoors("a" if mode == "c" else mode)
        if mode == "c":
            metal()

    finishes.outdoors = setup
    os.environ.setdefault("METAL", "c")
    os.environ.setdefault("ATMOSPHERE", "sky8b")
    os.environ.setdefault("CAMERA_PROP", "1")
    os.environ.setdefault("DIFFUSION", ".017")


def haze(mats):
    # Aerial perspective for objects at the distant end of the parking lot.
    # The total through each line segment uses an exponential extinction law.
    for k, m in mats.items():
        if m.get("haze"):
            continue
        m["haze"] = True
        tree = m.node_tree
        n = tree.nodes
        link = tree.links.new

        def node(name, x, y):
            a = n.new("ShaderNode" + name)
            a.location = (x, y)
            return a

        ray = node("LightPath", -662, 582)
        mult = node("Math", -408, 594)
        mult.operation = "MULTIPLY"
        link(ray.outputs["Ray Length"], mult.inputs[0])
        mult.inputs[1].default_value = -number("MIST", 0.00239)
        decay = node("Math", -185, 690)
        decay.operation = "EXPONENT"
        link(mult.outputs[0], decay.inputs[0])
        e = node("Emission", 66, 541)
        e.inputs["Color"].default_value = (0.218, 0.267, 0.373, 1.0)
        mix = node("MixShader", 339, 412)
        out = n["Material Output"]
        out.location = (577, 291)
        for inp in out.inputs[0].links:
            link(inp.from_socket, mix.inputs[2])
        link(decay.outputs[0], mix.inputs[0])
        link(e.outputs[0], mix.inputs[1])
        link(mix.outputs[0], out.inputs[0])
