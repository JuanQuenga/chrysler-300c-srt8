"""Forward light transport for simultaneous fitting across indoor views.

Each light belongs to one physical row, window bank or bounce group. A scene
can emit individual OpenEXR light passes or use a measured set of gains.
There are no screens, photographs or camera masks in the lighting stage.
"""

from optics import *
import os


def name(o, large):
    a = o.name.split(".")[0]
    if a == "Indirect fill":
        x, y, z = o.location
        if x < -22:
            return "FarDoor"
        if y < -13 or y > 21:
            return "SideWindows" if y < 0 else "HighBay"
        if z > 5.0:
            return "Daylight"
        if z > 3.0:
            return "BackRow" if y < -1.12 or y > 2.0 else "FrontRow"
        return "Bounce"
    if a == "Diffuse skylight":
        x, y, z = o.location
        if z > 3.0:
            return "AisleLight" if y > 0.0 else "CoolLight"
        if z < 1.701:
            return "Window"
        return "SideLight"
    if a == "Continuous tube":
        from showroom import yaw

        x, y, z = o.location
        y = y * np.cos(yaw) - x * np.sin(yaw)
        return "PipeLight" if y > 0 else "Street"
    if a == "North light":
        return "Northern"
    if a == "Ceiling fill":
        return "Vault"
    return None


def gains(large):
    profile = os.getenv("HALL_PROFILE")
    if not profile:
        return {}
    file = Path(profile)
    if not file.exists():
        file = A / (profile + ".json")
    return json.loads(file.read_text())["warehouse" if large else "museum"]


def arrange(sc, rig, s, large):
    from daylight import mesh
    from showroom import yaw

    measure = os.getenv("LIGHT_BANKS")
    profile = os.getenv("HALL_PROFILE")
    setting = gains(large)

    def charge(key, o, m=None):
        if key is None:
            return
        if measure:
            if not sc.view_layers[0].lightgroups.get(key):
                sc.view_layers[0].lightgroups.add(name=key)
            o.lightgroup = key
        gain = setting.get(key, 1.0)
        if m is None:
            o.data.energy *= gain
        else:
            p = m.node_tree.nodes["Principled BSDF"]
            p.inputs["Emission Strength"].default_value *= gain
            if key in ("Tube", "Fixture") and os.environ.get("TUBE_SPEC"):
                # The room already has matching diffuse area lights. Its measured
                # luminous strips also act as the visible source for reflected light.
                # Adjust only the first specular lobe and leave the fitted diffuse
                # power and indirect levels unchanged.
                nt = m.node_tree

                def op(k, u, v):
                    a = nt.nodes.new("ShaderNodeMath")
                    a.operation = k
                    for j, val in enumerate([u, v]):
                        if isinstance(val, (float, int)):
                            a.inputs[j].default_value = val
                        else:
                            nt.links.new(val, a.inputs[j])
                    return a.outputs[0]

                ray = nt.nodes.new("ShaderNodeLightPath")
                glossy = op(
                    "MULTIPLY",
                    ray.outputs["Is Glossy Ray"],
                    op("LESS_THAN", ray.outputs["Ray Depth"], 1.5),
                )
                power = p.inputs["Emission Strength"].default_value
                extra = float(os.environ["TUBE_SPEC"]) - 1.0
                src = op("ADD", power, op("MULTIPLY", glossy, extra * power))
                nt.links.new(src, p.inputs["Emission Strength"])
                m.cycles.emission_sampling = os.environ.get("TUBE_MIS", "NONE")

    for o in rig.objects:
        if o.type == "LIGHT":
            charge(name(o, large), o)
    # Keep all opaque geometry in place. Split the emitter faces in order
    # to distinguish them in Cycles' light-group output.
    labels = (
        {"tube": "Tube", "vault": "Roof", "glazed walls": "Glass", "sky strip": "DaySky"}
        if large
        else {"hot": "Fixture", "clerestory": "Clerestory", "daylight": "West", "doorshine": "East"}
    )
    ids = np.array(s.ids)
    for k, key in labels.items():
        if not (ids == k).any():
            continue
        f = np.array([v for i, v in enumerate(s.cells) if ids[i] == k])
        j, rev = np.unique(f.ravel(), return_inverse=True)
        obj = mesh("Bank " + key, np.array(s.geom)[j].tolist(), rev.reshape(f.shape).tolist(), rig)
        m = s.mats[k]
        obj.data.materials.append(m)
        if not large:
            obj.rotation_euler[2] = yaw
        charge(key, obj, m)
    s.cells = [face for face, k in zip(s.cells, s.ids) if k not in labels]
    s.ids = [k for k in s.ids if k not in labels]


def shootpasses():
    from shoot import options, setup, place, b

    args = options()
    os.environ["LIGHT_BANKS"] = "1"
    stage = setup(args)
    sc = stage[0]
    r = sc.render
    r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    r.image_settings.color_depth = "16"
    r.image_settings.exr_codec = "ZIP"
    sc.cycles.use_denoising = False
    sc.cycles.sample_clamp_indirect = 780.0
    args.out.mkdir(exist_ok=True, parents=True)
    for i in args.views:
        f = args.out / f"{i:02}.exr"
        if f.exists():
            continue
        place(*stage, i, args)
        r.filepath = str(f.resolve())
        b.ops.render.render(write_still=True)
        print("Finished bank", i, flush=True)


if __name__ == "__main__":
    shootpasses()
