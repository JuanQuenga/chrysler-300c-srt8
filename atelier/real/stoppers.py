"""SRT8 four-piston calipers, vented rotor rings, hats and pads."""

from forge import *
from sheet import *
from forging import ring, polar, rad, turn
from emblem import flat, emboss, lettering
from fascia import band


def brake_surface(m, r, depth, thick):
    i = 97.0 if r > 177 else 103.0
    a = depth
    b = depth - thick
    p = np.zeros(3)
    # Individual behind-face vanes complete the open annular channel.
    for j in ls(50, 0, 2 * pi, True):
        u = ring(r - 5.36, (a + b) / 2, j)
        with m.move(rot(Z, j + 0.16), u):
            m.block("brake", [0.0, 0.0, 0.0], [8.93, 4.43, thick - 14.0])
    # the hat surrounds the wheel's mounting face
    m.spin(
        "darksteel",
        p,
        Z,
        [
            (0.0, 25.26),
            (72.0, 25.25),
            (80.0, 21.0),
            (85.0, 13.0),
            (88.0, a + 5.0),
            (92.0, a + 1.6),
            (i + 2, a - 0.2),
            (i + 3, a - 4.0),
            (i + 1, b - 3.0),
        ],
        70,
        -1,
    )
    m.cylinder("steel", [0, 0, b - 39], Z, 50, 51.0, 48, 1.0)
    for h in [i + 5, i + 7, r - 2.4, r - 4]:
        m.tube("steel", ring(h, a, ls(144, 0, pi * 2, True)), 0.124, 4, True, axis=Z)


@lru_cache(maxsize=1)
def rings():
    import trimesh

    file = A / "cad/SRT8-rings.glb"
    if not file.exists():
        import cad_drive

        cad_drive.run(4)
    source = trimesh.load_scene(file, process=False)
    baked = {}
    for node in source.graph.nodes_geometry:
        pose, key = source.graph[node]
        arc = source.geometry[key]
        # Preserve vertex shading normals through the Y-up to Z-up rotation.
        n = np.asarray(arc.vertex_normals) @ pose[:3, :3].T
        v = np.asarray(arc.vertices) @ pose[:3, :3].T + pose[:3, 3]
        v = v[:, [0, 2, 1]] * [1000.0, -1000.0, 1000.0]
        n = n[:, [0, 2, 1]] * [1.0, -1.0, 1.0]
        baked[node] = v, n, np.asarray(arc.faces)
    return baked


def native(m, side, rear, lift):
    from wheelmatch import spec

    name = ("Rear" if rear else "Front") + " ring " + ("LH" if side < 0 else "RH")
    v, n, f = rings()[name]
    from alignment import pose, brake_face

    world, frame = pose(side, rear)
    v = (v - world) @ frame
    n = n @ frame
    # The positions of the spokes and slots on the lift differ from the lot.
    if lift and side > 0:
        from corners import PARK, SHOP

        phase = SHOP[side, rear][0] - PARK[side, rear][0]
        M = rot(Z, rad(phase))
        v = v @ M.T
        n = n @ M.T
    z = brake_face(rear)
    r = norm(v[:, :2])
    g = (r >= (108.0 if rear else 101.0)) & (r <= (171.0 if rear else 176.0)) & (v[:, 2] > z - 1.42)
    slot = np.all(g[f], 1) & (v[f, 2].mean(axis=1) < z - 0.17)
    assert slot.sum() > 30
    for mask, mat in [(slot, "brakePad"), (~slot, "brake")]:
        ids, ii = np.unique(f[mask], return_inverse=True)
        m.raw(mat, v[ids], n[ids], ii.reshape(-1, 3))


def build(m, side, rear, lift=False):
    from alignment import brake_face

    r, w = (175.0, 28.0) if rear else (180.0, 32.0)
    d = brake_face(rear)
    theta = (pi if rear else 0.0) + rad(31.5 if rear else 3.4)
    if side > 0:
        theta = pi - theta
    with m.group("Rotor carrier"):
        brake_surface(m, r, d, w)
    with m.group("SolidCraft annulus"):
        native(m, side, rear, lift)
    with m.group("Brembo caliper"):
        from castings import assembly

        with m.move(rot(Z, theta)):
            assembly(m, r, d, w)
