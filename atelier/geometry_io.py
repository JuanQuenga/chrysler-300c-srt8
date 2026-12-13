from pathlib import Path
import numpy as np, trimesh as tm


def read(source):
    scene = tm.load_scene(source, process=False)
    for node in scene.graph.nodes_geometry:
        xf, key = scene.graph[node]
        m = scene.geometry[key]
        if not np.allclose(xf, np.eye(4)):
            m = m.copy().apply_transform(xf)
        t = m.visual.material
        rgb = t.baseColorFactor / 255 if t.baseColorFactor is not None else np.ones(4)
        yield (
            key,
            t.name,
            (m.vertices[:, [0, 2, 1]] * np.array([1, -1, 1]) * 1000).astype("f"),
            m.faces.astype("i"),
            (m.vertex_normals[:, [0, 2, 1]] * np.array([1, -1, 1])).astype("f"),
            (rgb, t.metallicFactor, t.roughnessFactor),
        )


def cast_scene(source, omit=()):
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh

    scene = EmbreeScene()
    objects = []
    for key, name, v, f, n, p in read(source):
        if name not in omit:
            objects.append(TriangleMesh(scene, v, f))
    return scene, objects
