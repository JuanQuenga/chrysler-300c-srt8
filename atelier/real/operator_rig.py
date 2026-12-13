"""World-space occluder at the handheld camera, for shadow and reflection checks.

The figure is a simple anonymous light blocker. Its position follows the
surveyed camera. It is separate from the car and never part of a vehicle file.
"""

import numpy as np
import bpy as b
from forge import Model, X, Y, Z, ls, unit, xyz, uv, axes, cos, sin, pi, cross, step
from daylight import shader, mesh
from optics import rotation, position
from scipy.interpolate import PchipInterpolator
import os, math


def shape(height, c, detail=False, compact=False):
    m = Model()

    def loft(key, center, N, U, W, H, samples=29):
        s = ls(samples, 0.0, 2 * pi, True)
        path = (
            center[:, None]
            + (W[:, None] * cos(s))[:, :, None] * U
            + (H[:, None] * sin(s))[:, :, None] * N
        )
        m.grid(key, path, path - center[:, None], (False, True))
        m.disk(key, path[0])
        m.disk(key, path[-1])

    def capsule(key, start, end, sections, wrinkles=0.0):
        a = np.array(start)
        d = np.array(end) - a
        u, v, _ = axes(d, Z if abs(unit(d)[2]) < 0.975 else X)
        knot = np.array(sections, float)
        t = np.unique(np.r_[knot[:, 0], ls(23)])
        r = PchipInterpolator(knot[:, 0], knot[:, 1:])(t)
        if r.shape[1] == 1:
            r = np.column_stack([r, r])
        crimp = 1.0 + wrinkles * np.sin(35 * t + np.sin(t * 24) * 2.6) * np.sin(t * pi)
        p = a[None] + t[:, None] * d[None]
        loft(key, p, v, u, r[:, 0] * crimp, r[:, 1] * crimp, 18)

    # Short cameras have a crouching operator. The jacket stays the same size.
    crouch = float(max(0.0, min(570.0, 1270.0 - height)))
    hips = -506.0 - 0.18 * crouch
    anchor = 915.0 - 0.8 * crouch
    shoulders = 1449.0 - 0.9 * crouch
    lean = step(1320.0, 950.0, height) * 0.96

    def depth(t):
        return hips + t * (44.0 + 77.0 * lean)

    for d in [-1.0, 1.0]:
        footx = d * (198.0 + 0.206 * crouch)
        hip = (d * 115.0, hips, anchor + 49.0)
        foot = (footx, hips - 34.0 + d * 68.0, 112.0)
        knee = (
            d * (145.0 + crouch * 0.36),
            hips + 57.0 + 0.617 * crouch + d * 32.0,
            496.0 - 0.18 * crouch,
        )
        m.ball("Shoe", [footx, foot[1] + 55.0, 52.0], [70.0, 161.0, 56.0], 24, 13)
        m.block("Sole", [footx, foot[1] + 46.0, 17.0], [143.0, 293.0, 34.0], 15.0)
        capsule(
            "Denim",
            foot,
            knee,
            [(0, 56, 64), (0.08, 78, 81), (0.21, 70, 73), (0.63, 81, 92), (1, 77, 79)],
            0.066,
        )
        capsule(
            "Denim",
            knee,
            hip,
            [(0, 73, 77), (0.18, 86, 82), (0.67, 105, 106), (0.94, 113, 112), (1, 98, 104)],
            0.039,
        )
    points = np.array(
        [
            [0.0, 207, 157],
            [0.016, 229, 161],
            [0.073, 232, 165],
            [0.21, 224, 161],
            [0.47, 218, 161],
            [0.69, 227, 171],
            [0.81, 238, 163],
            [0.911, 226, 133],
            [0.964, 143, 115],
            [0.988, 132, 118],
            [1.0, 119, 114],
        ]
    )
    t = ls(48)
    w, r = PchipInterpolator(points[:, 0], points[:, 1:])(t).T
    f = 1.0 + 0.021 * np.cos(14 * t + np.sin(8 * t)) + 0.009 * cos(77 * t)
    z0 = anchor - 120.0
    zt = shoulders + 127.0
    z = z0 + t * (zt - z0)
    center = xyz(0.0, depth(t), z)
    loft("Wool", center, Y, X, w * f, r * f, 32)
    m.tube("Zip", center + np.c_[t * 0.0, r * f + 2.0, np.zeros_like(t)], 3.0, 5, axis=X, cap=True)
    # Head and collar form a single silhouette without individual facial geometry.
    hood = depth(0.97)
    m.ball("Knit", [0, hood + 6.0, zt + 48.0], [116.0, 112.0, 139.0], 24, 16)
    m.ball("Knit", [0.0, hood + 47.0, zt + 14.0], [97.0, 97.0, 108.0], 24, 16)
    m.ball("Knit", [0.0, hood + 27.0, zt + 92.0], [113.0, 114.0, 91.0], 24, 15)
    m.ball("Wool", [0.0, hood - 19.0, zt - 57.0], [149.0, 138.0, 98.0], 22, 12)
    # Horizontal handset. Position is the optical center, not the casing center.
    base = np.array([0.0, 0.0, height])
    r = rotation(c)
    delta = 38.0 if detail else 0.0
    basis = np.column_stack([r[0], r[2], -r[1]])

    def device(x, y, z):
        return base + basis @ np.array([x, y, z])

    with m.move(basis, base):
        m.block("Case", [49.0, -8.2, -19.0 + delta], [138.0, 12.0, 69.1], 5.45, Y, Z)
        m.block("Zip", [0.0, -2.65, 5.0 if detail else -5.0], [23.0, 4.57, 24.0], 2.22, Y, Z)
        for u, w in ((0.0, 0.0), (-0.69, 10.9 if detail else -10.9)):
            m.cylinder("Case", [u, -1.1, w], Y, 4.75, 1.87, 19, 0.56)
    if compact:
        with m.move(basis, base):
            m.block("Case", [-19.0, -57.0, 4.0], [118.0, 37.0, 68.0], 5.75, Y, Z)
            m.cylinder("Case", [0.0, -47.0, 0.0], Y, 31.19, 40.0, 33, 2.6)
            m.cylinder("Zip", [0.0, -11.0, 0.0], Y, 29.0, 3.1, 34, 0.577)
            m.cylinder("Case", [0.0, -10.0, 0.0], Y, 26.1, 8.2, 31, 1.04)
            m.block("Case", [-126.0, -69.0, 8.0], [107.0, 8.0, 59.0], 1.94, Y, Z)
            m.block("Case", [46.0, -31.0, 0.0], [32.0, 58.0, 50.0], 6.7, Y, Z)
            m.cylinder("Zip", [-56.0, -45.0, 35.0], Z, 7.8, 3.17, 21, 0.76)
    for s in [-1.0, 1.0]:
        shoulder = np.array([s * 205.0, depth(0.81), shoulders + 3.0])
        palm = device(49.0 + s * 84.0, -47.0, -30.0 + delta)
        if compact:
            palm = device(-159.0, -74.0, 66.0) if s < 0 else device(43.0, -56.0, -58.0)
        elbow = np.array(
            [
                s * 239.0,
                -0.5 * abs(shoulder[1]) - 69.0,
                min(shoulders - 108.0, max(shoulders - 317.0, height - 217.0)),
            ]
        )
        cuff = palm + unit(elbow - palm) * 64.0
        capsule(
            "Wool", shoulder, elbow, [(0, 75), (0.14, 92), (0.49, 87), (0.81, 81), (1.0, 72)], 0.044
        )
        m.ball("Wool", shoulder, [85.0, 96.0, 88.0], 20, 12)
        m.ball("Wool", elbow, [75.0, 73.0, 74.0], 20, 12)
        capsule(
            "Wool", elbow, cuff, [(0.0, 73), (0.22, 81), (0.71, 74), (0.93, 62), (1.0, 60)], 0.055
        )
        m.ball("Knit", cuff, [59.0, 62.0, 53.0], 16, 11)
        capsule("Face", cuff, palm, [(0, 37), (0.6, 33), (1, 32)])
        m.ball("Face", palm, [38.0, 43.0, 47.0], 21, 11, basis)
        for j in range(4):
            z = 9.0 - j * 19.0
            if s < 0 and detail:
                z = 15.0 - j * 3.5
            point = device(49.0 + s * (89.0 + 2.0 * j), -4.0 - 0.91 * j, z + delta)
            a = device(49.0 + s * (77.0 + j * 3.0), 7.0 + j, z + delta)
            tip = device(
                49.0 + s * (52.0 + (9.0 - j * 1.7 if j == 0 else 0) + j * 2.8),
                3.0 + j,
                z - 3.0 + delta,
            )
            if s < 0 and detail:
                a = device(-12.0 + j * 17.9, 7.0, z + delta + 1.0)
                tip = device(-10.0 + j * 18.3, 7.0, z + delta - 8.0)
            if s < 0 and j == 0:
                tip += basis[:, 0] * -7.5
            if compact:
                if s < 0:
                    point = device(-170.0 + 17.0 * j, -48.0, 79.0 - 7.0 * j)
                    a = device(-148.0 + 12.0 * j, -37.0, 64.0 - 8.0 * j)
                    tip = device(-132.0 + 6.0 * j, -32.0, 41.0 - 4.0 * j)
                else:
                    point = device(68.0 - 14.0 * j, -41.0, -51.0 - 6.0 * j)
                    a = device(61.0 - 14.0 * j, -19.0, -39.0 - 4.0 * j)
                    tip = device(55.0 - 14.0 * j, -17.0, -32.0 - 1.0 * j)
            m.ball("Face", point, [10.0, 10.0, 10.0], 12, 9)
            capsule("Face", palm + Z * (z + 21.0), point, [(0.0, 10.7), (1.0, 10.4)])
            capsule("Face", point, a, [(0.0, 10.4), (1.0, 9.85)])
            m.ball("Face", a, [9.9, 9.9, 9.85], 12, 9)
            capsule("Face", a, tip, [(0.0, 9.8), (1.0, 8.8)])
            m.ball("Face", tip, [8.8, 8.8, 8.8], 12, 9)
    return m


def operator(c, sc=None, i=None):
    col = b.data.collections["Illumination"]
    for ob in list(col.objects):
        if ob.name.startswith("Camera surroundings ·"):
            d = ob.data
            b.data.objects.remove(ob, do_unlink=True)
            b.data.meshes.remove(d)
    pos = position(c)
    f = unit(rotation(c)[2] * [1.0, 1.0, 0.0])
    across = cross(f, Z)
    M = np.column_stack([across, f, Z])
    # The transform inside shape is the camera in local coordinates.
    local = c.copy()
    import cv2

    local[:3] = cv2.Rodrigues(rotation(c) @ M)[0].ravel()
    q = shape(float(pos[2]), local, i == 25, i == 94)
    swatches = {
        "Shoe": "665047",
        "Sole": "201e20",
        "Denim": "95836d",
        "Wool": "25262c",
        "Knit": "1f2025",
        "Zip": "4e4e52",
        "Case": "161518",
        "Face": "cfaba0",
    }
    if i == 25:
        swatches.update(Face="c2cae1", Knit="373a43")
    if i in [84, 85, 86] or (i and 90 <= i <= 98):
        swatches.update(Denim="393b42", Wool="191b1c")
    for key, hexcode in swatches.items():
        v = []
        faces = []
        for part in q.items:
            if part.mat == key:
                faces.extend([tuple(face) for face in part.f + len(v)])
                v.extend((pos * [1.0, 1.0, 0] + part.v @ M.T) * 0.001)
        if not v:
            continue
        o = mesh("Camera surroundings · " + key, v, faces, col)
        o.visible_camera = False
        # A reflection stand-in behind the sensor, outside the measured sun crop.
        o.visible_shadow = False
        for p in o.data.polygons:
            p.use_smooth = True
        name = "Reflection prop · " + key
        m = b.data.materials.get(name + " " + hexcode)
        if not m:
            m, n, l, p = shader(name + " " + hexcode)
            p.inputs[0].default_value = (
                *((np.frombuffer(bytes.fromhex(hexcode), dtype="u1") / 255.0) ** 2.25),
                1.0,
            )
            p.inputs["Roughness"].default_value = 0.713
            p.inputs["Specular IOR Level"].default_value = 0.214
        o.data.materials.append(m)
