"""Calibrated 4:3 phone camera model with a shared residual lens correction.
Points in millimeters, +X towards rear of vehicle, +Y towards passenger, +Z up.
"""

import numpy as np, cv2, json
from pathlib import Path
from dataclasses import dataclass
from math import cos, sin, pi

A = Path("atelier/real")
WORK = A / "work"
WIDTH, HEIGHT = 1440, 1080


def rotation(c):
    return cv2.Rodrigues(np.array(c[:3], dtype=np.float64))[0]


def position(c):
    return -rotation(c).T @ np.asarray(c[3:6])


def K(f, cx=720, cy=540):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]], np.float64)


def distort(xy, a, k):
    d = np.sum(xy * xy, axis=-1, keepdims=True)
    return xy * (1.0 + d * (a + k * d))


def project(c, P, nodist=False):
    c = np.asarray(c)
    p = np.asarray(P) @ rotation(c).T + c[3:6]
    q = p[..., :2] / p[..., 2:]
    if not nodist:
        q = distort(q, c[7], c[8])
    return q * c[6] * ([1.0, c[11]] if len(c) == 12 else 1.0) + c[9:11]


def depth(c, P):
    return np.asarray(P) @ rotation(c)[2] + c[5]


def rays(c, uv):
    p = (np.asarray(uv) - c[9:11]) / c[6]
    if len(c) == 12:
        p = p / [1.0, c[11]]
    q = p
    for _ in range(4):
        q = p + q - distort(q, c[7], c[8])
    return np.concatenate((q, np.ones_like(q[..., :1])), axis=-1) @ rotation(c)


def plane(c, uv, d=2, value=0):
    v = rays(c, uv)
    x = position(c)
    return x + v * ((value - x[d]) / v[..., d])[..., None]


def pose_from(eye, target, roll=0):
    z = np.array(target, dtype=float) - np.array(eye)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack((cos(roll) * x - sin(roll) * y, x * sin(roll) + y * cos(roll), z))
    return np.r_[cv2.Rodrigues(R)[0].ravel(), -R @ eye]


def load_cameras(name="cameras"):
    return {int(k): np.array(v) for k, v in json.load(open(A / f"{name}.json")).items()}


def load_points(name="points"):
    return {k: np.array(v) for k, v in json.load(open(A / f"{name}.json")).items()}


def circle(x, y, z, r, n=120):
    a = np.arange(n) * 2 * pi / n
    return np.stack((x + r * np.cos(a), y + 0 * a, z + r * np.sin(a)), 1)
