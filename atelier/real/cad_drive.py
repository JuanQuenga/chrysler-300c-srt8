"""Construct the slotted annuli as native revolved and cut SolidCraft bodies.
Each friction ring is centred on the photographed axle, not on a rim edge.
"""

import solidcraft as sc
from pathlib import Path
import numpy as np, json, sys, time, math
from wheelmatch import spec
from alignment import setup, pose, brake_face
from optics import A, WORK

CAD = (A / "cad").resolve()
CAD.mkdir(exist_ok=True)


# Envelope tests use independent nominal controls, in the car's world frame.
# Only the visual appearance and mounting geometry are represented.
def geometry(rear, s):
    x, y, z = spec(rear)
    diameter, t, hole = (350.0, 28.0, 103.0) if rear else (360.0, 32.0, 97.0)
    d = brake_face(rear)
    o, M = setup(s, rear)
    axis = M[:, 1] * s
    cen = o + d * axis
    r = diameter * 0.5
    # Analytic extrema of the section rotated about the steered axle.
    radii = np.array([r - 1.25, r, r, r - 1.18])
    depths = np.array([0.0, -1.28, -t + 1.14, -t])
    a = np.sqrt(1.0 - axis**2)
    z = cen + np.outer(depths, axis)
    lo = (z - np.outer(radii, a)).min(0)
    hi = (z + np.outer(radii, a)).max(0)
    label = ("Rear" if rear else "Front") + " ring " + ("LH" if s < 0 else "RH")
    return label, cen, axis, lo, hi, diameter * 0.5, t, hole


def check(d, rear, s, slotted=True):
    label, cen, axis, lo, hi, r, t, inner = geometry(rear, s)
    row = d.cmd.inspect.measure(bodies=[label])["bodies"][0]
    box = row["bbox"]
    err = np.max(np.abs(np.array([box["min"], box["max"]]) - [lo, hi]))
    print(
        "verify",
        label,
        "closed",
        row["closed"],
        "box delta",
        round(err, 5),
        "faces",
        row["faces"],
        flush=True,
    )
    assert row["closed"] and err < 0.022 and row["faces"] >= (40 if slotted else 10)
    return row


def cutaxes(c, B):
    return dict(origin=c.tolist(), x_dir=B[:, 0].tolist(), y_dir=B[:, 1].tolist())


def ring(d, rear, s, slotted=True):
    label, c, axis, lo, hi, r, t, i = geometry(rear, s)
    # Sketch vertical section in the radial and axial coordinates. Rotation
    # around its local Y axis leaves the exact 32/28 mm air gap envelope.
    q = d.cmd
    o, B = pose(s, rear)
    q.sketch.create(
        plane=dict(origin=c.tolist(), x_dir=(-s * B[:, 0]).tolist(), y_dir=axis.tolist()),
        name=label + " section",
    )
    profile = [
        [i, -1.14],
        [i + 1.4, 0],
        [r - 1.25, 0],
        [r, -1.28],
        [r, -8.04],
        [r - 0.64, -8.65],
        [r - 9.12, -8.65],
        [r - 9.12, -t + 8.26],
        [r - 0.71, -t + 8.26],
        [r, -t + 7.62],
        [r, -t + 1.14],
        [r - 1.18, -t],
        [i + 1.2, -t],
        [i, -t + 1.2],
    ]
    q.sketch.line(points=profile, closed=True, infer=False)
    q.sketch.finish()
    q.solid.revolve(sketch=label + " section", axis="y", body_name=label, name=label + " lathe")
    check(d, rear, s, False)
    if slotted:
        q.sketch.create(plane=cutaxes(c + axis * 1.0, B), name=label + " grooves")
        # The eight oblique slots turn with the wheel. One station in each
        # macro photograph gives the rotational phase relative to a lug.
        from corners import PARK

        clock = PARK[s, int(rear)][0] + (16.21 if rear else 6.99)
        # Slot lines traced in polar projections of both service-bay shots.
        outer, inner, spread = (169.5, 127.85, 30.08) if rear else (174.25, 127.3, 28.31)

        def polar(a, r):
            t = math.radians(a)
            return [math.cos(t) * r, math.sin(t) * r]

        for k in range(8):
            theta = clock + 45 * k
            q.sketch.slot.center_to_center(
                p0=polar(theta + spread, inner), p1=polar(theta, outer), width=2.58, connect=False
            )
        q.sketch.finish()
        q.solid.extrude(
            sketch=label + " grooves",
            distance=2.37,
            direction="negative",
            operation="cut",
            targets=[label],
            name=label + " slot relief",
        )
        check(d, rear, s, True)
    q.appearance.assign(
        bodies=[label],
        color="#837e76",
        pbr=dict(metallic=0.831, roughness=0.326, dielectric_ior=1.5),
    )


def design(d, limit=4):
    assert not d.inspect_design(measure=False, sketches=False)["bodies"]
    for side, rear in [(-1, 0), (-1, 1), (1, 0), (1, 1)][:limit]:
        ring(d, rear, side)


def run(limit):
    with sc.headless(allow_paths=[str(CAD)]) as d:
        design(d, limit)
        path = CAD / "SRT8-rings"
        d.cmd.file.save(path=str(path.with_suffix(".sc")), overwrite=True)
        d.cmd.file.export(path=str(path.with_suffix(".glb")), quality="fine", overwrite=True)
        d.cmd.file.export(path=str(path.with_suffix(".step")), overwrite=True)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
