"""Alternate setup for eight independent photographs of a black C-X-48.
Body panels deliberately unchanged. Remove the front tag holder, adjust
wheel pose for this stationary car and use its glass and paint finishes.
"""

from quick import *
from dekmeasure import moved, orientation
from finishes import mat
from alignment import setup
import sys

params = np.array([-0.88496, 0.64238, 1.78384, 6.95265, 8.31594])
clock = {(-1, 0): 2.54, (-1, 1): 11.15, (1, 0): 28.5, (1, 1): 11.99}


def pose(s, r):
    return orientation(r, s, params)


def parked(src):
    m = moved(src, params, clock, False)
    # Two witness marks left by the removed plate bracket. They are
    # independent checks on depth and do not change the master body.
    from nose import bumper

    with m.group("Plate fastener collars"):
        for y, z in [(83.8, 394.47), (-93.4, 393.57)]:
            p = bumper(y, z)
            n = unit(cross(bumper(y, z + 0.1) - p, bumper(y + 0.1, z) - p))
            m.spin(
                "zinc",
                p,
                n,
                [
                    (4.92, -0.24),
                    (4.78, 0.26),
                    (3.97, 0.52),
                    (3.53, 0.47),
                    (3.15, 0.21),
                    (3.02, 0.164),
                ],
                36,
                n,
            )
            m.cylinder("black", p, n, 3.24, 0.224, 36, 0.062)
    # Painted handles on the black car. The red 2010 car has bright pulls.
    for part in m.items:
        if " handle " in part.group and part.mat in ("chrome", "satin") and len(part.v) > 103:
            part.mat = "red"
    return m


def colors():
    mat("red", "Brilliant Black Crystal pearl", "16171b", 0.42, 0.263, 0.94, 0.026)
    mat("return", "Black edge paint", "101114", 0.42, 0.283, 0.42, 0.091)
    mat("shade", "Black recess paint", "09090d", 0.31, 0.361, 0.19, 0.145)
    mat("gap", "Panel joint", "09090b", 0.08, 0.46)
    mat("trim", "Black appliqué", "111114", 0.2, 0.23, 0.76, 0.1)


def commit(tag):
    old = A / "macro-cameras.json"
    data = json.loads(old.read_text())
    data.update(json.loads((WORK / (tag + ".json")).read_text()))
    old.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "install":
        commit(sys.argv[2])
    else:
        parked(sys.argv[1]).save(WORK / (sys.argv[2] + ".pkl"))
