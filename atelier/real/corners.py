"""Wheel sets. In the parked orbit each corner has its own clocking."""

from forge import *
import forging
import rubber
import stoppers
from wheelmatch import spec
from math import radians

PARK = {
    (-1, 0): (9.07, 5, 108, 9),
    (-1, 1): (48.14, 1, 38, 5),
    (1, 0): (-0.74, 3, -15.0, 7),
    (1, 1): (48.09, 4, 133.0, 9),
}
SHOP = {(1, 1): (-5.86, 4, 78.95, 9), (1, 0): (17.46, 3, 3.0, 7)}


def attach(m, side, rear, on_stand=False, detail=2):
    x, y, z = spec(rear)
    t = SHOP if on_stand and side > 0 else PARK
    a, s, c, j = t[side, rear]
    from alignment import pose

    origin, frame = pose(side, rear, on_stand)
    start = len(m.items)
    with m.move(frame, origin):
        forging.build(m, radians(a), s, radians(c), j)
        stoppers.build(m, side, rear, on_stand)
        ap = (
            [117.1, 223.4][rear]
            if on_stand
            else ({(-1, 0): 217.0, (-1, 1): 297.1, (1, 0): 98.9, (1, 1): 277.35}[side, rear])
        )
        rubber.build(m, radians(ap), z, detail, frame[2], True)
    for p in m.items[start:]:
        p.group += (" rear " if rear else " front ") + ("LH" if side < 0 else "RH")


def build(m, shop=False):
    for s in [-1, 1]:
        for r in [0, 1]:
            attach(m, s, r, shop)


if __name__ == "__main__":
    from quick import read_model

    m = Model()
    for r in [0, 1]:
        attach(m, -1, r, True)
    m.save(WORK / "wheel.pkl")
    m.audit()
