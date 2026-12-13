"""Pose of each wheel in the photographed parked position.

The left and right rim heights share the same axle. The negative rotations
are towards the car's right side in the X rear, Z-up coordinates.
"""

from forge import *
from wheelmatch import spec


# ET 25.5 mm. The friction faces sit behind the wheel mount by the hat
# height less the vented section thickness. Dimensions in the DBA catalogue.
def brake_face(rear):
    return 25.5 - (68.5 - 28.0 if rear else 58.5 - 32.0)


def setup(s, r, lift=False):
    yaw = 0.0 if lift or r else (-3.39 if s < 0 else -3.51)
    # Both upright measurements at the rear independently returned 1.51 deg.
    tilt = 0.0 if lift else (1.42 if r else 0.52)
    M = rot(Z, np.deg2rad(yaw)) @ rot(X, np.deg2rad(tilt * s))
    world = np.array(spec(r)) * [1.0, s, 1.0]
    return world, M


def pose(s, r, lift=False):
    o, M = setup(s, r, lift)
    return o, M @ np.column_stack([-s * X, Z, Y * s])
