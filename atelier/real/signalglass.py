"""Amber corner reflex prisms and fog lamps.
Dye transmission is applied separately, at the covering lens.
"""

import os
from liproll import param


def adjust(key, p, rgb, metal, rough, coat, coatR):
    inside = os.environ.get("SHOWROOM") == "1"
    if key in ("sideEdge", "amberPrism", "sideBulb", "orange", "amber"):
        tone = param("MARKER_G", 1.0)
        dye = {
            "amberPrism": (0.988, 0.323, 0.009),
            "sideEdge": (0.72, 0.141, 0.005),
            "sideBulb": (0.987, 0.232, 0.013),
            "orange": (0.773, 0.194, 0.005),
            "amber": (0.94, 0.37, 0.026),
        }
        g = param("MARKER_LIGHT", 0.054 if inside else 0.094)
        color = dye[key]
        rgb = (color[0], color[1] * tone, color[2])
        metal = param("MARKER_PLATE", 0.496)
        if key == "sideBulb":
            metal = 0.456
        # Unresolved return from the metallized cells at the back of the lens.
        # The large triangular prisms still reflect the actual environment.
        p.inputs["Emission Color"].default_value = (*rgb, 1.0)
        p.inputs["Emission Strength"].default_value = (
            g
            * {
                "amberPrism": 1.04,
                "sideEdge": 0.45,
                "sideBulb": 0.69,
                "orange": 0.46,
                "amber": 0.81,
            }[key]
        )
        rough = param("MARKER_FROST", 0.135)
        coat = 0.5
        coatR = 0.062
    if key == "beamEdge":
        # The perimeter of a moulded lens looks milky only over the polished edge.
        v = param("H10_RIM", 0.731 if not inside else 0.521)
        rgb = (v, v * 0.982, v * 0.929)
        metal = 0.185
        rough = 0.315
        coat = 0.717
        coatR = 0.091
    if key == "fogRibs":
        f = param("H10_BARREL", 0.672)
        rgb = tuple(v * f for v in rgb)
        rough = 0.254
        metal = 0.636
    if key == "reflectorFoil":
        rough = param("H10_ROUGH", 0.134)
    return rgb, metal, rough, coat, coatR
