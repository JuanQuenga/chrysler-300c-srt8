"""Development launcher for the two elevations and pavement profiles."""

import os, sys
import shoot, cladding, yard


def setup():
    import json
    from optics import A

    if os.getenv("WINTER_SETUP"):
        return
    os.environ["WINTER_SETUP"] = "1"
    for key, value in json.loads((A / "lighting9.json").read_text()).items():
        os.environ.setdefault(key, value)
    yard.buildings = cladding.buildings
    import paving

    yard.pavement = paving.road
    import bower, environs

    environs.winter = bower.winter
    import winterlight

    winterlight.configure()

    def buildings(rig, show):
        mats = cladding.buildings(rig, show)
        winterlight.haze(mats)
        return mats

    yard.buildings = buildings


if __name__ == "__main__":
    setup()
    shoot.run(shoot.options())
