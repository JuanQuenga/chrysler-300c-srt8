"""Mixed SolidCraft assembly with native rotors and named polygon panels.

The import already carries meter units and glTF axes. The four SolidCraft
bodies are modeled independently in millimeters and tested on their own.
"""

import sys
from pathlib import Path

import solidcraft as sc

from cad_drive import design
from quick import read_model, WORK


def build(src, dest):
    folder = WORK.resolve()
    partial = folder / "300C-panels.glb"
    model = read_model(src)
    model.items = [p for p in model.items if not p.group.startswith("SolidCraft annulus")]
    count = sum(1 for _ in model.scene())
    print("Panel and detail meshes", count)
    model.glb(partial)
    del model
    dest = Path(dest).resolve()
    with sc.headless(allow_paths=[str(folder), str(dest.parent)]) as d:
        design(d)
        report = d.cmd.file.insert_mesh(
            path=str(partial), up="y", origin=False, name="300C SRT8 · body and trim"
        )
        print("Imported", list(report))
        for name, yaw, pitch in [
            ("Grille quarter", 0.82, 0.175),
            ("Profile", 0.0, 0.04),
            ("Trunk quarter", -0.83, 0.21),
        ]:
            camera = dict(
                target=[2499.0, 0.0, 714.0],
                yaw=yaw,
                pitch=pitch,
                distance=8550.0,
                fov=0.433,
                up="z",
            )
            d.cmd.view.save(name=name, camera=camera)
            if name == "Grille quarter":
                d.cmd.view.set_home(camera=camera)
                d.cmd.view.apply(view=name)
        d.cmd.file.save(
            path=str(dest), overwrite=True, cache=False, preview=False, compression="compact"
        )
    print("Saved", dest.name)
    with sc.headless(str(dest), allow_paths=[str(dest.parent)]) as d:
        state = d.inspect_design(measure=False, sketches=False)
        print("Reopened", len(state["bodies"]), "bodies")
        if len(state["bodies"]) != 4 + count:
            raise ValueError("Missing bodies after import")


if __name__ == "__main__":
    build(*sys.argv[1:])
