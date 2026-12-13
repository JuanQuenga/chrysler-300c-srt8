"""Rebuild secondary comparisons in the original, frozen scene for each round."""

import os, sys, subprocess
from pathlib import Path
import argparse


def aux(num, selection=(), threads=12):
    A = Path("atelier/real")
    W = A / "work"
    src = W / f"r{num}/source"
    if not src.is_dir():
        src = A
    state = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join((str(src), str(A))),
        PEARL_RESUME="1",
    )

    def run(module, log, args, setting=""):
        env = {**state, **dict(k.split("=", 1) for k in setting.split())}
        print(module, args, flush=True)
        with (W / (log + ".log")).open("a") as f:
            subprocess.run(
                [sys.executable, "-u", str(src / (module + ".py")), *args.split()],
                env=env,
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )

    model = f"r{num}"
    for base, sub, ids, flags, setting in [
        (
            "mac",
            model,
            [25, 26],
            "--env mall_parking_lot --lot --context --gain .93 --sun 9.45 --exp .04 --solar-disk .016 --size 1656 --samples 23",
            "PEARL=f",
        ),
        (
            "shop",
            f"rack{num}",
            [48, 53, 60, 61],
            "--garage --gain 2.1 --transform AgX --exp -1.84 --gamma 1.26 --samples 21",
            "",
        ),
        (
            "blue",
            f"press{num}",
            [71, 72, 73, 74, 75, 76],
            "--env mall_parking_lot --press --gain .91 --exp .0 --context --samples 25 --size 1656 --adaptive .021",
            "",
        ),
        (
            "showroom",
            f"black{num}f",
            list(range(90, 99)),
            "--dekalb --env mall_parking_lot --gain 1 --exp 0 --size 1512 --samples 21 --adaptive .023",
            "TUBES=376 GLOSS=.046 MIRROR_ROUGHNESS=.013 SCATTER=.047 CLAMP=441 BLUR_SPEC=.018 ROW_END=10.02 TUBE_W=.041 SPECULAR=1 ABS_RED=.815 TRANS=.174 BLUEABS=.051",
        ),
    ]:
        if num >= 8 and base == "mac":
            flags = "--env mall_parking_lot --lot --context --gain .796 --sun 10.48 --exp .04 --solar-disk .0102 --size 1728 --samples 30 --adaptive .022"
            setting = ""
        if num >= 8 and base == "showroom":
            flags = "--dekalb --env mall_parking_lot --gain 1 --exp 0 --size 1680 --samples 25 --adaptive .022"
            setting = "TUBES=199 GLOSS=.037 MIRROR_ROUGHNESS=.011 SCATTER=.0134 CLAMP=441 BLUR_SPEC=.018 ROW_END=10.02 TUBE_W=.0159 SPECULAR=1 ABS_RED=.797 TRANS=.174 BLUEABS=.051 PROJECTION=1 EBONY=1 SHOW_SPILL=.717 FINE_FLAKE=.025 SOFT_FLAKE=.034 WARM_FLAKE=1.59 BODY_TONE=2.068 ROW_PLUS=2.869 ORANGE=.572 SPECULAR_FRACTION=.947 GALLERY=1 AISLE=445 FILL=.93 PLATED=1 CAMERA_PROP=1 END_LIGHT=1.02 FAR_LIGHT=4.8 TIRE_UP=2.093 SILVERING=.988 SHIELD=.061 DOOR_LIGHT=.925 BAY_EXPOSURE=.129 WING_ROW=386 ROOF_SKY=4.63 SKY_THROUGH=376 WING_TUBE=86 WING_WALL=1.98 WING_Z=4.181 WING_FAR=-3.511 WING_CLOSE=-.757 EXHIBITS=1 WING_FILL=.84 ROOF_BAND=.239 DIFFUSION=.073 RESIN=.027 RECESS_BLUR=.052"
        if num >= 9 and base == "showroom":
            import json

            setting = " ".join(
                k + "=" + v for k, v in json.loads((src / "showroom9.json").read_text()).items()
            )
        if num >= 9 and base == "mac" and (W / (model + "-solar.json")).exists():
            setting = "SUBPIXELS=auto SUN_DUP=2 SUN_SAMPLES=144"
        if selection and base not in selection:
            continue
        dest = base + str(num)
        if sub != model and not (W / (sub + ".pkl")).is_file():
            if base == "shop":
                run("make", sub, sub + " --shop --no-glb")
            elif base == "blue":
                run("press", sub, model + " " + sub)
            else:
                run("dekalb", sub, model + " " + sub)
        missing = " ".join(str(i) for i in ids if not (W / dest / f"{i:02}.png").is_file()).split()
        batches = [(missing, flags, setting)]
        if num >= 8 and base == "showroom":
            batches = [
                ([k for k in missing if int(k) in group], flags + more, setting + extra)
                for group, more, extra in [
                    ([90, 91, 92, 93, 95, 96], "", ""),
                    ([97, 98], "", ""),
                    ([94], " --samples 40", " GRAIN_BLACK=1."),
                ]
            ]
        if num >= 9 and base == "showroom":
            setup = " ".join(
                k + "=" + v for k, v in json.loads((src / "warehouse9.json").read_text()).items()
            )
            batches[1] = (batches[1][0], batches[1][1], setup)
        for collection, mode, cfg in batches:
            for j in range(0, len(collection), 4):
                views = " ".join(collection[j : j + 4])
                run(
                    "shoot",
                    dest,
                    f"{sub} {W / dest} --views {views} --linear --fixed --cards 0 --threads {threads} "
                    + mode,
                    cfg,
                )
    from supplement import aux

    aux(num, loud=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("round", type=int)
    p.add_argument("selection", nargs="*")
    p.add_argument("--threads", type=int, default=12)
    opts = p.parse_args()
    aux(opts.round, opts.selection, opts.threads)
