# Building the checkpoint

[Back to the model](../README.md) · [Measurement sheet](../dimensions.md) · [All five public comparisons](gallery/README.md) · [Source credits](../CREDITS.md)

The quickest way to see the car is to download the [offline HTML viewer](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/Chrysler-300C.html) and open it locally. Everything below is for changing or evaluating the model.

## Rebuild the geometry

Tested on Linux x86-64 with CPython 3.11. Use the pinned Python environment for the car. Install the general-purpose [autometrology](https://github.com/JuanQuenga/autometrology) CLI in its own environment if you want to re-fit the public cameras. The generator itself requires no network services or photo inputs.

```sh
git clone https://github.com/JuanQuenga/chrysler-300c-srt8.git
cd chrysler-300c-srt8
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
atelier/real/run fenderform
atelier/real/run make snapshot
atelier/real/run integrity snapshot
atelier/real/run intrusion snapshot inside
atelier/real/run checkpoint snapshot out/contours
```

`fenderform` rebuilds the front fender surface and stores it in `fender-form.npz`. Run it after changing the body lines or the ledge under the lamp. The constructor [make.py](../atelier/real/make.py) calls the surface, optical and mechanical modules and applies the final forming corrections. Inputs include the measured camera and landmark tables, spline coefficients, correction fields, native brake-ring tessellation and material parameters. `atelier/real/work/snapshot.glb` is the editable export before baked occlusion. `inside.pkl` holds the cabin subset for the intrusion check. The local `.pkl` files are temporary Python caches. Only load caches you generated yourself.

`integrity` lists winding and normal diagnostics. `intrusion` prints any cabin parts seen before the shell or glass. `checkpoint` writes a silhouette image for each camera, plus `scores.json`. With a downloaded release you can run `atelier/real/run checkpoint SRT8.glb out/contours` directly. Orange is observed-only, turquoise is predicted-only and ivory is shared edge. At full resolution the median of the 25 IoUs is 0.98722. Pixel-scale differences can occur with different math libraries.

The baseline [file and binary payload hashes](validation/checksums.json) cover the unbaked and baked GLBs. In the unbaked GLB, the SHA-256 of the binary chunk payload is `8a5ec5abfe51e01401bff7cf3b22e84cd8fbe3b7eab1776b2b7200c80c48b8dc`. The test below skips the 12-byte file header, both 8-byte chunk headers and the JSON chunk.

```sh
python - <<'PY'
import hashlib, struct
from pathlib import Path
data = Path("atelier/real/work/snapshot.glb").read_bytes()
json_size = struct.unpack_from("<I", data, 12)[0]
print(hashlib.sha256(data[28 + json_size:]).hexdigest())
PY
```

## Export the web model and viewer

The following steps produce `SRT8.glb` and `Chrysler-300C.html` in the repository root. The bake uses 256 visibility samples and four workers. On systems without fork, use one worker. Re-run the bake after changing geometry. If you already downloaded the release GLB, put it at the root and start at `npm ci`.

```sh
atelier/real/run bake snapshot 256 4
atelier/real/run webmodel snapshot SRT8.glb
npm ci
npm run build
```

Use a recent Node.js with npm. The viewer bundles Three.js, the GLB, shadows and lighting maps. It can run from disk without a server. The full-resolution car is large. If your browser struggles, try a desktop browser with hardware acceleration. Run `npm test` with Chromium installed for the viewer checks. The [test script](../studio/test.mjs) accepts a local browser path through `CHROMIUM_PATH` (default `/usr/bin/chromium`).

![Headlight, grille, front fender and corner in the standalone viewer](images/viewer-v9.jpg)

## Rebuild the offline photo gallery

The five licensed photographs and the matching full-frame renders ship in the checkout. This step needs only Pillow and the Python standard library. The template contains no external scripts. After installing the Node dependencies above, you can run the interaction checks with Chromium.

```sh
python studio/compare.py
node studio/test-comparison.mjs
```

Open `Comparisons.html` from disk. Use the thumbnail strip or the left and right arrows to step through the cameras. The overlay and draggable wipe both start at 50 percent.

## Blender and the silver comparison

Install the optional engine in the geometry environment. The `bpy` wheel is platform-specific. These commands were tested with 4.5.3 on CPython 3.11.

```sh
python -m pip install bpy==4.5.3
atelier/real/run photodeck snapshot out/proof --size 1440 --threads 9 --samples 45 --gain .214 --cards .225 --exp .068 --az -.65 --fixed --views 132 133 131 134 135 --adaptive .02
atelier/real/run editor snapshot out/hero --size 2208 --threads 8 --samples 60 --gain .224 --cards .275 --exp .23 --az 1.92 --fixed --adaptive .016
atelier/real/run editor snapshot out/red --size 2208 --threads 8 --samples 60 --gain .224 --cards .275 --exp .23 --az 1.92 --fixed --adaptive .016 --save Chrysler-300C-SRT8.blend
```

[photodeck.py](../atelier/real/photodeck.py) reads [the five solved cameras](../examples/srt8/calibrated.json). It converts the front-axle origin to the nose origin, rotates the front wheel assemblies, renders under one studio rig, applies each camera's distortion and trims the calibration margin. `out/proof` contains raw frames, matched PNGs, 50% overlays and pairs. Only the comparison step reads the photos. The [camera exercise](../examples/srt8/README.md) can regenerate the solution.

The [editor scene](../atelier/real/editor.py) uses the red car’s parked stance. It packs a studio lighting map and five rectified, viewport-only camera backgrounds. Select a camera in **Survey**, then press **Ctrl + Numpad 0** in the viewport. Keep a 4:3 resolution. The middle 3:2 is the comparison frame. See the packed **READ ME** text for credits. The Blender scene splits some mesh groups by face type and includes a floor, so its mesh count differs from the triangle-only GLB.

## SolidCraft

The [native ring design](../atelier/real/cad/SRT8-rings.sc), [STEP file](../atelier/real/cad/SRT8-rings.step) and [tessellated rings](../atelier/real/cad/SRT8-rings.glb) are included in source. The standard build uses the last of these. Each friction ring has an editable revolved section and a sketch of eight slots.

With the [SolidCraft](https://github.com/tangency-labs/solidcraft) 0.62.0 Python client installed in the same environment and its matching `solidcraft-cli` on PATH, the following command builds the combined design. The assembly uses four native ring solids and 794 imported mesh bodies. The GLB splits each of those rings into two material groups. The full car is a visual assembly, unsuitable as a single watertight manufacturing solid.

```sh
mkdir -p out
atelier/real/run assembly snapshot Chrysler-300C-SRT8.sc
solidcraft-cli snapshot Chrysler-300C-SRT8.sc --view 'Grille quarter' --width 1540 --height 866 --no-grid --no-axes --out out/cad.png
```

To change the rings themselves, edit [cad_drive.py](../atelier/real/cad_drive.py), then run `atelier/real/run cad_drive`. It replaces the three ring exports in the source tree. Rebuild the car afterward. The combined scene rebuilds the native features directly and omits the corresponding tessellated parts.

![SolidCraft snapshot of the mixed assembly](images/solidcraft.png)

## What the repository can reproduce

The published inputs rebuild the car, the 25-view silhouette check, the studio scene, and all five licensed comparisons. The [historical log](../compare/scores.md) also covers exploratory fitting and lighting experiments. Some research scripts depend on the original dealer, press or workshop photos, local caches, optional lighting maps or upstream depth weights. Those inputs are outside the public bundle. The frozen measurements and coefficients preserve the result of that work.
