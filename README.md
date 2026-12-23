# 2010 Chrysler 300C SRT8

**An open reconstruction of the first-generation LX sedan, from a real walkaround to an editable 3D model.**

[Download the viewer](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/Chrysler-300C.html) &nbsp; · &nbsp; [Get the GLB](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/SRT8.glb) &nbsp; · &nbsp; [Compare with photos](docs/gallery/README.md) &nbsp; · &nbsp; [Build it](docs/build.md) &nbsp; · &nbsp; [Try another car](https://github.com/JuanQuenga/autometrology)

![Inferno Red 2010 Chrysler 300C SRT8 rendered in Cycles from the published surfaces](docs/images/inferno.jpg)

> **Round 10 is where the agent got to.** This is a work in progress. The v0.1.0 downloads below still contain round 9. Anyone is welcome to take it further. The measurements, panel generators, editable files and known misses are here so you can pick up where the agent left off.

## Take a look

| Download | What you can do |
| --- | --- |
| [Offline Three.js viewer](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/Chrysler-300C.html) · 115 MiB | Save the HTML, open it locally and orbit the car. Change paint, turn the lights or use inspection stripes to follow a reflection across panels. |
| [GLB model](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/SRT8.glb) · 116 MiB | Import the 802 named meshes and PBR materials. The file uses meters with Y up. |
| [Blender scene](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/Chrysler-300C-SRT8.blend) · 113 MiB | Edit the geometry and shaders. Five cameras contain rectified reference photos for viewport comparison. The studio lighting is packed. |
| [SolidCraft assembly](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/Chrysler-300C-SRT8.sc) · 80 MiB | Inspect the 794 mesh bodies and four native slotted brake rings. The separate [ring sketches, STEP and GLB](atelier/real/cad) are in the checkout. |
| [Photo comparison](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/download/v0.1.0/Comparisons.html) · 5 MiB | Open the five matched cameras side by side, change the opacity or drag a divider over the car. |
| [All release files and checksums](https://github.com/JuanQuenga/chrysler-300c-srt8/releases/tag/v0.1.0) | Check downloads against the supplied SHA-256 hashes. |

The viewer is self-contained. It works without a server. The car has **5,164,268 triangles** and **3,128,708 vertices**. A desktop with hardware acceleration makes it easier to inspect the fine details.

## Same camera, different car

The model is based on one [Inferno Red 2010 SRT8](https://classiccars.com/listings/view/1563154/2010-chrysler-300c-for-sale-in-manitowoc-wisconsin-54220). We then fitted cameras to five photos of a **second, silver SRT8**. The model wears silver for the comparison. Its body, glass and lights are the 2010 geometry. The front wheels turn to match the second gallery. The studio provides its own reflections.

![Silver SRT8 photographed in a garage at left, and the model in the same three-quarter camera at right](docs/images/oblique.jpg)

![The photographed and modeled car seen from the rear, with different trunk trim and lighting](docs/images/rear.jpg)

The silver car’s year is unconfirmed. Its door badge is farther forward, and its taillamps have three clear bands. The red 2010 has two. [Open the five full-size pairs and 50% overlays](docs/gallery/README.md), including the lamp close-up where the difference is clearest.

Photos by [OWS Photography](CREDITS.md#silver-srt8-photographs), cropped, masked and resized. Renders by Juan Quenga. Both use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## How the shape emerged

![Three stages from one camera showing a silhouette hull, fitted panels and the ninth-round render](docs/images/rounds.jpg)

**The first shape scored well and looked terrible.** Intersecting silhouettes on a 5 mm grid recovered the car's envelope. A wheel could still be fused to a fender. The useful breakthrough was to fit individual surfaces around shared boundaries and to check reflections inside the outline.

### 01 &nbsp; Establish scale and solve the cameras

Start with one stationary car. Use wheelbase and track to position the four hubs. Mark a consistent edge of the rim, then identify physical points that are visible in several views. A robust joint fit adjusts cameras and shared geometry. The long views establish size. Close-ups resolve seams, steps and lens edges.

| Control | Millimeters | How it constrains the model |
| --- | ---: | --- |
| Wheelbase | 3,048 | Distance between the two axle planes |
| Front / rear track | 1,600.2 / 1,602.7 | Wheel centers to either side of the centerline |
| Length × body width × height | 4,998.7 × 1,882.1 × 1,483.4 | Envelope excluding the mirrors |
| Wheel | 508 × 228.6 | Nominal 20 × 9 in bead seat and rim width |
| Photographed tire package | 245/45ZR20 | Same size on both axles, with loaded tires modeled separately |

[Full measurement sheet and sources](dimensions.md) · [Original camera fits](atelier/real/fit-cameras.json) · [Landmarks](atelier/real/fit-points.json)

![Measured rim circles, fitted corners and withheld points over the silver car's profile](docs/images/fit.jpg)

You can repeat this step in [autometrology](https://github.com/JuanQuenga/autometrology). The [public exercise](examples/srt8/README.md) has **126 landmark observations, 80 rim picks and 38 withheld checks**. In profile, the predicted handle centers land within 2.0 and 3.8 pixels of their held-out clicks. The badge is 65.5 pixels away. That discrepancy helped identify a trim difference.

### 02 &nbsp; Shape the door in section

Look at the highlight through the handles. The shoulder changes direction there. Lower down, the door swells gently, then rolls inward above the rocker. A flat extrusion can give the same side outline and lose both of those details.

![A measured cross section of the right front door at 2,220 millimeters from the nose, showing the high shoulder and the lower inward return](docs/images/section.jpg)

At this section the modeled skin moves **50.8 mm inward** from its widest point to the lower edge. This is a measurement of the authored surface. The graph expands the lateral scale to make the turn visible. [Inspect the sampled points](docs/validation/door-section.csv) or follow the [side surface](atelier/real/sides.py), [door correction](atelier/real/doorfield.py) and [handle recess](atelier/real/pockets.py).

### 03 &nbsp; Carry the lines through the corners

![A close view of the red car showing the rear shoulder, lamp, trunk shut line and bumper meeting at shared edges](docs/images/viewer-v10.jpg)

The quarter-panel crease meets the outer lens, the trunk seam follows the inner edge and the bumper returns to the base. The [lamp boundary](atelier/real/lamps.py), [optical parts](atelier/real/ruby.py) and [rear fascia](atelier/real/stern.py) are separate. At the front, the [hood](atelier/real/hood.py), [fascia](atelier/real/fascia.py) and [headlight assemblies](atelier/real/optics_front.py) get their own profiles and returns.

<details>
<summary><strong>Inspect the grille, headlight and hood junction</strong></summary>

![Front lamp with modeled reflectors, projector lens, marker and mesh grille](docs/images/viewer-v9.jpg)

</details>

<details open>
<summary><strong>Round 10 · Why the front fender was rebuilt</strong></summary>

![Photograph, round nine and round ten of the front fender, headlamp ledge and lower lip from two cameras](docs/images/fender.jpg)

Round 9 scored 98.72% on the outline and its fender still looked like foil. One flexible sheet had been bent to satisfy a handful of glints. The score could not see that, because the fender sits inside the silhouette.

The panel has **two body lines**. The door shoulder runs forward behind the wheel flare, comes out ahead of the arch and turns down into the bumper corner. A second line starts at the mirror, follows the hood gap over the arch and turns down behind the headlamp. Four cameras place that second line 54 to 72 mm outboard of the gap and only about 15 mm below it. [fenderform.py](atelier/real/fenderform.py) builds plain surfaces between those lines and joins them with fillets of known size. [lampshelf.py](atelier/real/lampshelf.py) does the same for the ledge under the lamp. The outline score is unchanged.

</details>

### 04 &nbsp; Check more than the outline

The original 25 red-car views helped fit the geometry. The median silhouette intersection over union is **98.72%**, with a median boundary distance of **1 px** at 1440 × 1080. The [traced outlines](examples/walkaround) and [audit script](atelier/real/checkpoint.py) let you check those numbers without the original dealer photos. They measure agreement in these cameras. They cannot certify every surface.

On the second car, the [silver profile check](examples/srt8/rays.json) gives **97.21%** for the filled exterior silhouette. The lower edge in the sill region is short by about 5.3 pixels on average. The [depth study](docs/validation/README.md) compares estimates from three networks with ray depth from the model. Reflections in glass and clear plastic still need manual review.

<details>
<summary><strong>Compare the door in a photo depth map and the exported model</strong></summary>

![The silver car after depth registration, the traced GLB and a vertical section across the right front door](docs/images/profile-depth.png)

Follow the white line down the door. Over the same range of heights the registered estimate turns inward **19.1 mm**, while rays through the model give **53.4 mm**. The camera samples a slightly different section from the fixed cut above and includes the side molding. The two cars also differ, so a physical measurement would be needed to check either result.

[Repeat the Apple Depth Pro study](https://github.com/JuanQuenga/autometrology/blob/main/docs/depth.md) · [Download both curves](examples/srt8/depth-section.csv) · [See the full statistics](examples/srt8/depth-stats.json)

</details>

[All nine rounds and marked critiques](compare/scores.md) · [Validation reports](docs/validation/README.md) · [Mesh audit](docs/validation/mesh.json)

## Rebuild or continue

```sh
git clone https://github.com/JuanQuenga/chrysler-300c-srt8.git
cd chrysler-300c-srt8
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
atelier/real/run make snapshot
atelier/real/run checkpoint snapshot out/contours
```

The first export is `atelier/real/work/snapshot.glb`. [The build guide](docs/build.md) covers baked shading, the viewer, Blender, SolidCraft and the silver comparisons. The final shape comes from [the vehicle-specific modeling code](atelier/real/make.py) and included measurements. No external vehicle mesh or photograph is applied to the panels.

**Good places to continue** include the highlight above the rear arch, the depth and contrast of the headlamp bowls, the clear bands in the taillights and the simplified underbody. Open an issue or pull request with the view number, before and after images in the same camera, and one other view that shows the change still works. See the [five marked areas](compare/marks/9/critique.jpg).

**Building a different car?** Start with the [autometrology field guide](https://github.com/JuanQuenga/autometrology/blob/main/docs/your-car.md). It extracts the reusable measurement and inspection steps from this project. It includes a wheel-only starting exercise for a car with no mesh yet.

## Credit and reuse

> This project uses the [2010 Chrysler 300C SRT8 reconstruction](https://github.com/JuanQuenga/chrysler-300c-srt8) by Juan Quenga.

The code uses [MIT-advertising](LICENSE). Acknowledge use and retain the required copyright and permission notices. The original geometry, renders and documentation use [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Credit the creator, link the license and indicate changes. The example photographs require their own credit to OWS Photography. See [CREDITS.md](CREDITS.md) for copyable credits, upstream software, lighting and photograph sources.

Independent study. Chrysler and the other brands shown belong to their respective owners. This visual model is unfinished and is unsuitable for manufacturing or vehicle servicing.
