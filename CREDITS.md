# Credits and reuse

## Source code

Copyright © 2026 Juan Quenga. The [source license](LICENSE) uses the [MIT-advertising](https://spdx.org/licenses/MIT-advertising.html) terms. Keep the full copyright and permission notices in software copies, documentation and marketing or publicity materials. Acknowledge use in the documentation, materials and software packages. A short credit you can copy follows.

> This project uses the [2010 Chrysler 300C SRT8 reconstruction](https://github.com/JuanQuenga/chrysler-300c-srt8) by Juan Quenga.

For the separate [autometrology toolkit](https://github.com/JuanQuenga/autometrology), follow its [credit instructions](https://github.com/JuanQuenga/autometrology/blob/main/CREDITS.md) if you use it. The car was built with its own research scripts. The toolkit packages common operations and runs the public example.

## Model and documentation

Juan Quenga licenses the original mesh, CAD geometry, original rendered images, written guides and illustrations under [Creative Commons Attribution 4.0 International](LICENSES/CC-BY-4.0.txt). A suggested credit for a modified asset follows.

> [2010 Chrysler 300C SRT8, round 9](https://github.com/JuanQuenga/chrysler-300c-srt8) by Juan Quenga, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted by [your name]. Changes include [what you changed].

If the asset is unmodified, omit the last two sentences. Code and assets can occur in one file, such as the offline viewer. Apply each license to its part.

Chrysler, SRT, HEMI, Mopar and other marks and product designs belong to their respective holders. This is an independent visual study. No manufacturer endorsement or rights to third-party marks are implied.

## Silver SRT8 photographs

**[OWS Photography](https://commons.wikimedia.org/wiki/User:OWS_Photography)** photographed the Chrysler 300 SRT8 (LX) in the Washington DC metro area in March 2025. The photographs on Wikimedia Commons carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The author has no affiliation with this project.

| Project ID | Original photograph by OWS Photography |
| --- | --- |
| front | [Chrysler 300 SRT8 (LX) Washington DC Metro Area, USA](https://commons.wikimedia.org/wiki/File:Chrysler_300_SRT8_%28LX%29_Washington_DC_Metro_Area,_USA.jpg) |
| oblique | [Passenger side and grille, image 1](https://commons.wikimedia.org/wiki/File:Chrysler_300_SRT8_%28LX%29_Washington_DC_Metro_Area,_USA_%281%29.jpg) |
| profile | [Passenger side, image 2](https://commons.wikimedia.org/wiki/File:Chrysler_300_SRT8_%28LX%29_Washington_DC_Metro_Area,_USA_%282%29.jpg) |
| rear | [Rear three-quarter, image 3](https://commons.wikimedia.org/wiki/File:Chrysler_300_SRT8_%28LX%29_Washington_DC_Metro_Area,_USA_%283%29.jpg) |
| lamp | [Passenger taillamp, image 4](https://commons.wikimedia.org/wiki/File:Chrysler_300_SRT8_%28LX%29_Washington_DC_Metro_Area,_USA_%284%29.jpg) |

The teaching copies use 1440 × 960 pixel frames. I resampled the images, cropped the lamp detail, removed metadata and masked identifying areas. Illustration panels also crop, annotate and pair these photos with rendered geometry. [Preparation records](examples/srt8/preparation.json) give the original image hashes, sizes and mask rectangles. Keep the photographer's credit, link to the source and license, and identify any changes you make. The model year of this example car is unconfirmed.

## Other material

* [Three.js](https://github.com/mrdoob/three.js) ships in the built viewer under its [MIT license](LICENSES/THREE.txt). The viewer includes this notice.
* [Mall Parking Lot](https://polyhaven.com/a/mall_parking_lot) by Sergej Majboroda provides daylight illumination for the proof scenes and the processed `studio/yard.hdr` map. The optional overcast setup uses [Greenwich Park 03](https://polyhaven.com/a/greenwich_park_03) by Andreas Mischok. Both lighting maps are [CC0 from Poly Haven](https://polyhaven.com/license). The studio and striped inspection maps are procedural.
* The [2010 listing](https://classiccars.com/listings/view/1563154/2010-chrysler-300c-for-sale-in-manitowoc-wisconsin-54220), [auction](https://carsandbids.com/auctions/rNky2eW4/2010-chrysler-300c-srt8), [independent press photos](https://www.autoweek.com/drives/g1760386/2010-chrysler-300c-srt8/), [2009 showroom set](https://classiccars.com/listings/view/1834387/2009-chrysler-300c-for-sale-in-dekalb-illinois-60115) and [parts references](dimensions.md) guided measurement. Their photographs remain with the respective owners. This repository contains original renderings and measurements from those studies.
* Installed engines, fonts and optional depth checkpoints retain their upstream terms. No model weights are included.
