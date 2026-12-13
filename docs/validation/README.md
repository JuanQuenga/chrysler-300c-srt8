# What the numbers measure

[Model](../../README.md) · [Round-by-round critique](../../compare/scores.md) · [Reproduce the checks](../build.md) · [Second car](../../examples/srt8/README.md)

## Original car

The same 25 exterior cameras were used for fitting and for reporting progress. Some early rounds used less complete masks. For a consistent basis use [the per-round rechecks](../../compare/diagnostics) on the shared outlines.

[The comparison script](../../atelier/real/checkpoint.py) projects the complete assembly, including clear lens covers and glazing. It fills enclosed holes in the ray hits and compares that shape with the [traced masks](../../examples/walkaround) on a 1440 × 1080 grid. Orange marks pixels missing from the model, turquoise marks excess, and ivory is common boundary. No dealer photographs are required.

The [round-nine scores](../../compare/diagnostics/r9-silhouette.json) have a median intersection over union of **98.72%**. For each image we also measure both directions of nearest-edge distance, collect those pixel distances together and take their median and 90th percentile. The medians of those two statistics across images are **1 px** and **3.6 px** respectively.

The silhouettes cannot tell you whether an inset is deep enough, or whether the door has the right crown. The [door section CSV](door-section.csv) is a sample from [sides.side](../../atelier/real/sides.py) at X = 2220 mm in the car frame. At Z = 662 mm the lateral coordinate is 929.17 mm. At Z = 270 mm it is 878.35 mm. The 50.82 mm difference describes the model. No physical scan was available.

## Depth cross-check

We registered depth estimates in the photographed cameras and traced those cameras through the exported geometry. [relief.py](../../atelier/real/relief.py) compares camera-axis depth in millimeters over the intersection of the car mask and valid mesh hits, eroded by nine pixels. It also breaks down the results by material or region. The [per-view report](depth.json) uses the keys below.

| Key | Estimator | Median absolute disagreement |
| --- | --- | ---: |
| `multi` | Depth Anything 3 | 25.4 mm |
| `pro` | Apple Depth Pro | 30.8 mm |
| `any` | Depth Anything V2 | 49.9 mm |

Each value is the median across the 25 per-image medians for `all`. Signed bias uses estimated depth minus mesh depth. Both inputs are estimates. Physical error remains unknown. Clear and reflective surfaces are particularly unreliable. The estimates guided broad sections. Shared panel edges, repeated observations and reflection continuity guided the smaller features. Local research photographs and model weights are excluded from this release.

## Independent specimen

The silver car did not supply the 2010 body shape. It did supply its own camera observations, so this is a test on a different vehicle with fitted cameras. The [exercise](../../examples/srt8/README.md) explains the held-out marks and the poor lamp close-up. Its regional edge statistic samples predicted boundaries against the hand trace. It differs from the bidirectional distance used on the original walkaround. Do not combine the two reports.

## File checks

* [Khronos glTF validation](gltf.json) reported zero errors, warnings, information messages and hints on the release GLB.
* [The geometry audit](mesh.json) counted 5,140,136 triangles, no zero-area triangles and no non-unit normals. It flagged 394 triangles whose geometric normals disagree with the average supplied shading normal. Treat them as candidates for inspection. The model contains overlapping assemblies and open surfaces.
* [Dimension checks](../../examples/srt8/verify.json) compare the fitted envelope against nominal dimensions with 2 mm tolerance. Width excludes mirrors and tire surfaces. Complete width including mirrors is 2055.93 mm. Track is estimated from tire bounding boxes. Camber and steering shift the centers of those boxes.
* [SHA-256 values](checksums.json) cover both the full files and the GLB binary chunks. The studio and geometry exports have different material and occlusion data.
* The standalone viewer test exercises camera presets, swatches, lighting modes, mobile layouts and offline loading. The release build completed with zero external requests and zero reported browser errors.

![Inspection stripes revealing how the surface turns across the fender](../images/viewer-inspection.jpg)
