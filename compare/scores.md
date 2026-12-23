# Production-car comparison log

[Model](../README.md) · [All five public comparisons](../docs/gallery/README.md) · [Rebuild the checks](../docs/build.md)

The target is one real, stock 2010 Chrysler 300C SRT8. Each round uses the same 25 photographs, fitted lenses, camera poses and original framing. In the local comparison harness each reference is on the left, with separate 50 percent overlays and outline differences. The public notes include render-only critique sheets and [per-view measurements](diagnostics). The original dealer photos remain at their [sources](../CREDITS.md). Orange indicates a missing area and cyan shows model overhang. The silhouettes include tires, mirrors and glass. Imperfect shadow masks affect the lower edge.

| Round and method | Proportions | Silhouette | Surfaces | Details | Lighting | Recognition | Change |
|---|---:|---:|---:|---:|---:|---:|---|
| [1 · Visual hull](marks/1/critique.jpg) | 6 | 7 | 1 | 1 | 2 | 2 | Intersected silhouettes in a 5 mm grid with bilateral symmetry. A useful size envelope but unusable as a finished car. |
| [2 · Fitted panels](marks/2/critique.jpg) | 8 | 8 | 6 | 7 | 6 | 9 | Replaced the envelope with separate fitted panels, cabin, rolling stock and underbody. Matched directional daylight. |
| [3 · Fair surfaces](marks/3/critique.jpg) | 9 | 8 | 7 | 8 | 6 | 9 | Fit the front fender with a smooth control net. Rebuilt reflectors, grille, two-slot bumper, marker and lower lip. Refined the roof and rocker fit. |
| [4 · Body and lighting](marks/4/critique.jpg) | 9 | 9 | 8 | 8 | 7 | 9 | Fit the door crown to measured seams, used building reflections for the quarter panel, and reworked the rear lights, deck, bumper and tips. |
| [5 · Pressings and glass](marks/5/critique.jpg) | 9 | 9 | 8 | 8 | 7 | 9 | Fitted the hood pressings, glass, roof and front wing, added wipers and rebuilt the wheels with SolidCraft brake rings. |
| [6 · Front end and brakes](marks/6/critique.jpg) | 9 | 9 | 8 | 8 | 7 | 9 | Remeasured the hood, corner steps, bumper openings and lighting. Rebuilt the grille, emblems, projector assemblies, brake hardware, sidewalls and treads. Added the second car. |
| [7 · Rear quarter and lamps](marks/7/critique.jpg) | 9 | 9 | 8 | 8 | 7 | 9 | Matched the quarter-panel crease to the lamp, formed the arch return, traced the filler door and revised the rear fascia, plate recess, taillamp optics and trunk lettering. Checked a third car. |
| [8 · Glass, doors and paint](marks/8/critique.jpg) | 9 | 9 | 8 | 8 | 7 | 9 | Refitted the glass, pillars, mirrors, handle pockets, shoulder and plate well. Rebuilt the metallic paint and projector lenses. |
| [9 · Surface and optical pass](marks/9/critique.jpg) | 9 | 9 | 8 | 8 | 7 | 9 | Refined the shoulder, fender transitions, lamp optics and reflection rig. Validated the exported assembly. |

The scores are visual judgments on a ten-point scale. Each linked critique marks five issues. The outline check is an in-sample diagnostic. In round 1 the median silhouette intersection over union was 97.71 percent and the typical median boundary distance was 2 pixels. Yet the doors are filled in, the wheels merge with the body and the lamps are absent. Silhouette agreement alone cannot demonstrate a good reconstruction.

## Round 2

All 25 cameras now render the complete assembly with path tracing. The typical silhouette IoU is 97.06 percent, median boundary error 3 px and 90th percentile error 7.19 px, measured at 1440 × 1080 against the initial semi-automatic masks. The front mask includes a shadow and misses the driver mirror. Another mask loses reflections on the hood. The hull has an advantage on these particular masks because it is calculated directly from them.

The front view makes it possible to see through the headlight cover to the radiator, and the forward roof crown reads too low. The reflection shows a dimple in the leading fender. Door pull recesses look circular and the rocker has a gap near the rear arch. The bright side of the red paint looks pink while the rear view is too dark to read the light chambers.

## Round 3

Median silhouette overlap is 97.74 percent. Median boundary distance is 2 pixels and the typical 90th percentile is 6 pixels. This pass uses manually corrected photo contours. A separate full-shell check includes the clear lens covers. For that check on one set of corrected outlines, the three rounds have 97.68, 96.97 and 97.72 percent median overlap. The corresponding boundary 90th percentiles are 7.99, 7 and 6 pixels. Narrowing the worst errors has been more useful than optimizing overlap alone.

The hood shoulder pinches less and the brake ducts have a stepped return into the lower slot. The reflected light still washes across the front fender. The rear quarter has a visible ripple, the exhaust tips finish too far out, and the backlight and side glass feel dark. In the passenger-side profile the median red channel inside the painted panels is 106 in the render versus 178 in the photograph. The backlit wheels and tires need reflected light.

## Round 4

Across 25 photos the median silhouette overlap is 97.95 percent, with a median boundary error of 2 pixels and a typical 90th percentile of 5.6 pixels. The common test including clear covers gives 97.97 percent. Pooling the visible contour samples by assembly, the median distance for the rear bumper fell from 3.31 pixels in round 3 to 1.41 pixels. Exhaust tips improved from 3.10 to 1.28 pixels. The contour measurements use the same traced photographs as the fit.

The handle crease, lower door roll, lamp intersections and beveled arch now read clearly. The revised right rear quarter shows a strip of light just below the shoulder. The smaller roofline mismatch remains visible. The cast shadow has the right direction but the highlights desaturate the paint, the cabin is too dark in several views and the quarter windows and wheels still look synthetic. The first outdoor lighting test shows incomplete background structures.

## Round 5

On the same set of 25 traced contours, including clear covers, the first five rounds have median overlaps of 97.44, 97.11, 97.94, 98.20 and 98.42 percent. The corresponding typical median contour distances are 2, 3, 2, 2 and 1 pixels. The 90th percentiles are 7, 7, 5.39, 5.2 and 5 pixels. See the per-view numbers in [diagnostics](diagnostics). These runs include a photo-only correction to boundaries at tire contacts, reflective glass and the top of the antenna. Differences between earlier logs and these numbers reflect changes to the photo outlines.

I measured the hood cut and ridge separately from the fender pressing. Eight photos give 14 solar highlight constraints for the front wing. The median difference between the modeled and inferred surface normals fell from 11.71 to 3.21 degrees at these points. A tighter fit to the few measured points introduced a visible ripple under the studio light. I kept the smoother version. The discrepancies in projected rim width exposed a slight steering input on the parked car.

The mean of per-view median RGB values on eroded paint regions was 159, 35, 68 in the photos and 157, 37, 68 in the render. That average conceals a clear problem in the rear three-quarter glare. In photos 07, 08, 10, 11 and 22 the average 90th percentile brightness on the paint was about 152 of 255 versus 183 in the render. The alloys look too pale, the lamp bowls lack facets and there are visible limits to the set in several renders.

## Round 6

The median silhouette overlap on the 25 outdoor views rose to 98.65 percent. The median edge error was one pixel and the typical 90th percentile was four pixels. The first independent photo set from Autoweek covers a second, blue 2010 SRT8. I fitted camera pose and wheel steering separately for those six photographs and used the same body panels. The comparison omits the red car's bracket on the blue car, which has no front plate bracket. A fictional plate occupies the rear recess.

The second car confirmed the front openings, sloped lamp bases, inner grille bevel and stance. It also exposed too much uniform blue-gray inside the projector lenses. In the red-car set, the mean of the per-view median paint RGB values is 158, 35, 69 in the photos and 168, 37, 66 in the render. In the five strongest glare views the average 90th percentile brightness on painted panels moved from 183 to 146 against 152 in the photos. Brightness still varies too little on the lower panels. The rear lens lacks contrast, the sill looks flat in sunlight and the spokes and handles are too bright. The modeled buildings and pavement affect reflections and are also visible in some of the outdoor comparisons.


## Round 7

The median silhouette overlap across the 25 matched red-car views reached 98.67 percent, with a median edge distance of one pixel and a typical 90th percentile distance of four pixels. The improvement in overlap was only 0.02 percentage points. Most changes are inside the contour, where the lamp, trunk shut line and fender meet. I checked the corner from above, behind and both sides and used the reflected fluorescent strips in the DeKalb photos to check surface direction. On the close-up of the red lamp, the median error for the lower reflector rim fell from 5.91 to 1.68 pixels in the optical fit. The upper rim is still about five pixels out.

There are 46 camera comparisons this round. Photos 25, 26, 48, 53, 60 and 61 show the red car in closer detail or on a lift. Photos 71–76 show the blue 2010, and 90–98 use shared features of a black 2009 SRT8. The black car has its own steering, paint, window tint, painted handles and front plate configuration. Its indoor scene is simplified. Both alternate cars reveal a brightness problem in the lamp optics. Outdoor chrome is too pale, the door pockets need a more defined edge and the floorpan still lacks local detail. Glare on the driver-side glass and the simplified scenery weaken the outdoor comparisons.


## Round 8

On the 25 outdoor views, the median silhouette overlap reached 98.69 percent. The typical median boundary error stayed at one pixel and the typical 90th percentile at four. All 46 views use the same body. The changes are clearer inside that outline. The handles now follow the shoulder, the glass has a raised edge seal, the mirrors match the factory underside and the red paint reflects more detail. In the black car’s close rear-quarter shot the width of the long reflected strip dropped from roughly 27 pixels to 9, against 8 in the photograph.

The tight turn of the reflection above the rear wheel still drifts. The ceiling strip reflected on the trunk bends in the render. It is nearly straight in the photo. The distant glass and wheel highlights remain too dark on the blue car, while the projectors and the rear light lens overexpose in some indoor views. The underside is visibly unfinished in views 48 and 53. Those issues keep the overall lighting score at seven.


## Round 9

The 25 original views have a median silhouette IoU of 98.72 percent. The median of the per-view median boundary distances is one pixel and the median 90th percentile is 3.6 pixels at 1440 × 1080. These views helped fit the shape. Their scores measure consistency on that walkaround. The change from round 8 is about 0.03 percentage points. The outline and overall ratings have largely stabilized.

A total of 46 local photo/render pairs cover the red 2010, the blue 2010, the black 2009 and component details. The trunk reflection in 97 now travels across the central panel in a much straighter line. The upper door line and lower return read clearly in profile. The tire edge in 03, the reflected wall above the rear arch in 14, the underbody in 53, the rear lens in 25 and the bright chrome and optics in 19 still need work. Lighting remains at seven. This is a checkpoint that others can continue.

The separate five-view silver-car study uses another LX of unconfirmed year. Its manually traced profile has 97.21 percent overlap with the GLB's filled exterior silhouette and 96.80 percent with raw projected coverage. The door trim and number of clear lamp bands are different on that car. These results do not enter the original 25-view median.

## Round 10

This round covers the front corner only. The silhouette median is unchanged at 98.72 percent, with a one pixel median edge distance and 3.6 pixels at the 90th percentile. Everything that changed sits inside the outline, which is why the earlier rounds could score well and look wrong.

The round 9 fender carried a correction fitted to individual glints. It reproduced those points and rippled between them. It has been removed. The panel is now assembled from a side plane, an upper face, a narrow strip beside the hood and a flare around the wheel. The two body lines that separate them were traced in cameras 17, 74, 98, 131 and 132. The upper line was triangulated from four of those views between stations 310 and 430. Behind station 500 its height comes from the hood plane and is less certain.

The ledge below the headlamp uses one bumper face with the crest cut across it. The face meets the fender side with matching slope and curvature. The crease along the lower lip runs level and wraps the fog lamp rim between two tight corners. The lip under it no longer dips.

In the black car's showroom view, the ceiling strip now follows the photographed path over the upper line, across the flare and down to a point ahead of the wheel. The exact position of that reflection still differs. The facet ahead of the wheel reads lighter than it does on the blue car. The headlamp washers seen on some cars are not modeled. No numeric ratings were assigned to this round. The remaining items from round 9 are still open.
