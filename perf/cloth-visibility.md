# Depth-tested sheet and fabric detail

## Controlled occlusion

The Metal regression in `scripts/project/test_drape.py` folds a red,
green and blue strip into three overlapping panels. With projected XY
fixed, exchanging depth brings the opposite face to the front. At track
positions 1.25 and 1.75, the measured boundary must be within one pixel
of the analytic edge. A clear hole in the nearer artwork must show the
plate, not the red print behind it. A reversed middle panel must also
hide the rear print. The green print reappears after unfolding.

A separate v7 test attaches a flat XYZ sheet to a v6 cloth bake and checks
pixel equality including alpha. Attempting to send the folded geometry
through v1 or using a constant depth row on an overlapping key is rejected.
These are tests of ordering with known geometry, not tests of inferring
hidden geometry from a single camera.

## Two printed references

[EPFL CVLab deformable surface data](https://www.epfl.ch/labs/cvlab/data/data-dsr-index-php/):
`tshirt/seq/Movie210.png` through `Movie330.png`, and
`cloth_folds/seq/Movie540.png` through `Movie660.png`. Convert each
121-picture run to H.264, yuv420p, CRF 10, 720×576, 25 fps for playback.
The original pictures have a print we can follow directly. Use the
Depth Anything V2 Small and AllTracker standard checkpoints described in
[cloth depth](cloth-depth.md) and [correspondence](cloth-correspondence.md).
Use MPS, 512² model input for tracking and the default 518 long edge for
depth. See the [fold bake settings](cloth-depth.md#racing-the-letter-crossing-the-fold)
and the [surface track format](../docs/cloth.md#surface-track-format-and-bank-packing)
for the `depths` field that lets sheets overlap.

| Recording | Reference in clip | Query rectangle | Median detail agreement | p90 local acceleration |
|---|---:|---|---:|---:|
| Printed tee | 105 | 195,230,365,220 | 0.498 → 0.687 | 1.330 → 0.934 px/frame² |
| Patterned cloth | 0 | 146,150,340,329 | 0.631 → 0.701 | 1.053 → 0.696 px/frame² |

Each comparison starts with the same raw 17×17 AllTracker points. Reproject
each frame onto a 256² grid using the TL–BR triangles. Subtract a Gaussian
blur (σ=4) from each grayscale patch, normalize the dot product with the
reference and take the median excluding the reference. For local acceleration,
take the second difference of the XY trajectory, subtract the per-picture
median vector, and pool the magnitudes. Both fits returned 121/121 pictures.
Thirteen patterned-cloth frames had a reversed triangle. There were none
on the tee. The replay samples a **single** reference print through the
new grid over the original footage.

The solver itself optimizes a similar image score at 257². These are
development diagnostics, not held-out marker errors. Matching the print
can help the fit; it also makes the test easier than tracking unmarked
cloth. An actual hidden point's Z is not measured in these videos.

## Racing regression

Reuse the pink shirt, mesh, matte and depth/normal caches from
[the Racing test](cloth-depth.md#racing-the-letter-crossing-the-fold).
Add `--settle 1.5` to the `--folds` bake. Compare packed UV corrections
at the 49² samples, scaled by the 672×1060 reference dimensions.

| Pictures | p95 speed, px/frame | p95 acceleration, px/frame² |
|---|---:|---:|
| All 276 | 0.745 → 0.582 | 0.430 → 0.230 |
| 65–94 (pinch) | 0.487 → 0.367 | 0.230 → 0.127 |
| 112–139 (release) | 1.091 → 0.790 | 0.753 → 0.334 |

The largest difference from the input correction was 1.456 reference
pixels. Screen vertices, heights and dense gain samples matched exactly.
This bounds smoothing, not actual fibre error. The 276 pre-encode hashes
of the existing v5 pink foil project still matched after the Metal change.

`bloodshot weave` found repeatable signal on 85.3% of this patch (pictures
0–2, reference 0). The comparison used the Racing PNG with the ink preset.
Every alpha byte matched the original. On nearly opaque pixels, median
absolute change was 0 codes, p90 was 2 and p99 was 7. This is a subtle
contrast transfer, not evidence that individual yarns can be resolved.
The test suite separately verifies phase on known texture, suppression
at shadow boundaries and the difference between ink and vinyl.

## Other surfaces and failed cases

The following [Pexels](https://www.pexels.com/license/) footage was used
for **guided projection** checks, not as automatic tracking benchmarks.
Source ordinals below are half-open.

- [Bottle](https://www.pexels.com/video/3755382/), 108–217: cylindrical
  projection fit to the dark silhouette. Axial rotation is not observable.
- [Forearm](https://www.pexels.com/video/9465643/), 0–202: a tapered patch
  using measured silhouette widths and a wrist guide.
- [Cover](https://www.pexels.com/video/6802232/), 18–120: a light quadrilateral
  with an inset to avoid the hand.
- [Carton](https://www.pexels.com/video/9603569/), 0–106: two joined planes
  fitted to the visible seam and the top edge.
- [Car](https://www.pexels.com/video/6157911/), 0–181: placement relative to
  hand-keyed handle endpoints every ten frames.
- [Flag](https://www.pexels.com/video/7033078/), 20–77: **failed**. The
  unmarked red panel had insufficient evidence on 53 of 57 pictures
  (1280×720, reference 24, ROI 462,166,579,400). The waving pennant and
  three-panel strip in the proof are authored geometry, not recovered flag
  motion. Keep the input masks and the 3D guide when available.
