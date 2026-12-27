# Cloth matte: how much does one sleeve key buy?

> **Historical note:** This note records pre-migration evaluation results; the `bloodshot segment` and `bloodshot cloth` commands were removed when the repository moved to pure Blood.

`bloodshot segment` estimates the visible upper garment on each picture. A
garment classifier treats a sleeve and the chest as the same object. On
the pink shirt the sleeve covers the **B** when the arms cross. A single
exclusion drawn over the sleeve at picture 190 propagates to pictures
162–218. Its largest improvement is inside the hidden part of the print.

## Mask comparison

Use the [shirt crop and solved 9×9 mesh](cloth-correspondence.md).
The mesh stays fixed across all three renders so the comparison isolates
masking. The solve itself used a prepared arm mask. The new mattes use the
clean plate, the model and, in the second run, one painted exclusion. The
reference is the approved hand-corrected matte, not physical ground truth.
We selected the key and radius on this shot.

```sh
./scripts/bloodshot segment --input shirt.mp4 --model clothes.onnx \
  --report auto.json -o auto.mp4
./scripts/bloodshot segment --input shirt.mp4 --model clothes.onnx \
  --exclude sleeve --radius 28 --report single.json -o single.mp4
./scripts/bloodshot cloth --input shirt.mp4 --track mesh.json \
  --external-matte single.mp4 -o cloth.json
```

The model is Xenova/segformer_b0_clothes `onnx/model.onnx` at
`a2489ea8e7ec1ee912190546bad31a4906ccca76`, SHA-256
`02e6f1545475bc549184b6710487555b4b73eb08354cc3a480fb4fab1473a9d3`.
Tested on CPU with ONNX Runtime 1.32.0, OpenCV 5.1.0 and NumPy 2.5.5.
The test key `sleeve/000190.png` is a black 2048² 8-bit image with this
white polygon, Gaussian blurred (21×21, σ=4 px):

```text
646,700 820,664 891,702 919,759 926,871 924,945 944,986 960,1049
979,1091 859,1195 766,1224 681,1205
```

Pool pixels inside the tracked perimeter over pictures 136–239 inclusive.
Decode grayscale RGB codes to linear sRGB and threshold at 0.5 for IoU.
Edge error is mean absolute alpha difference in a 33×33 morphological
gradient band around the reference edge. Leakage counts the fraction of
reference-hidden pixels **outside** that band classified as visible.
Missing coverage counts hidden predictions on visible fabric divided by
all patch pixels. Clips, masks and weights are local.

| Input | Visible IoU | Edge error | All-pixel error | Leakage | Missing coverage |
|---|---:|---:|---:|---:|---:|
| Automatic | 97.01% | 0.1146 | 0.0265 | 7.50% | 0.30% |
| One sleeve key | 98.65% | 0.0944 | 0.0132 | 0.89% | 0.43% |

| Picture | Auto IoU | One key IoU | Edge error, auto → one key |
|---|---:|---:|---:|
| 144 | 98.54% | 98.54% | 0.1025 → 0.1025 |
| 150 | 98.65% | 98.65% | 0.1022 → 0.1022 |
| 168 | 96.28% | 99.27% | 0.1275 → 0.0653 |
| 180 | 95.56% | 98.43% | 0.1290 → 0.1049 |
| 230 | 99.28% | 99.28% | 0.0892 → 0.0892 |

Both 276-picture Metal renders passed the same seven 9×9 pixel checks.
Mean absolute RGB change from the plate stayed below 1.5 codes on arms
(144, 150, 180, 230), and above 31 in the shadows (144, 150) and fold
(230). Those probes alone missed the sleeve leak.

For a check on actual ink, count pixel changes in the decoded renders on
pictures 136–239 in the rectangle x=[390,1760), y=[550,1910). Erode the
reference-hidden area (matte code <188) by 16 px. Count pixels where the
absolute BGR difference from the unprinted source, converted to gray, is
above 20 codes. This gave **28,489** pixel-frames with automatic coverage,
**589** with the sleeve key, and **0** with the approved matte. The worst
remaining picture was 158, before the correction starts. The threshold
ignores small codec differences; it will also miss low-contrast ink.

## Tracking and failure cases

The visibility mask includes the neckline and silhouette. Leave room for
the matcher's erosion around the reference grid. The original shirt ROI
at y=664 touched excluded pixels, so it was rejected. For a fresh solve
use `--roi 614,720,672,1004 --crop 320,384,1536,1536` with `--visibility
single.mp4` and the same AllTracker settings as the correspondence study.

All 276 pictures tracked using 138 model pictures and no motion
keys. On the same 988 five-picture probes, median / p90 disagreement was
1.06 / 3.12 px, versus 1.04 / 3.14 px with the original solve. On the 27
probes at 98–138 it was 2.57 / 5.43 px versus 2.65 / 5.35 px. The changed
reference rectangle means this is a pipeline check, not a controlled
comparison of tracking accuracy.

On the [gray tee](https://www.pexels.com/video/7677284/) all 100 pictures
tested at 30000/1001 fps had detections. Correspondence and cloth baking
kept 100/100 with `--roi 840,630,220,265`. The wider patch reached an arm.
The silhouette can leave a thin fringe along an outer arm. This test
measures availability, not contour accuracy.

The [cropped striped top](https://www.pexels.com/video/7171511/) failed:
27/64 pictures lost, six flagged for review, seven returns to detection.
All lost pictures decoded black. Do not use that result as a finished matte.
There is no persistent person identity, no distinction between multiple
garments in the same class, and no long-range recovery of a sleeve after
it disappears. Flow confidence can stay high while drifting on plain cloth.
One earlier key at picture 185 propagated all the way to 136 at radius 52,
erasing visible fabric. Keep the radius local and inspect both ends.
