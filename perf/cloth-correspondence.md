# Keeping a logo on the same shirt fibres

> **Historical note:** This note records pre-migration evaluation results; the `bloodshot correspond` and `bloodshot cloth` commands were removed when the repository moved to pure Blood.

## Implementation results: source-driven correspondence

`bloodshot correspond` replaces the pose-interpolated demo grid. It requires the
source movie and a reference rectangle. The run below also uses the existing
foreground **mask** and AllTracker, with no motion keys. It does not use the
old mesh, the logo, held-out labels or normals as tracking inputs.

### Shirt shot

The [shirt shot](https://www.pexels.com/video/a-man-wearing-a-shirt-while-posing-9558220/)
uses a 2048 × 2048 crop at 25 fps. These are the settings for the local test
plate and its prepared hand mask; the footage and masks are not bundled.

```sh
./scripts/bloodshot correspond --input shirt.mp4 --to 276 \
  --roi 614,664,672,1060 --crop 320,384,1536,1536 \
  --visibility hands.mp4 --alltracker ../alltracker --weights standard.pth \
  --device mps --step 2 -o mesh.json --report evidence.json
./scripts/bloodshot cloth --input shirt.mp4 --track mesh.json \
  --external-matte visible.mp4 -o cloth.json
```

The output has 276 valid records, including the reference. The smallest triangle
area was 39.7% of its reference area. Baked shading is enabled in the proof;
extra brightness-driven displacement is off. The comparison uses the same shirt,
artwork and frame indices.
Only 45 of the previous 276 pictures used any native tracking; the rest used
interpolated placement keys. The new solve uses no placement keys. The final
composite uses a separate full-resolution luma matte with a hand-corrected
sleeve contour. This is not an automatic segmentation benchmark.

Five-frame endpoint disagreement in **source pixels**. For each previous
screen probe, invert the new grid at the **same starting screen position**,
then project that material coordinate five frames later. This avoids credit
for changing the initial placement. The 988-probe set was used during
development. These are image matches, not ground-truth material points.

On the unprinted plate, track Shi–Tomasi features with pyramidal Lucas–Kanade
using 31 and 49 px windows. Require forward/backward error below 0.8 px,
agreement within 1.5 px, patch correlation ≥0.90, and a visible patch at both
ends. Only 152 of 271 possible starts had usable matches. Low texture and
rapid motion reduce coverage. Each row requires both endpoints in its interval.

| Frames | Probes | Previous median / p90 | Correspondence median / p90 |
|---|---:|---:|---:|
| All usable pairs | 988 | 8.53 / 31.46 | 1.04 / 3.14 |
| 0–50 | 114 | 19.15 / 35.10 | 1.71 / 5.39 |
| 61–88 | 245 | 1.23 / 2.85 | 1.08 / 2.45 |
| 98–138 | 27 | 46.97 / 89.09 | 2.65 / 5.35 |
| 139–233 | 292 | 7.39 / 25.24 | 0.62 / 1.90 |
| 234–275 | 197 | 14.60 / 25.68 | 1.09 / 2.58 |
| 133→138 only | 8 | 82.16 / 94.10 | 2.61 / 5.46 |

Per-start median error decreased from 15.73 to 1.45 px across 152 starts;
137 improved. Restricting the set to the 634 probes that start on ink in
**both** layouts gives 8.44 → 1.09 px median and 30.24 → 3.44 px p90.
At (1096,1198) between frames 133 and 138, the shirt cue moved down 7.05 px,
the prior print 79.63 px and the new material coordinate 6.27 px.

### Marker measurements

Download `C01-10.zip` from the [GMU DOT dataset](https://doi.org/10.13021/ORC2020/XXLVXM).
[Li et al.](https://fluorescentdot.github.io/) projected invisible fluorescent
markers onto unmarked camera views. We use `cam001` in four recordings.

> **Historical note:** The pre-migration `bench-correspond` harness was removed when the repository moved to pure Blood; retrieve it from git history to replay these runs.

The historical harness ran on `C01-10.zip` with `--scene C05` for the
classical solver, adding `--alltracker ../alltracker --weights standard.pth`
for the second mode. Both runs solved all 599 pictures
from a fixed crop and rectangle, reading point labels only after
solving. Score 160 interior IDs × 598 non-reference pictures. Missing results
count against the 3 px fraction. Median and p90 are conditional on coverage;
all eight runs here had 100% coverage.

| Scene | CPU flow + reference, median / p90 | Within 3 px | + AllTracker, median / p90 | Within 3 px |
|---|---:|---:|---:|---:|
| C01 | 3.02 / 7.00 | 49.6% | 2.01 / 10.59 | 61.3% |
| C02 | 0.86 / 1.87 | 97.7% | 0.80 / 1.62 | 99.4% |
| C05 | 2.42 / 7.28 | 59.1% | 1.00 / 2.09 | 97.8% |
| C07 | 1.07 / 3.14 | 89.0% | 0.80 / 1.63 | 99.6% |

C01 and C07 informed development. C02 was checked on an intermediate build.
**C05 was held back until the final solver**; its crop and rectangle were
chosen from the first unmarked image. C02 and C07 labels use twice the
decoded pixel scale. Do not compare raw pixel thresholds across resolutions
as if they were the same. C01 is still a failure case: long-range anchors
reduce median error but increase tail error. Internal support denotes available
evidence, not a guarantee of accuracy. For difficult material, inspect the
track and correct visible points before accepting a render.

Tested with Python 3.14, OpenCV 5.1, PyTorch 2.15, Apple MPS, 512² model input,
step 6 on DOT. [AllTracker](https://github.com/aharley/alltracker/tree/e7553135e7b361590dbccd10e2b274b024f41cd6)
standard weights SHA-256 `ffd9ebcfb6d206d594b646999a150540f92c049cf9b2bf940facf7123f62aa1d`.
The experimental comparisons included tiny versus standard, raw versus
high-pass input, adding a second DIS pass, constant versus confidence-weighted
anchor pulls and different bending strengths. Extra flow passes changed shirt
error little. The shipped solver uses raw RGB model input, locally normalized
flow, and reserves strong absolute pulls for high-confidence model samples.
