# Cloth finishes across eight shots

The offline comparison evaluated the same
artwork, mesh, control values and matte in every column of a shot. The four
columns were native Metal renders, cropped identically and with frames repeated
as needed to compare the different source rates at 30 fps.

## What passed

- The original pink shirt project with no finish matched **276/276** saved
  pre-encode BGRA8 frame hashes. Strength zero also takes the bypass path.
- All **32** transparent stills (four finishes × eight shots) matched the
  corresponding bypass alpha byte for byte. None of the sampled solid
  artwork pixels (alpha >244) reached code 254 in any RGB channel in these
  stills. The transparent proofs isolate the print before any project matte.
- The final tracks contained **1,108/1,108** usable mesh records. This is
  coverage on selected ranges, not proof that every vertex stayed on the
  same fibre. See the two difficult cases below.

## Iterations

Only the pink shirt, gray tee and cream hoodie were used to tune the shader.
All other material renders used the frozen fourth version. Fitting a track
and choosing a foreground mask are separate from the material test.

| Version | Pink foil p95 change | Gray | Cream | Pink spatial σ |
|---|---:|---:|---:|---:|
| Initial | 31 | 6 | 4 | 32.37 |
| Highlight shoulder, softer reflections | 18 | 2 | 2 | 32.64 |
| Bounded light slope, broader bands | 10 | 1 | 1 | 32.28 |
| Final | 8 | 1 | 1 | 30.90 |

On the initial pink, gray and cream stills, 3.20%, 7.99% and 4.04% of the
solid foil pixels respectively hit the clipping threshold. A shared shoulder
on the largest premultiplied channel keeps the other channels in proportion.
The slope limit reduces the effect of a moving cast shadow on a reflected
strip. Spatial contrast is included because a flat fill would otherwise
win the stability test. This metric includes real changes of light as well
as shimmer; minimizing it alone is not the goal.

## Inputs and settings

Pexels IDs link to the source videos. Ranges start at zero. `ROI` and `crop`
are x,y,width,height in the encoded plate. The benchmark uses the existing
[pink crop and approved solve](cloth-correspondence.md); for the other
sources use the HD renditions below. The project archive, movies, model
weights and manually drawn corrections are not part of this repository.

| Shot | Size | Frames | ROI | Crop | Solver | Visibility |
|---|---|---:|---|---|---|---|
| [Pink](https://www.pexels.com/video/9558220/) | 2048² | 276 | 614,664,672,1060 | 320,384,1536,1536 | AllTracker step 2 | Approved manual sleeve matte |
| [Gray](https://www.pexels.com/video/7677284/) | 1920×1080 | 100 | 840,630,220,265 | Full | Flow | Automatic garment |
| [Cream](https://www.pexels.com/video/6322569/) | 2048×1080 | 120 | 920,569,345,335 | 570,300,1000,780 | Flow | None |
| [Black](https://www.pexels.com/video/6323284/) | 1080×2048 | 120 | 298,1060,426,412 | 70,700,908,1024 | Flow | None |
| [Red](https://www.pexels.com/video/7415944/) | 1080×1920 | 210 | 325,885,420,446 | 30,525,1020,1280 | AllTracker step 2 | Automatic + drawn sleeve contour |
| [Stripes](https://www.pexels.com/video/7171511/) | 1080×1920 | 90 | 260,436,610,546 | 0,0,1080,1380 | AllTracker step 2 | Shot-specific fabric color key |
| [White](https://www.pexels.com/video/6321872/) | 2048×1080 | 96 | 890,496,282,292 | 500,210,1050,860 | AllTracker step 2 | Automatic garment |
| [Loose fabric](https://www.pexels.com/video/7677254/) | 1920×1080 | 96 | 650,352,510,440 | 185,0,1510,1080 | AllTracker step 1 | None |

Use `bloodshot correspond` with the table settings, the default 9×9 grid and
`--reference 0`. For the AllTracker rows use standard weights and MPS.
Where a matte is present, give it to `correspond --visibility`, `cloth
--external-matte` and the project's luma matte clip. Use `deformation: 0`,
`occlusion: 0`, `shading: 1`, `sheen: 0.008`, and the default finish settings.

The red solve lost 87 pictures with local flow, four with long-range
observations, and zero after also excluding the crossing sleeves. A garment
classifier includes the sleeves. The striped shot lost 33, then 11, then
zero after adding a color key and moving the original ROI off the background.
Neither is an automatic segmentation success. The last two clips used no
manual masks. The loose fabric lost 33 pictures at step 2; running the model
on every picture recovered coverage without changing the evidence thresholds.

## Measuring light and attachment separately

For the light test replace the artwork with a solid sRGB (37,42,51) square,
900 px per side. Render only the print over black, omitting the plate and
project matte and supplying the source rate on the pin. Encode H.264 at
quality 10. For each of 36 pictures, bilinearly sample the 9×9 screen grid at
96×96 coordinates spanning [1.1,6.9] on both grid axes. Remap the decoded
image there, blur 5×5 at σ=1, then convert to grayscale. Subtract the bypass
sequence. Report p95 absolute frame difference of that residual in 8-bit
codes. Spatial σ is the mean per-picture standard deviation before subtraction.

| Shot | Proof frame | Swatch start | Ink | Embroidery | Vinyl | Foil |
|---|---:|---:|---:|---:|---:|---:|
| Pink | 72 | 108 | 1 | 2 | 3 | 8 |
| Gray | 25 | 30 | 1 | 1 | 1 | 1 |
| Cream | 63 | 56 | 1 | 1 | 1 | 1 |
| Black | 83 | 20 | 1 | 1 | 1 | 2 |
| Red | 60 | 72 | 1 | 1 | 1 | 2 |
| Stripes | 23 | 2 | 1 | 1 | 1 | 3 |
| White | 42 | 18 | 0 | 1 | 0 | 1 |
| Loose fabric | 27 | 24 | 3 | 5 | 12 | 26 |

For attachment, find up to 160 Shi–Tomasi points per start on visible
fabric, eroding any matte by 14 px. Track five frames with Lucas–Kanade;
require cycle error <0.8 px, agreement between 31 and 49 px windows <1.5 px,
patch correlation >0.90 and UVs inside [0.02,0.98]. Compare the resulting
endpoint with projection through the tracked grid. This is a fresh probe
set, not the 988 probes in the original correspondence study.

| Shot | Accepted pairs | Starts with evidence | Median / p90, source px |
|---|---:|---:|---:|
| Pink | 4,917 | 219/271 | 1.34 / 4.42 |
| Gray | 13,347 | 95/95 | 0.22 / 0.43 |
| Cream | 15,895 | 115/115 | 0.14 / 0.33 |
| Black | 11,950 | 115/115 | 0.08 / 0.16 |
| Red | 15,480 | 196/205 | 0.17 / 0.43 |
| Stripes | 355 | 62/85 | 2.33 / 23.75 |
| White | 13,055 | 91/91 | 0.08 / 0.20 |
| Loose fabric | 3 | 3/91 | Insufficient; all three disagree badly |

The black hoodie barely moves. The striped shirt leaves the frame, its
repeated pattern admits false matches, and a hand covers part of the logo.
The loose fabric has fast-changing highlights and almost no persistent
texture. Its three matches have a median discrepancy of 331 px. It is an
unverified stress case, not a placement success. Evaluate these two with
known material markers before claiming accurate attachment.
