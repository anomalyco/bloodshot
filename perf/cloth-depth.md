# Cloth relief from depth and normals

These notes record an offline comparison built from the pink shot using a proxy
and the baked v4 grid. After placing artwork and exporting a project,
`./scripts/bloodshot project render path/to/project.json -o result.mp4` runs
the native Metal renderer, with placement baked into the PNG at export.

## What to use

Start with depth alone. It takes one local inference pass, makes reflective
finishes less sensitive to pigment changes and shadows, and was steadier
than adding the normal model on the pink clip. Add normals when the smaller
creases matter. The difference is easiest to see in the normal view and in
the bend of the foil highlight near the hem. Both options keep diffuse
illumination from the source. Neither fixes a bad track.

## Measured on Apple M4 Pro, 16 GPU cores, 48 GB unified memory

Time includes process startup, source decode, inference and writing the
cache. It excludes finding the mesh, baking the fields and rendering. Cold
starts, concurrent GPU work and the model's resolution affect these times.

| Cache | Input | Elapsed |
|---|---|---:|
| Depth Anything V2 Small, long edge 518 | 8 shots, 1,108 pictures | 64.90 s |
| Same, pink shirt only | 276 pictures | 17.69 s |
| Same, striped knit only | 90 pictures | 6.26 s |
| Marigold Normals v1-1 fp16, long edge 384, 1 step | Pink shirt | 261.47 s |
| Same, striped knit | 90 pictures | 44.30 s |

For the square plate, warm inference alone had a 47.7 ms median at 518² and
134 ms at 770² across eight pictures each. Measured with MPS, PyTorch 2.15.0,
torchvision 0.29.2, diffusers 0.43.0 and transformers 5.27.1.
The ViT-S checkpoint SHA-256 is
`715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`.
For the baked height and gain fields, see the
[surface track format](../docs/cloth.md#surface-track-format-and-bank-packing).

## A/B protocol

Use the exact [eight-shot meshes and mattes](cloth-materials.md), with
`deformation: 0`, `shading: 1`, `sheen: 0.008`, `occlusion: 0`, default
foil and v4 `relief: 1`. Only the baked fields change. Re-render each
36-frame swatch window and its no-finish control, sampling a common
96×96 material-space grid. As in the original test, report the 95th
percentile of absolute one-frame differences in the foil-minus-control
gray levels. A smaller number means less movement in the reflection;
that can include suppressing real motion, so it is not a realism score.

| Shot | Brightness | Depth | Depth + normals |
|---|---:|---:|---:|
| Pink | 8 | 6 | 8 |
| Gray | 1 | 1 | — |
| Cream | 1 | 1 | — |
| Black | 2 | 1 | — |
| Red | 2 | 1 | — |
| Stripes | 3 | 1 | 1 |
| White | 1 | 1 | — |
| Loose fabric | 26 | 26 | — |

Both normal-fusion clips were development shots. We tried normal correction
weights of 0.45, 0.68, 0.82 and 1.0. Pink p95 measured 7, 8, 8 and 9 codes;
stripes measured 1, 1, 2 and 2. We chose 0.68 to retain more local shape
than the lowest setting without raising p95 on stripes. Pink spatial standard
deviation was 30.90 for brightness, 30.78 for depth and 30.81 for fusion.
The 90th percentile slope magnitude on the full pink chart rose from 0.311
to 0.449 with normals. That measures stronger detail, not ground truth.

On both fusion runs the packed gain and coverage channels matched the
depth-only run exactly. The earlier v3 pink foil project also matched all
276 pre-encode frame hashes after the shader change.

## Limits

Depth is relative, not metric. A per-picture percentile span fixes its scale;
changes in the visible scene can still change that scale. Foreground edges
can contaminate the estimate even after erosion. The height under a matte
is an extension of nearby cloth, not a measurement. The solver does not
order intersecting layers. In particular, the loose fabric still has poor
independent correspondence evidence, and the striped shirt still leaves the
frame. Do not infer tracking accuracy from the presence of a height field.

## Relief sampling resolution

The two grids were compared offline on the **Fold · F55** crop.

The original full-shot bake reduced the pink shirt's 518² inverse-depth
and 384² normal estimates to a single 49² material grid. On the 672×1060
reference patch each cell spanned 14×22 source pixels. Smoothing and taking
a central difference of the height field lost fine creases even when the
model detected them.

With `--axis 49 --relief-axis 193` the lighting and deformation grid stays
the same. The second plane samples the original predictions at 193² material
positions (3.5×5.5 source pixels between samples at the reference). These
are **samples of estimates**, not 193² independent measurements. A 384²
full-image model has about 126×199 input pixels on this patch.

Compare the source below the 27 at picture 55. The lower folds separate
in the dense normals. Depth is still relative, and the algorithm does
not reconstruct individual yarns.

| Input and bake | Pink foil p95 change | Stripes foil p95 change |
|---|---:|---:|
| Original 518 depth + 384 normals, single grid | 8 | 1 |
| Same predictions, separate 193² height | 8 | 1 |
| 1036 depth + 384 normals, separate 193² height | 9 | — |

Same 36-picture swatch test as above. The denser map does show more
motion in the normals themselves: on the full pink chart the p95 angle
between successive normals increases from 4.47° to 6.68° (8.20° for
1036 depth). This includes actual moving folds and estimation noise.
The 518 result is the interactive example. The 1036 run took 186 s for
276 frames. Higher inference resolution was not required to recover the
lost detail in this example.

The pink track grew from 17.8 to 45.2 MB. The dense plane uses more memory
at load time; it is optional. All six coarse field channels stayed identical
for both the pink and striped bakes with the same input caches, and all
276 original v4 foil frame hashes matched after the renderer change.

## Racing: the letter crossing the fold

In the offline Racing comparison at frame 72 (**Before** vs. **Fold fit**),
the diagonal crease continues through the R and A. On the old render
the top of the R bridges the crease and the shadow widens inside the letter.

The original HD preset used a 193×193 height plane for reflections, but
sampled illumination at 49×49 and kept UV deformation off. The new bake uses
`--folds --axis 49 --relief-axis 193` on the same inputs. The foreground
matte is still applied once. Shading follows the 193×193 samples. The UV fit
compresses across a narrow luminance valley only where there is also local
curvature. This heuristic cannot prove an overlap or identify a shadow on
an already curved surface.

In a first pass, a single-frame correction jumped by 46 reference pixels
during the release. Smoothing the UV correction over at most two neighbors
in each direction and limiting its magnitude reduced the maximum to 14.2 px
across frames 0–129, and to 5.0 px across frames 65–84. Those values are the
largest frame-to-frame differences across all UV grid samples, scaled by the
reference patch dimensions. They are **not** measurements of fibre slip.

On both the pink and striped clips the tracked vertices and height planes
were identical to the preceding HD bake. On the striped shirt the 99th
percentile correction through picture 47 was zero. Replaying the existing
v5 pink foil project with this renderer matched all 276 prior frame hashes.
The new v6 track is about 58 MB on the pink shot. Keep the v5 project for
a smaller file or when the shot does not need the correction.
