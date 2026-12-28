# Cloth tracking and compositing

[Track a surface](#track-a-surface-natively) ·
[Composite artwork](#composite-artwork-on-a-tracked-surface-metal) ·
[Track format and bank](#surface-track-format-and-bank-packing)

Native surface tracking (`bloodshot track --model surface`), track validation and
surface-bank packing (`src/project/tracking/surface*.blood`), and playback of
`version: 1` surface and pre-baked cloth/depth tracks all run in Blood and Metal
with no external ML runtime. Start with [setup](setup.md) and run commands from
the repository root.

## Track a surface natively

Choose a clear reference picture and a rectangular patch that stays on the
surface. `bloodshot track` reads the first video stream in encoded pixel
coordinates and writes a `version: 1` surface-track JSON to stdout:

```sh
./scripts/bloodshot track --input shot.mov --to 120 --reference 45 \
  --model surface --grid 9 --roi 420,380,360,320 > mesh.json
```

* `--from START` is inclusive (default `0`); `--to END` is exclusive. Surface
  tracks accept 2–10,000 frames and up to 64 MiB of JSON.
* `--reference N` is the absolute seed picture in `[START, END)` (default
  `START`). Tracking runs independently in both directions from the reference.
  Before the reference, the tracker buffers up to 512 MiB of grayscale pixels
  at a time (64 pictures per chunk at UHD), decoding longer spans backward in
  chunks; bidirectional mode accepts up to 4096×2160.
* `--roi X,Y,W,H` is drawn at `--reference`. Both `W` and `H` must be at least
  128, and both `(X, Y)` and `(X+W, Y+H)` must be pixel centers inside the frame.
* `--grid 5|9` sets vertices per axis (default `9`). Omit `--mask` and
  `--recover` with `--model surface`.
* On loss, the frame emits `status: "lost"`, `null` geometry and one of six
  reasons (`weak_support`, `planar_degenerate`, `planar_fold`, `texture`,
  `singular`, `fold`). The tracker does not reacquire after loss; start a new
  track after a gap.
* `--model cylinder` emits the same surface mesh JSON for a straight printed
  wall when given `--wall top_x,top_y,radius,bottom_x,bottom_y,radius[,degrees[,interior[,max_gap]]]`.
  Run `./scripts/bloodshot track --help` for cylinder bounds and planar models
  (`translation`, `similarity`, `affine`, `homography`).

The artwork never enters tracking. Preview and playback need only the JSON.

## Composite artwork on a tracked surface (Metal)

Put the artwork above the movie in a project matching the movie dimensions, and
attach a `version: 1` surface track (plain mesh, or with pre-baked `cloth`
and/or `depths`) with `pin`. Run `./scripts/bloodshot project schema --section pin`
for the full schema.

```json
{
  "path": "cloth.json",
  "plate": "clip1",
  "loss": "hide",
  "cloth": {"deformation": 1, "shading": 1, "sheen": 0.05, "occlusion": 1, "relief": 1}
}
```

* Set `plate` to the source movie clip ID (required for variable-frame-rate
  footage and retimed plate clips). Set `loss` to `"hide"` to drop lost frames,
  `"hold"` (default) to hold the last good pose, or `"error"` to fail if a
  visible frame is missing or lost.
* The fitted artwork maps to the whole patch. Surface tracks work with
  `project follow`, retimes, trims, holds and shutter taps.
* Each `cloth` control takes `0..1` and requires a `cloth` object on the track.
  Defaults are `deformation: 1`, `shading: 1`, `sheen: 0`, `occlusion` equal to
  `deformation`, and `relief: 1` (blends vinyl and foil reflection directions
  between lighting gradients at `0` and baked surface normals at `1`).
* To check attachment or lighting alone without moving shadows pulling the print,
  set `deformation: 0`, `shading: 1`, `occlusion: 0`. Turn all controls off
  (with no active `material`) to recover the plain base mesh. Inspect resolved
  settings under `pose.mesh.cloth` with `project inspect`.
* Cloth and depth-sheet playback run on Metal (macOS); the Linux host supports
  plain surface meshes only (see [Linux setup](setup.md#linux-headless)).

### Print finishes (Metal)

Add `material` next to `cloth` on the artwork pin to shade the print without
changing the baked track or bank:

```json
{
  "path": "cloth.json",
  "plate": "clip1",
  "loss": "hide",
  "cloth": {"deformation": 0, "shading": 1, "occlusion": 0},
  "material": {"finish": "embroidery", "strength": 1, "light": -135, "scale": 1}
}
```

| `finish` | Appearance |
|---|---|
| `ink` | Matte screen print with fine crossed threads |
| `embroidery` | Raised border, directional satin stitches and filament highlights |
| `vinyl` | Smooth pigment, soft reflection and a bright bevel |
| `foil` | Tinted metal reflecting a pattern of studio lights (use amber artwork for gold) |

Only `finish` is required. `strength` blends from the plain look (`0`) to the
finish (`1`, default). `light` is degrees clockwise from artwork right (`−180`
to `180`, default `−135`). `scale` sets detail size (`0.5` to `3`, default `1`).
Omit `material` or set `strength: 0` to bypass it. `project inspect` reports the
resolved values under `pose.mesh.material`. Finishes share one packed bank,
modify only premultiplied RGB, and estimate edge relief from artwork alpha; they
do not move artwork, change coverage or cast new shadows.

### Foreground mattes

Cut out hands, sleeves or motion-blurred edges in one place. Add a synchronized
matte clip (white for visible fabric, black for foreground) to the project and
attach `"matte": {"clip": "mask", "mode": "luma"}` on the artwork clip, where
`mask` is the matte clip ID. The player applies linear luma once at full
resolution. When using an external matte with a pre-baked cloth track, set
`occlusion: 0` so coverage is not applied twice.

## Surface track format and bank packing

[src/project/tracking/surface.blood](../src/project/tracking/surface.blood),
[src/project/tracking/surface_cloth.blood](../src/project/tracking/surface_cloth.blood) and
[src/project/tracking/surface_bind.blood](../src/project/tracking/surface_bind.blood) validate and
pack `version: 1` JSON tracks into one immutable word bank indexed per frame and
shutter tap by [src/project/host/project_surface.blood](../src/project/host/project_surface.blood).
There is one surface-track format (`version: 1`); any other `version` is rejected.
See [ARCHITECTURE.md](../ARCHITECTURE.md#material-correspondence-and-tracked-cloth)
for the shader and ABI layout.

* **Top-level fields:** required `version` (integer `1`), `model` (`"surface"`),
  `width` and `height` (`129..8192`), `from` and `to` (`2..10,000` frames),
  `reference_frame` in `[from, to)`, `grid` and `frames`. Optional `cloth` and
  `depths` may be supplied independently or together. Exact key sets are enforced.
* **`grid`:** `cols` and `rows` (`2..17`), `coordinates: "pixel_centers_0_based"`,
  `order: "row_major_top_down"`, `diagonal: "tl_br"`, and `reference` (a regular
  row-major rectangle of `cols * rows` `[x, y]` points inside the image). All
  vertex coordinates must stay within `±65,536` px.
* **`frames`:** one record per picture in `[from, to)` with `frame`, `status`
  (`"reference"`, `"tracked"` or `"lost"`), `reason` (`null` when live; one of
  the six loss codes above when lost), `vertices` (`null` on loss), `confidence`
  (`cols * rows` numbers in `0..1`, all `0` on loss), `matches` (`0..384`),
  `inliers` (`0..matches`), `support` (`0..1`) and `min_area_ratio` (`>= 0.14`
  on live frames without `depths`; `null` on loss and whenever `depths` is
  present). The reference frame cannot be lost.

| Section | Fields | Encoding and constraints |
|---|---|---|
| Base mesh (required) | `grid`, `frames` | Rejects folded or overlapping projections; perspective divide |
| `cloth` (optional) | `axis`, `source`, `fields`, `height_axis`, `heights`, `gains` | `axis` `9..129`; `source` `"depth"` or `"depth+normals"`; `fields` stride 6 `[du, dv, gain, sheen, coverage, height]` (`null` on loss); `height_axis` `(axis+1)..513`; `heights` base64 LE signed `i16` in `[-16384, 16384]`; `gains` base64 `u8` (`height_axis²` bytes, `sqrt(gain) * 192`) |
| `depths` (optional) | `depths` | One row of `cols * rows` values in `0..1` per frame (`null` on loss); larger is nearer; orthographic sheet allowing overlaps |

UV displacements (`[-4096, 4096]`, zero on the corresponding patch border) and
signed heights use scale `1/32768`; `gain` (`0..16384`), `sheen` (`0..4096`) and
`coverage` (`0..4096`) use `1/4096`. Every bilinear cell corner of a cloth warp
must keep a positive-definite symmetric Jacobian so folds compress without
inverting UVs. Each dense sample packs `(gain << 16) + z + 16384` into an exact
24-bit `f32`. Metal uses the dense height and gain plane for close-ups and fades
back to `axis` when minified; `project inspect` reports both `axis` and
`height_axis`.

**Bank record tags.** Plain meshes begin with `cols` (`2..17`). Optional
sections use a negative leading tag word: `−1` (`cloth`), `−2` (`depths`), and
`−3` (`depths` + `cloth`).

**Overlapping sheets (`depths`, Metal).** When `depths` is present, each moving
material vertex carries a depth in `0..1` (larger is nearer, shared scale across
time) and renders as an orthographic sheet so overlapping folds are allowed.
Back faces and transparent texels write depth so hidden flaps do not bleed
through blank fabric.

**Budgets.** Each track file is capped at 64 MiB (`67,108,864` bytes in
[src/project/tracking/pin_track.blood](../src/project/tracking/pin_track.blood)). Each ordinary
grid fits within `4,194,304` words, and all pins including dense height/gain
planes share a `16,777,216`-word render bank.

Evaluation notes live in `perf/`:
[correspondence](../perf/cloth-correspondence.md),
[tracking](../perf/cloth-tracking.md),
[mattes](../perf/cloth-matte.md),
[materials](../perf/cloth-materials.md),
[depth](../perf/cloth-depth.md),
[visibility](../perf/cloth-visibility.md) and
[registration](../perf/cloth-registration.md).
