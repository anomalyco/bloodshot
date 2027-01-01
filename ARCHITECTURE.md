# Architecture

A film is a Blood program whose `Scene` is a pure function from a `u64` nanosecond timestamp to
one frame. One executable verifies the film on the CPU, scrubs in a preview window, and renders
1080p60 through Metal.

The engine is Blood over `pkg/ui` (UI runtime), `pkg/audio` (zero-allocation studio DSP), and
`pkg/audio/sfx` (procedural SFX, foley, modal, granular, cinema, and velvet synthesis on `audio.sfx.Track`),
all pinned read-only from the upstream Blood toolchain snapshot, plus an Objective-C host in
`src/mac/` for Metal post-passes and AVFoundation.

- **Linux (`src/linux/`):** `src/linux/canvas.c` arms a one-shot `pkg/ui` callback before each
  headless draw. It borrows the wgpu encoder and sRGB target, draws geometry, and accumulates
  layers and the shutter in linear RGB (some filters round-trip through the CPU between UI
  submission and layer composition). Only the final sample is read back for the FFmpeg pipe. The
  separate linear project path decodes Rec.709 frames with libavcodec and composites associated
  EXR plates without crossing BGRA8. See [Linux support](docs/setup.md#linux-headless).
- **Windows (`src/win/`):** mirrors the Linux host. `src/win/canvas.c` shares the CPU reference
  passes; `src/win/text.c`, `src/win/outline.c`, `src/win/image.c`, `src/win/custom.c`, and
  `src/win/track.c` provide native DirectWrite, WIC, and Win32 implementations (`src/win/png_check.h`
  validates PNG chunks and IDAT deflate streams before WIC decode, also used in `src/linux/trace/maps.c` on Windows).
  `src/package.blood` lists the exact `c_sources` for each platform link.

## 1. The compile-time DAG

`src/package.blood` loads `src/` as five batches. Each batch names only itself and earlier batches:

```
core  <  scene  <  verify  <  host  <  leaf
```

| Batch | Folders | Responsibility |
|---|---|---|
| `core` | `src/core/`, `src/core/math/`, `src/core/anim/` | Time (`Fps`, `Span`, `Stagger`), `CompiledTimeline`, `Ease`, springs, `Seq`/`Prop`, `ReelPlan`, `BeatGrid`, linear algebra/L-BFGS-B/rationals, temporal keyframes |
| | `src/core/color/`, `src/core/noise/`, `src/core/space/` | Color transforms, procedural noise fields, and 3D layer-space transforms |
| | `src/geometry/mesh/`, `src/geometry/io/`, `src/geometry/sdf/`, `src/geometry/svg/` | Procedural meshes, splines, KD-tree, OBJ/glTF/GLB I/O, dense/sparse SDF meshing, and reusable SVG path geometry |
| | `src/shading/materials/`, `src/shading/texture/`, `src/shading/grade/`, `src/shading/stamps/` | `Material3D` and `pkg/materials` adapter, 2D/3D textures, `CinemaGrade`, `ShaderKind`, `Surface`, `InkWater`, and custom shader stamps |
| | `src/scene/`, `src/scene/assembly/`, `src/scene/camera/` | `Scene3D` and ABI packets, lighting/daylight/IES, budgets, `bloodshot.shot` 3D assembly DSL, and 3D cameras |
| | `src/character/rig/`, `src/character/solve/`, `src/character/motion/`, `src/character/mesh/`, `src/character/eval/` | 2D/3D rigs, visemes, skeletal solvers, locomotion/dynamics, skinning/BVH, and evaluation benchmarks |
| | `src/sim/fracture/`, `src/sim/pyro/`, `src/sim/organic/`, `src/stage/layer/` | Fracture/glass-chip, plume/cryo/ember/discharge, and groom/growth geometry/descriptors (referenced by `src/scene/`), plus plain-data `LayerTransform`/`LAYER_MAX`/`LensCard` specs |
| `scene` | `src/sim/`, `src/sim/fluid/`, `src/sim/impact/`, `src/sim/liquid/`, `src/sim/waves/`, `src/sim/mpm/`, `src/sim/river/`, `src/sim/sand/`, `src/sim/particles/`, `src/sim/rigid/`, `src/sim/deform/`, `src/sim/xpbd/`, `src/sim/avbd/`, `src/sim/contact/`, `src/sim/hair/`, `src/sim/solid/` | Cloth/terrain/sand slopes/surface marks, fluid/wet-film, splash-impact crown, narrow-band APIC 3D liquid, FFT ocean/iWave/rivulets, unified MLS-MPM (sand/snow/mud/elastic), river/watershed, stateless particles and dust billows, rigid-body/vehicle, plastic-yield crumple, unified small-steps XPBD (cloth/softbody/rod), coupled CPU AVBD cloth (`AvbdWorld`), shared exact-predicate/BVH/CCD contact and mesh colliders, implicit Cosserat hair (`HairWorld`), and Cartesian FCM soft-body (`SolidWorld`) solvers |
| | `src/stage/`, `src/stage/camera/`, `src/stage/text/`, `src/stage/shape/` | `Stage`, `Scene`, frame evaluation, 2.5D `CameraRig`/`LensPose`, typography and metrics, and vector shapes |
| | `src/stage/effects/`, `src/stage/transitions/`, `src/stage/kit/`, `src/stage/comp/`, `src/stage/tracking/` | Layer effects, transitions/impulses, screen-life kit (including `audio_draw`), compositions, and CPU tracking |
| | `src/audio/`, `src/edit/` | WAV/BS.1770-4 facade (`pkg/audio`), `SampleKit`, `MixGraph`, `Ensemble`, analysis, and NLE edit sequences |
| `verify` | `src/verify/`, `src/verify/measure/`, `src/verify/picture/`, `src/verify/audio/`, `src/verify/scene/` | Picture/temporal rules, reference comparison and AOV metrics, flash/flicker/seam QA, audio QA, and 3D clearance, simulation QA (`SimQaReport`), and fluid gates |
| `host` | `src/host/ffi/`, `src/host/capture/`, `src/host/encode/`, `src/host/io/`, `src/host/viewer/`, `src/host/worker/` | `Host` FFI, capture/shutter loop, streaming encoders, asset/audio/EXR/PBR-cache I/O, interactive preview/viewer, and viewer worker/IPC |
| | `src/host/commands/`, `src/host/measure/`, `src/host/image/`, `src/host/qa/`, `src/host/character/`, `src/host/tracking/`, `src/host/tests/` | Film CLI/params, measure/probe, image/flash-limit, and QA CLIs, performance and tracking hosts, and host/GPU/path-tracer tests |
| | `src/project/doc/`, `src/project/schema/`, `src/project/ops/`, `src/project/render/`, `src/project/media/`, `src/project/plate/` | Project documents/JSON/manifests, schema contract, edit ops, render/pack/scopes, media/loudness, and stream-plate/EXR |
| | `src/project/text/`, `src/project/tracking/`, `src/project/cleanup/`, `src/project/host/`, `src/project/cli/` | Captions/typography/SVG, pin/stabilize/surface tracking, clone/occlude/qualify, Metal project host, and `project` CLI |
| `leaf` | `src/examples/*/`, `src/cli/`, `src/bloodshot_tests.blood` | Films, standalone CLI entry points, and cross-cutting tests |

- **Scenes work on values.** For example, `src/host/io/audio_files.blood` reads and writes WAV files,
  while `src/audio/` decodes, mixes, and meters in-memory buffers; evaluating a frame never opens a
  file. The only native service below `host` is `TextHost` (`src/stage/text/metrics.blood`) for
  font resolution and glyph metrics.
- **Pure picture verification.** `src/host/capture/verify_scene.blood` times `verify_picture_with_spec`
  and opens the score only if requested checks reach audio (`--fail-fast` stops before reading a
  WAV). Given measured text and the resolved canvas, the picture verdict needs no disk or clock.
- **Namespaces span folders.** Folders group by capability; films still call `bloodshot.verify` and
  `bloodshot.SampleKit.load_default` even though those adapters live in `src/host/`.
- **Pinned Blood packages.** `pkg/audio`, `pkg/audio/sfx`, and `pkg/materials` are copied by the
  [installer](docs/setup.md). Films and `src/audio/` share `audio.Buffer` and `audio.sfx.Track`
  directly with no bridge copy. `src/host/io/audio_files.blood` owns `audio_to_wav`, WAV I/O, the
  sample-kit loader, and the delivery mix (`audio.mix_resampled` for alias-free resampling).
- **Native FFI.** `src/mac/` is not a batch; its `.m` files are compiled under
  `-std=c23 -fobjc-arc -Wall -Wextra -Werror` and export only `bloodshot_*` symbols. Blood calls
  them via two `extern service`s: `Host` (`src/host/ffi/service.blood`, post-passes in
  `gpu_host.blood`, shared `c_last_error_str`) and `TextHost` (`src/stage/text/metrics.blood`).
  Pass specs in `src/shading/`, `src/stage/layer/`, and `src/stage/camera/` name neither; real Metal tests live in
  `src/host/tests/gpu_*_tests.blood` and `src/host/tests/pathtrace_*_tests.blood`.
- **DAG proof.** `./scripts/bloodshot dag` verifies both that every cross-folder edge from
  `blood map src --deps` points to the same or an earlier batch, and that every batch prefix
  loads and type-checks alone in a scratch checkout, tests included.

### Character performance

The `performance` command is an offline producer running natively in Blood via
`src/cli/performance.blood` and `src/host/character/performance_compiler.blood` (including BVH `capture`).
For direct landmark capture, `src/character/solve/direct.blood` fits joint rotations and positions at
each observed time (bypassing action segmentation), and `src/character/mesh/skin.blood` bakes the
21-joint rig. For box-transfer variations, `src/character/motion/behavior.blood` reduces observations
to source-time curves and action boundaries, `src/character/rig/style.blood` plans the new clock
and footfalls, and `src/character/solve/task_solve.blood` fits Kite to the task. The same poses feed the
skinned GLB, load diagnostics, and `motion1` world-position track.

At playback, `src/host/character/performance.blood` loads the track before drawing,
`src/character/rig/performance.blood` samples it without allocating (with floor-held contacts on the
nanosecond clock), and `src/stage/performer.blood` projects joints through the 3D camera math.
Seeks and shutter taps need no inference, Python process, or previous frame. The native
`performance sample` command uses the same loader and sampler; `scripts/performance/verify.mjs`
(Three.js) independently checks the GLB, including skinning and half-frame contacts.

## 2. The frame pipeline

```
Scene.draw(Stage, Sample)                 pure function of t_ns                     src/stage/
  │   slab nodes and text · Sketch strokes · lights · images
  │   shader stamps · pre-comp layers · lens pose · film grade
  ▼
eval_scene_frame_into                     layout → camera → overlays                src/stage/eval.blood
  │   CPU only, zero warm allocations     → ui.FrameBuffers
  ▼
pkg/ui Metal host, headless target        quads · tris · strokes · glyphs · images
  ▼
GPU canvas                                post-pass hook, no CPU readback           canvas_mac.m
  │   0  Scene3D       optional linear plate on the scene queue, then               pathtrace_mac.m
  │                    UI overlays on the flush's own command buffer
  │   1  ShaderStamp   Surface · OpticalBeam · HatchSpan · CausticBar ·             shader_mac.m
  │                    CausticDrop per device pixel; InkWater laid underneath       shader_stamps_mac.m / shader_ink_mac.m
  │   2  LayerComp     each layer on transparent clear, via LayerTransform:         layer_mac.m
  │                    affine resample, group opacity, 0..32 px Gaussian blur
  │                    (LAYER_MAX = 64 flat layers; 8 linear stack slots)
  │   3  MacroLens     ray-cast 3D tilt, 64-tap linear bokeh, upright sharp HUD     lens_mac.m
  │   4  Shutter       steps 0–3 per sample, Hann-weighted in RGBA32F linear,       shutter_mac.m
  │                    resolved to sRGB with motion-masked TPDF dither
  │   5  CinemaGrade   once on resolved frame: bloom, halation, dispersion,         cinema_mac.m
  │                    vignette, grain, ambient key
  │   Plain frames are one copy. Eligible held frames repeat on a matching 128-bit
  │   hash; sampled geometry and multi-tap shutters always draw.
  ▼
Encoder                                   AVAssetWriter (H.264, HEVC, ProRes 4444,  src/host/encode/encoder.blood
                                          audio → AAC) or ffmpeg pipe               avwriter_mac.m
```

### Canvas, shutter, and capture

- **One shutter per frame.** `ShotWindow` bounds exposure, lookahead, and history to the shot at
  the frame centre. `src/host/capture/shutter.blood` measures five poses over that interval, tracking
  shader corners and moving edges after camera and layer transforms. Changing uniforms or clocks
  on custom kernels and fields request at least four taps in automatic mode. When the host
  integrates multiple taps, the path tracer receives instantaneous poses.
- **One description, one implementation.** Each pass is a `copy` struct in `src/shading/`, `src/stage/layer/`, or
  `src/stage/camera/` set on `Stage` (`shader`, `surface`, `layer_begin`/`layer_end`,
  `set_lens`/`set_shot`, `set_cinema_grade`) and one Metal compute pass in `src/mac/`.
  `src/host/capture/capture_post.blood` runs them in the same order for video, stills, strips, beat
  sheets, crops, and the preview window (`capture_scene_gpu_canvas` in `src/host/viewer/preview.blood`
  and `capture.blood`; preview composites onto a headless twin under the 44 pt scrubber).
- **GPU-resident canvas.** `BsDualTex` (`src/mac/metal_shared.h`) views one shared-storage buffer
  as `BGRA8Unorm` and `BGRA8Unorm_sRGB` on one device and command queue. Video writes straight
  into encoder IOSurface buffers; stills, crops, and FFmpeg read back with one `memcpy`. Each
  pass also exposes a standalone BGRA8 entry point for GPU tests. `canvas_mac.m` retains each
  submitted command buffer, waits at the pass boundary, and rejects reads while pending so a UI
  flush timeout can never return the previous frame.
- **Deep float canvas.** `CanvasSpec.deep` (`canvas_film_mac.m`, enabled for JSON projects and
  opt-in for films) keeps linear RGBA16F through layers, groups, adjustments, `MacroLens`, the
  shutter, and `CinemaGrade`, then rounds once with sub-code noise into `BsOutput`: 10-bit 4:2:0
  (HEVC), 8-bit 4:2:0 (H.264), 16-bit 4:4:4:4 (ProRes), 16-bit full-range Rec.709 RGB48
  (`BS_OUT_RGB48` via `film_rgb48` for `.rgb16.mov`, plus 10-bit HEVC and AV1 FFmpeg capture
  converted via built-in `scale` with FFmpeg 8.1+ `flags=unstable` to `yuv444p16le` then
  `yuv420p10le`, no `zscale`/`libzimg`), or BGRA8
  (previews, 8-bit FFmpeg); `--still`, single-view `--stills`, and full-frame `1x` `--crop` write
  16-bit straight-alpha sRGB RGBA PNGs (failing closed on readback error). On macOS, `>8`-bit
  VideoToolbox tracks and lossless PNG-in-MOV tracks decode as 16-bit `64RGBALE` during deep frames
  and linearize on the GPU into premultiplied `RGBA16Float` plates (applying the exact Rec.709
  inverse OETF `film_from_709` for `ITU_R_709_2`-tagged plates), bypassing the 8-bit UI target for
  solo video plates.
- **Linear light and fast paths.** Beams, layer blurs, bokeh, shutter, and bloom add in linear
  light before sRGB encoding. A frame with no stamp, layer, lens, or grade is one copy;
  `CinemaGrade.none()` skips the pass; a pre-comp layer with no visible ink is never flushed.
- **Strict assets and hard budgets.** Unregisterable fonts or undecodable images return `Error`
  (never a silent fallback). Stage defaults to 4,096 triangles, quads, and strokes each, plus a
  separate 256-entry shader-rect upload for the base and each layer (`src/scene/budget.blood`).
  Set `stage.layered_tri_limit = .Some(32768)` before drawing to allow up to 32,768 triangles
  per layer, including canvas triangles. The base stays at 4,096. Mixed layers use one normal
  UI submission with on-demand storage, preserving draw bands, clips and text before effects.
- **Linear `Encoder` and lossless masters.** `Encoder` must end in `close` or `abort`, writing to
  a temp file and renaming on success. `--render target/film.rgb.mov --backend ffmpeg` (without
  a preset) keeps lossless opaque RGB and PCM audio; plain `.mov` selects ProRes 4444.
  `blood run tools.rolls.main -- picture` encodes silent 1080p (and 2160p from 4K) with explicit BT.709
  (`--native` preserves non-16:9 sizes); `join` checks cadence, codec settings, and score length
  before muxing the full WAV once. `tools/score_sync.blood` decodes both channels of a delivered
  file to verify sample count and per-cue offset.

### Reusable readers, live takes, and proofs

- **`SceneReader`.** `SceneReader.open(scene, spec)` keeps the headless window, uploaded fonts
  and images, evaluation space, and post buffers open. `reader.read_bgra(scene, frame, blur, mut dst)`
  serves any in-range ordinal (including repeats and backward seeks) into a tight
  `spec.frame_bytes()` buffer as graded BGRA8, validating field and ray caches each call. The
  reader is linear: always call `reader.close()` (as in `--stills` in `src/host/commands/cli.blood`), and
  reopen for a new canvas, timeline, font, or image bank. Linear plates use a separate path.
- **Film takes (`FilmParams`).** `src/host/commands/params.blood` binds names to typed, bounded inputs,
  `ChoiceParam` variants, and `ParamDomain` invalidation scopes (default `all`).
  `src/project/schema/overlay.blood` resolves edits via `--params --json` before any rig or GPU exists.
  A `motion.take/1` file stores only non-default absolute values and the control signature.
  Patches (`{"base":"<revision>","set":{"cue":"+350ms","camera.azimuth":null}}`) offset time on
  signed values and reset on `null`, rechecking revision under the project directory lock. At
  playback, the overlay precedes transient `--set` flags. (`plate.take/1` is separate: it imports
  a recorded performance into a timeline.)
- **`TakeSource` and `TakeFilm<Pose>`.** `src/host/io/take_source.blood` pairs `SceneReader` with a
  synchronous pipe for resident take previews. Each patch is revision-guarded; pixels
  never cross JSON, and each reply names one atomically replaced file consumed before the next
  seek. Frame-array requests stage full-size plates, verify pose and clock, and publish one
  lossless PNG (leaving the revision intact on failure). A film implements `TakeFilm<Pose>`
  (`bind_pose(film, mut p: FilmParams) -> Pose`, pure and capability-free) and drives its own
  outer record/reuse loop with `TakeSource.request`, `open_reader`, and `publish`, keeping its
  rig and solver when only camera or finish changes and reopening the reader when new resources
  are needed. Rejected poses never reach the rig. Register producers (executable, assets, render
  env) in `src/project/media/live_take.blood`.
- **Inline `motion.take/1` in projects.** The native BGRA project player resolves controls and
  clock via `src/project/media/live_take.blood` (caching declarations and recent poses by producer
  build and declared env; the project stores only the pose, never an executable path).
  `src/project/media/take_player.blood` manages the producer channel across seeks and manifest reloads.
  `src/take_ipc.h` defines the exchange used by `src/mac/take_reader_mac.m` and
  `src/linux/video.c` (also on Windows; `src/linux/video_bind_cache.h` caches the last uploaded
  external image slot and per-reader RGBA buffer for non-live frames): preflight indexes integer presentation starts without
  spawning a producer; playback sends two native `u32`s (slot, picture) and receives tight BGRA8.
  A failed read retires the stream; both the composite and each take source report hashes. POSIX
  uses a private socket pair; Windows builds the player first and passes anonymous pipe handles
  directly from the native host, bypassing Git Bash.
- **Proofs and timing.** `./scripts/bloodshot proof <film> <out> --at ... --replay ...` builds if
  needed and runs `tools/proof_slice.blood`, writing an inspection JPEG (optionally narrowed by
  `--crop x,y,w,h`) and a JSON hashing the **full** decoded RGB pictures in request order.
  `--set` applies to every request including the cold replay; `--against` requires identical
  flags, order, and hashes on the same backend and inputs. Read clocks separately: the compiler
  block reports reuse or Blood `load`/`build` profiles, `elapsed_ms` times proof development, and
  `--stills DIR --at ... --json` reports reader open, per-picture read (eval, GPU, readback, EXR)
  and PNG write, plus `outside_reader_ms` (scene prep, start, exit). On macOS, multi-frame 8-bit
  `--stills` PNG batches encode in parallel through a bounded GCD queue (`src/mac/image_png_mac.m`,
  up to 4 workers and 64 MiB in flight, atomic temp-and-rename). `--stills --resume` clears a
  sibling `.resume.json` when `--crop`, `--strip`, or `--session` writes a matching
  `f<digits>.{png,exr}` (including ASCII case variants on case-insensitive volumes).
- **Still hints and incremental takes.** `FilmCli.still_frames(fps, duration_ns)` returns
  ordered picks (with duplicates) for native-rate `--stills`, exact `--still`, or
  `--match-render`; `last_still` gives the largest pick for causal simulations. Subframes,
  changed cadences, verify, and export take the full path, and neither hint includes neighbor
  shutter taps or retimed clocks. `FilmCli.uses_audio()` reports whether a request reads or writes
  audio (true for bare `--lint` and `--audio-out`, false for silent still/crop/layout/probe runs)
  so films can skip temp WAV synthesis. `FilmParams.take_frame` is a coverage hint (never a physics
  control) so a live take can lazily extend independent meshes during record/reuse while `draw`
  sees only immutable mesh IDs; causal surfaces still advance in order, and batch runs release
  their solver before opening the reader.
- **Distributed rolls.** `tools/rolls.blood` runs disjoint half-open frame ranges against a frozen
  film binary, its runtime assets, and a `plan.json` shot list (`shoot plan.json parts --at ...`).
  Each worker records a digest per RGB exposure and returns a silent MP4 plus JSON; cache hits
  must match program, assets, developer, shutter, sample settings, and picture clock (a pickup
  may swap `film` on one cut). `finish plan.json parts mix.wav film.mp4` checks intervals and
  timestamps, joins without re-encoding, and lays the score once. `"print_crf": 14` sends BGRA
  straight to `--preset print` (hashing encoder input including repeats, converting once to
  limited-range BT.709 at 1,000 ticks/frame); `"scale": 2` enables Retina layout, and a cut may
  override `"samples"`.

### Scene-linear plates, fields, and cameras

- **Scene-linear plates.** A custom base stamp with a reflected `device half4 *` at buffer 0
  writes a cleared RGBA16F radiance background (`1` = diffuse white; optional snapshot at buffer
  2, mipmapped data map at texture 0). Keep the plate present across the shutter. `hdr_mac.m`
  integrates it into RGBA32F separately from the transparent Stage overlay (BGRA8 stamps,
  pre-comps, MacroLens). With bloom enabled, the plate feeds the Dual-Kawase pyramid, red
  emulsion, and diffraction directly (`bloom_threshold > 1` starts the knee in scene radiance).
  Resolve applies AgX, composites the premultiplied overlay in display-linear light, then encodes
  and dithers once.
- **Recorded fields (`FieldSpec`).** Registered in `Scene.fields` (e.g. `Watershed.carve`), a
  field bakes deterministically on first compile in `shader_custom_mac.m` so an isolated seek
  matches a sequential render. For a watershed, the bake builds riverbed, rocks, direct light,
  and diffuse bounce, then `field_step` records depth, depth-weighted elevation, discharge, and
  entrained air on a fixed clock; only the recording survives. `SurveyStock.margin` extends dry
  terrain without altering the solver domain. An optional `Rapids` patch runs `field_detail` on
  its own clock for height and foam without changing bulk flow. `Watershed.track` takes two
  `Sight`s one frame apart (sample pose and anti-aliasing reference); `Watershed.expose` takes
  one; both mount via `Stage.full_frame`. Cache hits require identical model source, input bytes,
  texture sizes, and recording layouts. Metal reflection enforces bindings (`src/shading/stamps/field.blood`):
  buffer 3 = model, buffer 5 = per-exposure cleared integer scatter deposits, buffer 6 = optional
  read-only `field_index` table, buffer 7 = `FieldSpec.view_input` (read only by the view and
  `field_scatter`, reusing baked planes across presentation-only changes; keep per-sample camera
  values in `CustomParams`).
- **Measured crossings.** `Reach` measures routes across forks; `Pulse.at`, `Pulse.when`, and
  `Pulse.between` map score time to distance (including per-branch arrivals). `SurveyPass.Arrival`
  records the first depth crossing per cell (read with `./scripts/bloodshot flow gauge --arrival`);
  `Gauge`, `Heights`, and `Surface` inspect current, cross section, and displacement/foam.
- **Camera moves and scouting.** Camera-axis offsets use distances (`truck`, `lift`, `dolly`) and
  degrees (pan, tilt, roll). `CameraImpulse.at` starts with a velocity step whose `peak` is the
  first excursion; `Handheld.at` adds seeded drift. Sum offsets and call `moved` on a `Survey` or
  `Camera3D` at each shutter sample. `Crane3D` specifies aim, framed world height, yaw, and tilt:
  `a.ride(b, crane_travel(t, start, end, ramp))` holds a constant magnification ratio mid-move;
  `crane_spring(t, start, halfway, end)` joins two critically damped springs.
  `camera.pin_subject(point, aspect, u, v)` trucks and lifts to track a screen path (returning
  `None` behind the eye); `prime(sensor, focal)` returns a `Camera3D` (matching set units), and
  `lead` shifts focus toward the eye without reframing. Pass subject extremes to
  `stage.subject(name, finder, points)` and run `./scripts/bloodshot scout <film>` (optional
  `--beat NAME`) for CPU signed pixel clearance, peak centre displacement, `at` picks for
  `--stills`, and `zoom_to_90pct` (null if behind the eye; `FrameBounds.include`/`zoom_to` expose
  the same fit in code).
- **Checking motion.** `--stills DIR --at ...` renders delivered frames with the video shutter in
  request order, sharing one field bake; `--still` renders one unblurred exposure.
  `./scripts/bloodshot flow strip` samples pixel or survey-tracked lines across a movie over time.

### Scene3D and MetalRT path tracing

- **Geometry and assets.** Build `Scene.geometry` once (`Y` up; a panel spans one unit in XY; see
  `skills/bloodshot/examples/celadon.blood`). `Geometry3D.add` returns a `MeshId` (storage, not
  an actor) for primitives or `Mesh3D.obj(text)?` (convex faces, optional per-corner UVs and
  normals); `Geometry3D.mesh(id)` unpacks a banked triangle mesh back into an owned `Mesh3D`
  (pose 0 for two-pose meshes, omitting trailing `Paint3D`). `Geometry3D.image` packs RGBA8 into
  an immutable bank; `Map3D` is a 1-based ID with per-axis wrap modes (albedo/emission sRGB;
  tangent normals, roughness, metalness, masks linear). `Geometry3D.glb(bytes)` loads local
  meshes/materials; `glb_scene(bytes)`, `gltf_scene(json, uri, bin)`, and
  `gltf_scene_files(json, files)` (`GltfFile`, multiple buffers, inline `data:` base64 URIs, and
  percent-decoded relative URIs with no I/O) compose parent transforms, preserve node/primitive
  indices, share storage across identical accessor sets, ignore unknown 4-byte-aligned trailing
  GLB chunks, and stage each referenced PNG/JPEG once (`load_gltf_file(mut g, path)` in
  `src/host/viewer/viewer_glb.blood` reads `.glb`/`.gltf` and confines external files to the
  `.gltf` parent directory). Import reads `TEXCOORD_0` (with `KHR_texture_transform`),
  `alphaMode` `OPAQUE`/`MASK`/`BLEND` (extracting `baseColorTexture.a` and packed PNG
  `clearcoatRoughnessTexture.g` into cached linear `R16Unorm` maps, plus uniform and varying
  `VEC4` `COLOR_0.a` vertex alpha), `transmission_roughness` (from `roughnessFactor` and
  `metallicRoughnessTexture.g` when `transmissionFactor > 0`), `KHR_materials_ior` (including
  `ior == 0.0` -> `base_ior = 1.0, specular_weight = 0.0`), `KHR_materials_dispersion`
  (`abbe = 20 / d`), volumetric `KHR_materials_scatter`, `KHR_materials_unlit` (mapped to
  `emission`/`emissive_map`; `COLOR_0` RGB still multiplies albedo only), and six `KHR_materials_*`
  extension textures on `MaterialMasks3D` (`clearcoatTexture`, `transmissionTexture`,
  `specularTexture`, `specularColorTexture`, `sheenColorTexture`, `sheenRoughnessTexture`).
  `glb_export.blood` / `glb_export_mat.blood` export `occlusionTexture`,
  `clearcoatRoughnessTexture`, `clearcoatNormalTexture.scale`, `KHR_materials_specular`,
  `KHR_materials_sheen`, `KHR_materials_dispersion`, `KHR_materials_scatter` (with full
  `sigma_t = sigma_a + sigma_s` in `KHR_materials_volume` for solid transmissive `sigma_s > 0`),
  `base_ior == 1.0`, `alpha_map`/`alphaMode`/`alphaCutoff` (folding `1×1` raw alpha into
  `baseColorFactor[3]` when `albedo_map` is unbound or opaque; repacking requires raw or PNG
  maps, so a JPEG `albedo_map` with a non-`1×1` `alpha_map` returns `ErrorKind.Io`), and `COLOR_0`
  `VEC4` vertex alpha. `COLOR_0`
  is a linear tint; optional `_GENERATED` is float `VEC3` (defaults to `POSITION`). G/B multiply
  roughness/metalness; normal scale adjusts XY for UV conversion. `painted_mesh` and
  `painted_shutter_mesh` attach per-vertex `Paint3D` (linear `tint` + rest-domain 3D `source`;
  use `Paint3D.srgb` to decode before interpolation). `Geometry3D.hdr` loads equirectangular
  Radiance maps. Glass must be a closed outward-normal solid with air between distinct shells.
  A linear stamp can supply the primary backdrop while indirect misses still see the dome;
  `terrain` interpolates reflectance from vertex U and `star` samples a spherical emitter (NEE
  steps through transparent and passable occluders on MetalRT, Linux/Windows CPU, and WGSL).
- **Daylight metering.** `./scripts/bloodshot daylight noon.hdr` (backed by `Geometry3D.daylight`)
  splits original RGBE data by solid angle before half-float upload can clip the sun, returning
  sky `fill`, optional finite sun (`sun.toward`, `beam` irradiance; penumbra radius at 1 m is
  `tan(radius_deg * pi / 180)`), and a grey-card linear exposure as JSON. Rotate both together:

  ```blood
  let day = g.daylight(bytes.view_of())?.turned(yaw)
  let meter = day.exposure() ?? 1.0f32
  s.begin(camera, Trace3D { hdri: day.dome, exposure: meter })
  s.sunlight(panel, day)
  ```

  Here `panel` comes from `g.add(Mesh3D.panel())`. Keep exposure fixed across a shot; use
  `Geometry3D.hdr` directly for indoor or multi-light scenes.
- **Orbital exposures.** `Stage.shutter_s` keys camera and `regolith` motion at the export frame
  rate. Displaced meshes cast shadows and object-space impact relief modulates Hapke response
  (mean radius only budgets silhouette rays). With one such body, a star, and a one-bounce
  unfiltered exposure, the spare variance channel carries direct stellar light so `hdr_mac.m`
  can drive diffraction and coated-lens ghosts while the corona still exposes the print.
- **Sampled meshes.** Register one disjoint final rest mesh via `geometry.add_patch(move sheet)?`
  (at most 2,097,152 vertices, 4,194,304 triangles) and draw with
  `stage.scene3d.sampled_instance(patch, wave, sample.t_ns, transform, material)` where `wave`
  implements `PatchSource.sample_vertex(index, t_ns)`. Indices and UVs stay fixed; all instances
  share the pose. Requires a point camera and ordinary transforms per outer shutter tap; a second
  writer, invalid vertex, non-final mesh, endpoint motion, or temporal tracing fails validation
  rather than falling back to rest. When the static prefix matches, the host rebuilds only that
  mesh's BLAS and publishes vertices on success; static draws restore rest vertices, geometry
  changes clear raw history, and sampled draws bypass frame reuse.
- **Ray transport.** `pathtrace_mac.m` caches mesh buffers and BLAS by content and builds a TLAS
  per exposure; growing a bank retains prior BLAS only after verifying all prior range, index,
  and vertex bytes. `pathtrace_sampling_mac.m` Owen-scrambles bit-reversed Sobol digits with a
  128² light-proposal tile and a 128²×64 toroidal mask tuned to the 5-wide spatial filter and
  13-tick temporal window. `pathtrace_msl_mac.m` traces a thin lens, Cauchy refraction, Beer
  absorption, and solid volume scattering. `begin_shutter` and `moving_instance` build a motion
  TLAS sharing one time per path (pass `--shutter-samples 1` after `--preset social-x` to avoid
  eight full exposures per frame); `opaque_spp` and `adaptive_error` trim opaque cost. PSOs are
  keyed by active features, traversal type, and sample-group width (`pathtrace_pipeline_mac.m`;
  optional binary archives under `target/`), each owning its intersection function table.
  Aligned high-spp cohorts merge moments in a fixed tree; adaptive samples stay serial;
  two-sample orbital skies spread plasma sums over idle lanes. `pathtrace_ser_mac.m` reorders
  secondary rays across live SIMD lanes and swaps hits back before shading. Closest hits stay in
  the ray payload (tie-breaking by distance, original draw index, then primitive ID) so coplanar
  grazes remain deterministic across rebuilds. Spawn rays on the geometric normal.
- **Lighting and probes.** `pathtrace_environment_mac.m` builds an exact luminance × solid-angle
  CDF with per-quantile inverse-lookup bounds. `pathtrace_light_mac.m` handles finite emitters,
  projector apertures, and distant disks. `pathtrace_restir_mac.m` seeds an immutable local
  reservoir field and re-evaluates at the receiver before visibility (`candidates = 0` selects
  plain NEE). Opt-in `ProbeGrid3D` (`pathtrace_probes_mac.m`) rebuilds six irradiance faces and
  two distance moments from the current TLAS (no history on pass 0; pass 1 reads pass 0) for sky
  diffuse and diffuse bounce; area lights keep local visibility, the first sun gets a separate
  shadow query, and out-of-grid queries clamp to the edge.
- **Textures and surfaces.** `pathtrace_texture_mac.m` builds full mip chains for up to 2,048
  sources in one Metal argument buffer, with 16× anisotropic samplers driven by projected camera
  ray differentials and widening indirect-ray cones. `pathtrace_surface_mac.m` evaluates mapped
  anisotropic GGX, clearcoat, mineral staining, and thin-film `wetness` (splitting a specular
  water ray from the wet substrate, not deep water). `Spot3D` `caustics` + `Trace3D.photons`
  runs `pathtrace_photon_mac.m` with saturating fixed-point accumulation. `pathtrace_ggx_mac.m`
  builds a startup VNDF/Smith LUT (elevation, roughness, stretch, azimuth) for Turquin energy
  compensation while keeping single-scatter PDFs for sampling/MIS. `pathtrace_openpbr_mac.m`
  adds dielectric substrate/coat IOR ratio, slope roughening, internal-reflection series,
  two-way normal-incidence `coat_color`, and thin-film interference (`film_thickness_nm`,
  `film_sigma_nm`).
- **Extinction.** `pathtrace_air_mac.m` rotates equidistant density samples independently,
  subtracts the affine endpoint trend, and corrects the exponential with a sampled-pivot
  U-statistic (first two orders share three pivots; higher products use independent combs; short
  thin-air rays use fewer taps and weighted roulette sharing order per stratum, never rotations).
  Uniform media use Beer directly. The post-denoise half-resolution `Air3D` scatter pass uses
  bounded `[0, 1]` stratified transmittance and drops non-finite or negative RGB strata, while
  multi-spp transport and chart measurements stay unbiased. Corona emission keeps clipped asinh quadrature;
  `Corona3D.extinction` opts into attenuation along the visible column and photosphere rays.
  Metal `Plume3D` volumetric transport (`pathtrace_aether_mac.m`, `pathtrace_aether_shade.h`,
  `src/mac/shaders/pathtrace_aether_refine.metal.inc`) accepts an optional 104-float `BS_PLUME_EXT`
  (`-4`, `src/gpu/pathtrace_draw_abi.h`) companion record when `PlumeShape3D` or `PlumeLook3D` is
  non-default, hashing only `shape` into the fluid-sim checkpoint key so `look` edits reuse cached
  solves (rejected on Linux/Windows in `src/linux/trace/scene_validate.h`).
- **Reconstruction and temporal shots.** `pathtrace_resolve_mac.m` filters demodulated diffuse
  and glossy light separately and restores albedo once (`denoise_passes` 0–6, default 0; `phi_n`,
  `phi_z`; stopped at instance/material ID seams; glossy taps bounded by a GGX cone at the
  secondary hit), then composites photons and half-res air. Primary `Plume3D` transmittance
  smoothly blends denoiser guide albedo, normal, and depth across both surface hits and sky misses.
  `Trace3D.temporal = .Some(Temporal3D { frame })` uses one spatial pass plus up to 12 prior
  exposures (absolute pose frame including holds; keep draw order stable).
  `src/host/ffi/history3d.blood` walks back to a cut or reset; `pathtrace_history_mac.m` caches raw
  linear samples by packet, geometry/image banks, and size. A mid-shutter pinhole guide (static
  midpoint snapshot for moving instances) breaks ties by draw order then triangle order.
  `pathtrace_svgf_mac.m` reprojects diffuse from the local hit, and smooth reflection/transmission
  via a secondary guide (unfolding mirror hits across the true-to-virtual normal, carrying Snell
  displacement in the front object's frame for glass stacks; +24 bytes/pixel/slot, obeying
  reflection sets). Each lobe checks visibility before 9-tap Catmull-Rom, falling back to valid
  bilinear taps; a 3×3-cell direct-light probe matches adjacent ticks by identity; uncovered
  pixels clamp fireflies with a 9×9-minus-3×3 ring. `src/mac/temporal_packet.h` resets both
  backends when dome, lamp, or material changes. Seeks fill missing exposures without recursive
  filtering. The plate finishes on its own command buffers before the UI flush returns; tiled
  dispatches stamp and verify each tile's first and last RGBA16F texels to catch dropped
  dispatches. Compare prints via `blood run tools.rolls.main -- inspect PRINT.mp4 WORKPRINT.mp4`;
  `src/host/tests/gpu_pathtrace_tests.blood` checks linear output before bloom and display mapping.

### Material correspondence and tracked cloth

Surface tracking and cloth playback live outside `draw` (see [cloth guide](docs/cloth.md)).
`bloodshot track --model surface` (and `--model cylinder`) runs natively in
`src/host/tracking/track_surface.blood`, `src/mac/surface_track.m`, and `src/mac/cylinder_track.m`,
emitting a single `version: 1` surface-track JSON in 0-based pixel-center coordinates with
optional bidirectional tracking from `--reference`. Any `version != 1` is rejected.

A `version: 1` track holds the required base mesh plus optional pre-baked `cloth` and `depths`
sections (valid independently or together). `src/project/tracking/surface.blood`,
`src/project/tracking/surface_cloth.blood`, and `src/project/tracking/surface_bind.blood` validate
topology, swept-fold/self-overlap bounds, and detail fields, then pack records into one immutable
word bank (offsets `< 2²⁴`) indexed by `ProjectBinding.sample_tap` (handling holds, trims, and
shutter taps). `src/mac/fx_surface_mac.m` and `src/mac/shaders/fx_surface.metal.inc` interpolate the
field before sampling artwork, adjust the footprint, shade premultiplied RGB, and apply coverage to
color and alpha. Both Blood and Metal require a positive-definite symmetric Jacobian at every
bilinear cell corner so folds compress without inverting UVs. `pin.material` stays on the draw
(effect words 8–11: code, strength, light angle, scale), sharing one bank across finishes and
changing only premultiplied RGB (absent or zero strength takes the plain path). `project follow`
inverts the warp to track an artwork point.

| Record | Leading tag | Layout |
|---|---|---|
| Plain mesh | none (`cols` in `2..17`) | `[cols, rows, xy...]`; rejects folds/overlaps; perspective divide |
| Cloth | `−1` | 8-word header + `[cols, rows, xy...]` + `6 * axis²` fields + `height_axis²` dense pairs |
| Depth | `−2` | `[−2, cols, rows, xy..., z...]`; orthographic sheet (overlaps allowed) |
| Depth + cloth | `−3` | 8-word header + `[cols, rows, xy..., z...]` + `6 * axis²` fields + `height_axis²` dense pairs |

The 8-word cloth header is `[tag, axis, deformation, shading, sheen, occlusion, relief, height_axis]`.
Each field sample stores `[du, dv, gain, sheen, coverage, height]` (UV and signed height in
`1/32768`; gain, sheen, and coverage in `1/4096`). Each dense word packs `sqrt(gain) * 192` as
`u8` in the high byte and biased signed `i16` height (`z + 16384`) in the low 16 bits as an exact
24-bit `f32`, decoded per tap before filtering and faded back to `axis` when minified. For depth
records (`−2` / `−3`), Metal interpolates XYZ and keeps the largest Z via a private, freshly
cleared `Depth32Float` attachment per sheet (ties pick the later triangle; blank texels and back
faces write transparent color and depth). `src/project/tracking/surface_cloth.blood` tests the same
TL–BR triangles to stop camera follows on hidden points.

### Motion curves

`src/core/ease.blood` computes value and bounded derivative with zero allocations, so a spring
can inherit velocity when interrupting an ease. An ordinary ease starts from the current value
with its own slope and holds the target at rest once elapsed.

- **Spatial motion and camera glides:** `Ease.snap()`, `Ease.whip()`, `Ease.ExpoOut`,
  `Ease.CircOut`, `Ease.Bezier`, power curves (`Quad`–`Quint`, `Out`/`InOut`), or springs
  (`spring_snappy`, `spring_smooth`, `spring_camera`, `spring_tactile`, `spring_settle`).
- **Small accents only:** `spring_jelly()` (damping 0.38, 27.5% overshoot) — never for layout,
  readable type, or cameras.
- **Scalars only:** `Ease.Smoothstep` and `bloodshot.smoother` (opacity, blur, color mix).
- **Trackless helpers:** `ease_at`, `curve_window`, `snap_window`, and `whip_window`.

## 3. The audio pipeline

```
SampleKit            six recorded 48 kHz one-shots in assets/sfx/      ─┐
audio.sfx.Track      taps, chimes, sweeps, modal resonator foley       ─┤
Ensemble             strings, voices, brass, bronze, drums, and hall   ─┤
Cinema Audio Rack    studio bed · riser · cinema impact · tick         ─┼─▶ foley bus (audio.sfx.Track)
score / music stems  resampled via MixGraph.add_music                  ─┼─▶ music bus (audio.sfx.Track)
narration WAVs       levelled to -18 dBFS active RMS                   ─┴─▶ voice bus
                                   │
MixGraph             foley early reflections, lookahead sidechain duck under voice,
                     optional aux reverb, sum, room tone (default -120.0 dBFS, off)
                                   │
master_clean         BS.1770-4 K-weighted gated loudness via audio.master_buffer_lufs
                     (192-sample lookahead, C1-smoothed 4x true-peak limiter)
                                   │
write_wav_i16  ─▶  Scene.audio  ─▶  verifier AudioGate  ─▶  encoder mux (AAC)
```

- **Deterministic synthesis.** Sound is sample-accurate and seeded. Procedural `audio.sfx.Track`
  synthesis lives in `pkg/audio/sfx`; `src/audio/` holds `mix.blood` (`MixGraph`, ducking, region
  mixing), `sampler.blood` (`SampleKit`, `cinema_impact`), `ensemble.blood` (`Swell` and `hall`
  returning an `audio.sfx.Track`), offline analysis/plotting, and `meter.blood` (the `Error`-adapting
  face of `pkg/audio`'s WAV codec, BS.1770-4 meter, and gate).
- **Studio rack (`pkg/audio`).** `audio.Score` bounces directly to `audio.Buffer` in pure
  Blood; cyclic `bounce_loop` mastering keeps loop wraps quiet (`audio.Buffer.seam_delta`).
- **Routing and tempo.** Films without voice skip `MixGraph` and master `audio.sfx.Track` directly.
  `BeatGrid` (`src/core/rhythm.blood`) keeps picture and sound on one tempo.
- **Delivery timing.** In the FFmpeg mux, resample filtered audio to 48 kHz before delaying and
  subtract absolute clip/excerpt sample boundaries (1 frame at 60 Hz = 800 stereo pairs).
  `mix_delivery` rounds start and length separately on the 48 kHz stereo timeline and filters
  before downsampling; encoder and verifier measure the same interval, including silent handles.
- **`AudioGate`.** Checks −24..−12 LUFS integrated, true peak ≤ −1.0 dBTP, and zero clipped
  samples.

## 4. The verification pipeline

Defects are caught at the cheapest layer that can see them:

| Layer | Catches | Cost |
|---|---|---|
| Types | `EvenPx`, `Fps`, `SubSamples`, `ShutterDeg`, `bloodshot.lens.Shot`, leaked `Encoder`, `@budget(max_heap_allocs: 0)` | compile |
| `bloodshot.verify` | Every frame on the CPU, no GPU (rules below) | frames × visible pre-comps |
| `./scripts/bloodshot check` | Layout, build, batch docs, DAG, lint, budgets, hygiene, tests | hardware dependent |
| Stills | Visual craft: `strip`, `beats`, `--still`, `--stills` | resolution and sampling |

`bloodshot.verify` (`<film> --lint [--json]`, and before every render unless `--no-verify`):

- **Kinematics** (4-frame sliding ring): 9 `LintRule`s (`PopIn`, `PopOut`, `Jump`, `Teleport`,
  `Snap`, `Jiggle`, `FadeCut`, `NonFinite`, `Duplicate`), off-grid text, `oscillation`, and
  shutter strobe / snap-ghost risk. Double velocity reversals are reported once.
- **Screen-space audit (`AuditView`):** judges layout and contrast after pre-comp transforms and
  fades; skips opacity-0 layers and counts `Surface` behind text.
- **Layout:** 4 `PadRule`s (`Crowded`, `Overlap`, `Outside`, `Cut`), `ui.audit_frame` (clip
  violations, text overflow, sibling overlap, zero-size draws), and shapes dropped past a cap.
- **Contrast:** WCAG 2.1 (≥ 4.5:1 body text, ≥ 3.0:1 at 24 pt and up).
- **Rule names:** every slug comes from `ExtraRule.slug`, `lint_rule_name`, or `pad_rule_name`
  (`src/verify/rules.blood`).
- **GPU caps and audio:** `gpu_cap_exceeded` and `AudioGate` above.
- **Editorial cuts:** `Scene.cuts` exempts declared hard cuts from pop/jump rules
  (`VerifyConfig.honor_cuts`).

`./scripts/bloodshot check` runs the repository gate in order:

1. **Examples layout:** every film sits in a recognized `src/examples/` folder with a unique
   short name (currently `src/examples/flagship/celadon.blood` and `src/examples/flagship/copper_relay.blood`).
2. **Load and type-check** the workspace (`blood load .`, `blood check src/`, and `blood check tools/`).
3. **Batch docs parity:** every `src/package.blood` batch entry is named in this file.
4. **DAG:** zero backward edges across batches, tests included.
5. **Lint:** `blood-lint.json` enforces `{"lexicon": true, "allow": [], "affine": ["bloodshot.Coupled", "bloodshot.Hooked"]}` (0 warnings
   and 0 `advice` beyond `unwired_export` up to `unwired_cap` and the temporary per-rule `advice_caps` ratchet in `scripts/lib/checks.sh`; any other `advice` stays 0).
6. **Zero Python:** `tools/python_files.blood` rejects any Python file, Python shebang, or inline
   Python in `src/`, `tools/`, `scripts/`, and `.github/workflows/` (0 Python files in the repo).
7. **Lexicon:** `tools/lexicon.blood --check` enforces banned suffixes, retired `pub` codenames (`banned_codename`),
   `.None` variants, zero `pub` items in `*_tests.blood`, trailing semicolons, plural test-file naming,
   zero `@budget(...)` on `pub fn` (`pub_fn_budget`), no `DEFAULT_*` constants (`default_const`),
   and (in `src/`) no `foo/foo.blood` and the studio folder-breadth cap (`≤ 25` non-test `.blood` files per folder; `src/` max is 20).
8. **File sizes and hygiene:** engine and `tools/` `.blood` files under 750 non-test lines and 800 total;
   every `.c`, `.m`, and `.h` in `src/mac/`, `src/linux/`, `src/win/`, `src/gpu/`, top-level `src/*.h`, and non-vendor `tools/` at most 750
   lines; every non-vendor `src/**/*.inc`, `tools/**/*.inc`, and `scripts/**/*.sh` at most 750 lines; every `src/mac/*.m` and non-vendor
   `src/{linux,win,gpu}/**/*.c` listed in `c_sources` (macOS Obj-C compiled with warnings fatal and
   `BLOODSHOT_EXPORT` matching macOS externs 1:1); plus shader/traversal hygiene guards.
9. **Tests:** every Blood `test` block under `src/` and `tools/`, plus standalone tool checks
   (`tools/frames`, `tools/shot`, `tools/transport`, and on non-Windows `tools/farm` and `tools/linux_stamps_routes`).
