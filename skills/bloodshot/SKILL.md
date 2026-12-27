---
name: bloodshot
description: Direct, write, render and check Bloodshot films in Blood. Use for motion graphics, kinetic type, 3D modeling, materials, lights, simulation, cameras, acting, tracking, editing, sound, grading, slow renders, QA and engine tools.
---

# Bloodshot

**The pin touches the socket. The socket lights.** Start with a change that specific. It gives you the pose to draw, the frame to inspect and the instant the sound should land.

**Author in Blood.** A film is `t_ns -> Frame`. Build the rig, assets, simulation and soundtrack once. Draw from `sample.t_ns`. Seed variation. A backward seek, a verifier run and a shutter sample must all find the same world.

## From a question to a shot

Run `./scripts/bloodshot setup` at the repository root after checking [platform requirements](../../docs/setup.md).

1. **Discover.** `./scripts/bloodshot catalog "Scene3D.diffuser" --limit 3 --json` finds the soft-edged light. Read `signature` and the `///` contract at `source`. Try a type name if the phrase misses. `./scripts/bloodshot list --names` lists runnable films; [`./scripts/bloodshot probe --json`](references/engine.md#find-the-owner) dumps live limits and env vars.
2. **Write and verify.** Copy a [lesson](references/first-film.md#start-your-own-film) into `src/examples/flagship/`. Block approach, contact and result. `./scripts/bloodshot verify <film>` builds as needed, then checks the scene on the CPU; run `./target/<film> --lint --json` (with optional `--from`/`--to`, plus `--loop` for seamless loops) to collect up to 64 defects in one pass. Reach `CLEAN`.
3. **Check the look.** [Bind controls](references/iteration.md#give-a-film-controls) with `FilmParams`. On the built film, inspect `--params --json`, vary one `--set name=value` (or `--params-json` / `BLOODSHOT_PARAMS`) and request `--stills target/pass --at f0,f30,f60`. Use a [region `--crop` or `--pick x,y`](references/iteration.md#inspect-a-detail) to check details and reflections, and [`./scripts/bloodshot sheet` or `image`](references/iteration.md#batch-the-pictures) for contact strips and image ops. Approve stills before a 60 fps run.
4. **Render and check.** Watch a short range at delivery speed. Then `./scripts/bloodshot render <film> target/cut.mp4`. Run [`./scripts/bloodshot qa`](references/qa.md#choose-the-output) and [check the decode](references/qa.md#inspect-the-decode). Say what you watched and heard. Flag any unreviewed picture or sound.

## What already exists

| Job | Start here |
|---|---|
| Make a first shot | [Copper Relay and Celadon](references/first-film.md) · [fast iteration, takes, `sheet`, `AssetCache`](references/iteration.md) |
| Stage an action or a loop | [BeatGrid, Seq, spacing and springs](references/direction.md) · [acting, rigs and lip sync](references/acting.md) |
| Set kinetic type, UI or a diagram | [TextReveal, `.ttc`/`.otc` faces, PanelSpec/TextSpec, ShapePath, Stage.surface, LayerTransform, InkWater, OpticalBeam](references/graphics.md) |
| Frame or focus a move | [CameraRig, MacroLens, Camera3D, roll and shutter](references/camera.md) · [CPU scout](references/iteration.md#give-a-film-controls) · [shot calculator](scripts/shot) |
| Model a hero prop | [Mesh3D builders, hard-surface ops, QuadMesh, splines, ribbons, KdTree3D, SdfGrid, DynamicMesh3D, Paint3D and glTF](references/geometry.md) · [grooms, growth and sphere clouds](references/geometry.md#hair-foliage-and-particles) |
| Paint a surface | [20 OpenPBR recipes, shader-time Weathering/AO/triplanar, Tex2D & text-to-texture, swatches, noise and Medium/Phase/Vol3D/Medium3D](references/materials.md) · [direct, HDR and R16 textures](references/materials.md#images-and-hdr-textures) · [23 MaterialMasks3D slots](references/materials.md#pack-the-maps) · [silk, dust, sand and stone](references/materials.md#recipes-that-hold-up-beside-a-photograph) |
| Shape a reflection | [Soft-edged lights, `specular_scale`, `ignore` shadow groups, soft `PointLight3D.radius`, `bake_physical_sky`, `Trace3D.fog`, scrims and IES](references/lighting.md) |
| Simulate cloth, breakage, fire or water | [Take<F>, Solver<F>, TimeMap, Events, Field, Collider, Emitter, Volume and DustSim](references/simulation.md#composable-simulation-and-takes) · [study shelf, rigid bodies, glass, debris and plumes](references/simulation.md#the-study-shelf) · [woven cloth, rough breaks and sand](references/simulation.md#hit-and-break) · [jets, wet films, splash crowns and open sea](references/liquid.md) |
| Edit, track or composite | [Blood project CLI, KLT tracking, masks, pins and clone search](references/footage.md) |
| Score and mix | [Score, SfxTrack, MixGraph and mastering](references/sound.md) · [loudness, sections, chroma and partials](references/sound.md#read-loudness-without-changing-it) |
| Grade or match a reference | [CinemaGrade, AgX, `isolum` and linear outputs](references/grade.md#which-output-is-linear) · [read EXR floats](references/grade.md#keep-a-negative) · [measure (SSIM, ΔE), relight-diff and audit](references/rendering.md#measure-two-pictures) |
| Fix grain, fireflies or slow frames | [BLOODSHOT_SPP, adaptive error, OIDN, GPU diagnostics, eleven AOVs and remote farm](references/rendering.md) · [Metal and asset caches](references/iteration.md#spend-time-on-the-right-pass) |
| Deliver or debug | [Verifier JSON, `--lint --loop`, `--strict-peak`, `--audio-copy`, encoding, WCAG 2.3.1, picture and audio QA](references/qa.md) · [locate a stall](references/engine.md#locate-a-stall) |

## Trace frame 90 without rendering

```sh
./scripts/bloodshot verify copper_relay
./target/copper_relay --dump-layout f90 --json
```

Expect `CLEAN` across 150 frames, then `frame: 90`, `time_ns: 1500000000`, `beat: Contact`. The warm CPU check takes milliseconds for this shot. On the film clock `f90` is a frame; bare `90` means milliseconds.

In [Copper Relay](examples/copper_relay.blood) the 120 BPM clock puts beat 3 at 1.5 s. `position` stops the pin at x = 750 pt, exactly 52 pt from the receiver. The radii are 16 and 36. The same beat starts the lamp and a 660 Hz tick. Moving only the label in `Seq` would move neither. [Inspect the exposures](references/first-film.md#lesson-1-hear-the-contact) to see what the shutter does to that instant.

## Keep these promises

- **Layout:** HD is 960×540 points → 1920×1080 pixels at 2×. `--size 960x540 --scale 1` keeps that layout. 1920×1080 at 1× doubles the room in points. Measure type at rest. Zoom vectors with `CameraRig`; `MacroLens` resamples pixels.
- **Motion & blur:** choose spacing for the force; keep `Smoothstep` and `smoother` off position, scale and camera glides. 2D renders default to `ShutterMode.Auto` (180°, `ShutterKernel.Hann`, 1–16 taps); bridge fast moves (`> ~1.5–2 px/tap`) with `DirectionalBlur.bridge_taps` (or `from_velocity` on 1-tap passes) for copy-free streaks. 3D `Scene3D` stays at 1 outer tap and blurs in-path via `Scene3D.begin_shutter` and `moving_instance_trs`. Declare `Scene.cuts`, `Scene.whips` and `Scene.holds`.
- **Color & delivery:** for dark or saturated gradients, set `CanvasSpec { deep: true, .. }` (16-bit float compositing, plus 16-bit RGBA PNG stills on macOS, Linux and Windows, failing closed on readback error) with `CinemaGrade`, and encode with `--preset print` to prevent H.264 banding.
- **Budget:** 4,096 each of UI triangles, quads and strokes per frame; 256 shader rects per pass. [Check the counters](references/qa.md#find-the-first-broken-frame).
- **Sound:** silence stays silent. No hiss or room bed unless requested. Master once. Bounce loops with `Score.bounce_loop` and verify a doubled (`loop + loop`) WAV with `./scripts/bloodshot qa --audio <file.wav> --loop`. Listen to the compressed result.
- **Safety:** aim for ≤2 flashes in any sliding second, never more than 3. [Check red, local patches and the loop seam](references/qa.md#flash-safety).

Check the map before writing a generator. If a capability is missing, [add it at the source](references/engine.md). The [repository rules](../../AGENTS.md) keep the repo strictly in Blood: every engine module, tool, generator, measurement, and test is written in Blood. Runtime shader lowering on Linux and Windows needs only `glslc`.
