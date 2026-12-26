# Bloodshot documentation

| Task | Start here |
|---|---|
| Install the compiler or the standalone viewer | [Setup and platforms](setup.md) |
| Write your first scene | [Copper Relay and Celadon](../skills/bloodshot/references/first-film.md) |
| Choose a film, inspect frames or resume a render | [Example films and rendering](films.md) |
| Edit a take, assemble a timeline or use a live Blender scene | [Editing and playback](editing.md) |
| Drag a film's controls and copy the edits back as Blood | [Bloodshot Studio](studio.md) |
| Track a surface, apply a foreground matte or print on fabric | [Cloth tracking and compositing](cloth.md) |
| Direct a shot, light a set or mix a score | [Filmmaking guide](../skills/bloodshot/SKILL.md) |
| Work on the engine | [Architecture](../ARCHITECTURE.md), [style & DSL guide](style.md), [glossary](GLOSSARY.md), [contributor guide](../AGENTS.md) |

Run `./scripts/bloodshot help` for commands. In OpenCode, load the `bloodshot` skill
for the filmmaking guide and examples.

## How it works

- **Five batches, one direction.** `core < scene < verify < host < leaf`: a functional core that
  computes frames, mixes and verdicts from data, a host that drives the GPU and the encoder, and
  films at the edge. The compiler order is checked, tests included.
- **A Metal frame pipeline.** Vector and text from `Stage`, procedural shader stamps and lit
  `Surface` materials, After Effects style pre-comp layers, the MacroLens tilt and bokeh, an 8x
  Hann shutter in linear light, a `CinemaGrade` film look, then hardware H.264, HEVC or ProRes.
- **Sound computed like picture.** Recorded one-shots, a synth and a cinema audio rack through a
  three-bus mix (`voice`, `music`, `foley`), mastered to a BS.1770-4 loudness target under a true-peak limiter.
- **A verifier before the GPU.** Every frame is checked for pops, jumps, overflow, contrast and
  GPU caps, and the mix for loudness, before a single pixel is rendered.

## Toolbox

| For | Reach for | Source |
|---|---|---|
| Time and choreography | `Span`, `Stagger`, `Seq`, `Prop`, springs, `BeatGrid`, `anticipate_and_snap` | [`src/core/`](../src/core/) |
| Cameras | `CameraRig` (vector pan and zoom), MacroLens `LensPose`, `bloodshot.lens.Shot` | [`src/stage/camera/`](../src/stage/camera/) |
| Drawing | `Stage`, `Sketch` paths, `Callout`, `Stage.light`, `Stage.under`, `Stage.image` | [`src/stage/`](../src/stage/) |
| Type | `SfText` metrics, `TextReveal` (`RollUp`, `InkSweep`, `LetterRise`, `Odometer`, ...) | [`src/stage/text/`](../src/stage/text/) |
| Materials and light | `Surface`, `ShaderKind` (`OpticalBeam`, `HatchSpan`, `InkWater`), `ImageSpec.sf_symbol` | [`src/shading/stamps/`](../src/shading/stamps/), [`src/stage/`](../src/stage/) |
| Compositing | `Stage.layer_begin` / `layer_end` with a `LayerTransform`, `Scene.cuts` | [`src/stage/layer/transform.blood`](../src/stage/layer/transform.blood) |
| Film look | `CinemaGrade` (`apple_dark`, `crimson_halation`, `editorial_print`) | [`src/shading/grade/cinema.blood`](../src/shading/grade/cinema.blood) |
| Sound | `sfx.SfxTrack`, `SampleKit`, `FoleyLevel`, the cinema audio rack, `MixGraph` | `pkg/sfx/`, [`src/audio/`](../src/audio/) |
| Screen-life | macOS chrome, menus, cursors, terminal, charts, annotation, `TokenStream`, `CodeDiff` | [`src/stage/kit/`](../src/stage/kit/) |

Each file opens with a `///` header that states its contract; that header is the reference.

## Repository layout

```
src/
  core/ geometry/ shading/ scene/      core batch: time, math, meshes/SDFs, materials/grade/stamps, 3D scene
  character/                           core batch: rigs, solvers, motion, skinning, evaluation
  sim/ stage/ audio/ edit/             scene batch: solvers, 2D/2.5D stage, sound, NLE editing
  verify/                              the CPU pre-render verifier, measurement, and QA
  host/ project/                       capture, shutter, encoders, viewer, GPU tests, project editor
  cli/                                 standalone bloodshot CLI, viewer, and helper entry points
  gpu/                                 shared C/MSL/WGSL ABI headers (kept in place for native hosts)
  mac/                                 Objective-C: Metal passes, AVFoundation, CoreText
  linux/  win/                         C hosts: Linux (Vulkan/wgpu) and Windows (D3D12/DirectWrite/wgpu)
  examples/                            films: flagship/ (copper_relay); optional bgrep/, hex/, studies/
  bloodshot_tests.blood                cross-cutting tests
  package.blood                        package, FFI and the five batches
assets/                                fonts, recorded foley, images the films load
docs/                                  setup, film workflows, style guide and glossary
skills/bloodshot/                      agent guide, references, and editable example films
tools/frames/                          standalone movie frame and contact-sheet extractor
scripts/bloodshot                      the CLI for everything above (`./scripts/bloodshot help`)
tools/bench_render.blood, perf/        render-speed benchmark harness and its log
pkg/  .blood/  target/                 gitignored: pinned Blood packages, stores, builds, renders
```
