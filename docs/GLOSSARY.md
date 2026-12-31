# Bloodshot Canonical Glossary & Naming Rubric

Status: **normative** (`0.1.0` contract; completed `0.1.0` renames and `0.2`-planned renames are labeled in §5–§6).  
Inherits [Blood style and naming](https://github.com/anomalyco/blood/blob/dev/docs/style.md) in full. Where this file is silent, Blood's `docs/style.md` wins.

> **Reading this in `0.1.0`:** Items marked **planned for `0.2`** below are **not yet renamed in `0.1.0`** — specifically the `*3D` suffix drop (`Mesh3D`, `Material3D`, etc.), `pkg/math` `Vec3`/`Transform` replacing `V3`/`Transform3D`, `Scene<T>` → `Film<P>` and `Scene3D` → `Scene`, and `namespace bloodshot.{character,project}` dropping `Perf*`/`Proj*` (public `Aether`/`Bisque`/`Kite` codenames are already cleared and enforced in `0.1.0`). Call the live `0.1.0` names (see [skills/bloodshot/](../skills/bloodshot/SKILL.md) and the §6 table) in `0.1.0` code.

> **Rule of thumb:** One concept = one word across types, namespaces, folders, CLI flags, JSON schemas, docs, and errors. If a doc needs *"X is not Y"*, rename the code instead of adding a disclaimer.

---

## 1. Bounded Contexts & Shared Kernel

```text
                ┌──────────────────────────────────────┐
                │   Shared Kernel (bloodshot / core)   │
                │  Duration, Span, Timebase, BeatGrid, │
                │  math.{Vec2,Vec3,Vec4,Quat,Transform}│
                │  Color, Rgb, ColorSpace, Rect, Wrap, │
                │  Filter, Ease, Spring, Error, Film,  │
                │  Sample, Canvas, Timeline, Assets    │
                └──────────────────┬───────────────────┘
       ┌───────────┬───────────┬───┴───┬───────────┬───────────┐
       ▼           ▼           ▼       ▼           ▼           ▼
   geometry     shading      scene    sim      character     stage
   (Mesh,Sdf)  (Material,   (Scene,  (Fluid,   (Rig,Capture, (Stage,Layer,
                Field2D,     Camera,  Cloth,    SkeletonPose, Text,Shape,
                Volume,      Light,   Pyro,     Viseme,       Effect,Kit,
                Grade)       Model)   Fracture) Puppet)       Tracker)
       └───────────┴───────────┴───┬───┴───────────┴───────────┘
                                   ▼
                 audio (Mix, Bus, AudioCue)   edit (Sequence, Track, Clip, Shot)
                                   ▼
                        verify (Verdict, Measure, Qa)
                                   ▼
          host (Host, Capture, Encoder, Viewer)  ──►  project (Document, Ops, Schema)
                                   ▼
                      cli / examples (Conformist edge)
```

- **Conformist edges:** `cli/`, `project/cli/`, `host/viewer/`, and `examples/` reuse upstream domain types directly; they never mint shadow twin structs.
- **Namespaces:** Keep internal folder splits in `namespace bloodshot` (or their single owning child namespace: `bloodshot.character`, `bloodshot.edit`, `bloodshot.verify`, `bloodshot.project`, `bloodshot.cli`) — never invent 1-file namespaces like `bloodshot.bisque` or `bloodshot.lunar`.

---

## 2. One Owner per Contested Noun

Every contested word belongs to **exactly one** bounded context. Other contexts must qualify or use their own distinct noun.

| Noun | Sole owner | Canonical meaning | Other contexts MUST write |
|---|---|---|---|
| `Film` | `core` | Top-level deterministic deliverable `Film<P>` *(planned for `0.2`; live `0.1.0`: `Scene<T>`)* | `Grade.Grain` (not `FilmGrain`), `WetLayer` / `LiquidFilm` (not `FilmWindow3D`), `Params` (live `0.1.0`: `FilmParams`) |
| `Scene` | `scene` | 3D path-traced world for one exposure *(planned for `0.2`; live `0.1.0`: `Scene3D`)* | `Film<P>` (whole deliverable, `0.2`), `project.SceneSlot` |
| `Stage` | `stage` | 2D/2.5D per-frame drawing & compositing builder | `project.FolderStaging` (not `ProjFldStage`) |
| `Rig` | `character` | Articulated skeleton / IK / puppet hierarchy | `Model` (sealed 3D `Assembly`, was `shot.Rig`), `Camera2D` (was `CameraRig`), `Film.painter` (was `Scene.rig`) |
| `Shot` | `edit` | Timed cut window on a timeline/reel (`ShotWindow`) | `Lens.Framing` (was `camera.Shot`), `scene/assembly` (was `src/shot/`) |
| `Track` | `edit` | NLE video, audio, or caption lane | `Channel` (animated curve, `ChannelId`), `Bus` (in `Mix`), `Tracker` / `TrackSolve` (optical matchmove), `VisemeCurve` |
| `Layer` | `stage` | 2D/2.5D offscreen compositing group (`LayerTransform` in `0.1.0`; `Layer.Transform` in `0.2`) | `CompLayer` (in `stage/comp`), `Plane25D` (was `space3d.Layer`), `Material.Layer` (OpenPBR) |
| `Camera` | `scene` | 3D optical camera (`Camera`, `Camera.Exposure`) | `Camera2D` (2D/2.5D vector camera), `character.SolveCamera` (was `PerfCam`) |
| `Lens` | `scene` | 3D optical lens (`.Fov`, `.Physical`, `.Orthographic`) | `MacroLens` (2.5D tilt-shift), `LensCard` (2.5D depth card) |
| `Mask` | `shading` | 3D PBR texture-channel binding (was `Mask3D`) | `Mask2D` (2D layer vector mask), `TrackerMask`, `LightMask` |
| `Matte` | `stage` | Alpha/luma cutout passed between 2D layers (`MatteId`, `Layer.Matte`) | `MatteCleanup` (effect) |
| `Plate` | `host` | External linear image/EXR/video backdrop (`ExrPlate`, `StreamPlate`) | `PlateGround` (contrast-audit hint), `WetPlate` → `WetSurface` |
| `Grid` | `geometry` | Qualified only: `SdfGrid` (`geometry`), `BeatGrid` (`core`), `ProbeGrid` (`scene`) | Never bare `Grid` |
| `Field` | `shading` | `Field2D` (2D scalar `f32` buffer) | `SdfField` (3D distance trait), `FieldHistory` (GPU ping-pong), `FlowField` (sim) |
| `Surface` | `stage` | 2D tactile panel material (`.glass`, `.sculpted`, `.brushed`) | `SurfacePin` (3D), `SurfaceContact` (verify), `TrackedSurface` (matchmove) |
| `Shader` | `shading` | Custom GPU program (`ShaderId`, `ShaderSpec`, `ShaderStamp`) | `ShaderTable` (live in `0.1.0`; was `ShaderBank`, folds into `Assets` in `0.2`) |
| `Take` | `core` | Immutable, deterministic, BLAKE3-keyed cached simulation recording (`Take<F>`, `src/core/take.blood`) | `TakeSource` / `TakeFilm` (`host`, live-interactive pose/frame stream in `src/host/io/take_source.blood`), `character.MotionClip` (was `PerfBehavTake`) |
| `Sample` | `core` | Single frame-evaluation instant (`t, frame, dt, shutter, quality, roi`) | `PcmSample` / `SampleKit` (audio), `CurveSample` (spline), `SdfSample` (SDF) |
| `Frame` | `core` | One discrete output picture / index (`frame: u64`) | `Transform` (coordinate basis), `Border` (was `LayerFrame`), `FrameBounds` |
| `Pass` | `stage` | `DrawPass { Under, Content, Overlay }` | `AovKind` (3D render output), `PassReveal` |
| `Span` | `core` | Half-open `Duration` interval `{ from, to }` | `TextSpan` (inline styled run), `FrameRange` (was `FrameSpan`), `IndexRange` |
| `Clip` | `edit` | Placed source segment on an NLE `Track` | `AudioCue` (in `Mix`), `Clip.Options` / `s.clip` (2D scissor), `HighlightClipStats` (verify) |
| `Curve` | `core` | `ParamCurve` (time-varying scalar) | `ToneCurve` (was `color.Curve`), `Spline` (3D), `MotionCurve` (character) |
| `Light` | `scene` | 3D emitter (`.Area`, `.Point`, `.Spot`, `.Sun`, `.Portal`) | `LightWrap` (effect), `WindowControls` (was `TrafficLightState`) |
| `Bvh` | `character` | `BvhCapture` (Biovision Hierarchy mocap file) | `AccelTree` / `TriBvh` (3D ray/clearance BVH — never bare `Bvh`) |
| `Node` | *(internal)* | Never a bare `pub` type | `PartId` (assembly), `KdNode` (priv), `AuditNode` (verify) |

---

## 3. Closed Suffix Rubric (aligned with Blood `style.md` §3 & §5)

Use **`Owner.Companion`** (dotted) when a type belongs to one real owner type (`Grade.Bloom`, `Error.Kind`, `Mesh.RingSpec`, `Camera.Exposure`, `Mix.Config`). **Never** invent an empty dummy `struct Owner {}` just to group names (Blood `lint[unmarked_copy]` flags it and `style.md` §3 forbids it).

| Suffix | Exact meaning | `@derive(Copy)`? | Example |
|---|---|---|---|
| `Options` | Per-call defaulted choices | Yes (`≤ 64` B) | `Image.Options`, `Texture.Options`, `Compare.Options` |
| `Config` | Long-lived or stateful setup | If `≤ 64` B | `Mix.Config`, `Verify.Config`, `AudioQa.Config` |
| `Spec` | Declarative recipe of what to create/draw | If `≤ 64` B | `PanelSpec`, `TextSpec`, `Mesh.RingSpec`, `ShaderSpec` |
| `Params` | Required input bundle or live-parameter schema | No (if owning) | `FilmParams` (live film parameters), `ScaleParams` |
| `Style` | Reusable visual/typographic appearance | If `≤ 64` B | `TypeStyle`, `BarChartStyle` |
| `Error` | Recoverable failure (`fails { Error }`) | If `≤ 64` B | `Error`, `Error.Kind`, `edit.Error` |
| `Issue` | Non-fatal collected finding (not thrown) | If `≤ 64` B | `Finding` / `Issue` |
| `Kind` | Payload-free classification tag enum | Yes | `Error.Kind`, `Track.Kind`, `AovKind`, `NoiseKind` |
| `Mode` | Behavioral policy enum | Yes | `LoopMode`, `RetimeMode`, `MergeMode`, `TrimMode` |
| `Id` | Opaque arena/table coordinate (`priv raw: std.NonMaxU32`, optional `priv owner: u32`) | Yes (4 or 8 B) | `MeshId`, `TextureId`, `VolumeId`, `BusId`, `PartId` |
| `Handle` | Opaque linear/external OS resource token | No (`linear`) | `EncoderHandle` (only when linear) |
| `View` | Borrowed, non-owning read/draw projection | If `≤ 64` B | `UiView`, `AuditView` |
| `State` | Evolving runtime/solver data (never a god-struct) | If `≤ 64` B | `AnchorState`, `PatchState` |
| `Report` | Read-only QA/measurement output | If `≤ 64` B | `AudioReport`, `ClearanceReport`, `CompareReport` |
| `Cache` | Memoized / baked output indexed by key or `t` | No | `FluidCache`, `ClothCache`, `RigidCache`, `AssetCache` |

**Parameters, not "knobs":** Say *parameter* / *parameters* (and *option* / *options* for per-call defaulted choices), matching Houdini, Blender, Unreal, Remotion, Rust, and Swift (`Params`, `Options`, `Config`, `Spec`). Avoid Nuke-specific "knob"/"knobs" or "dials" in types, docs, and comments (the literal `blood lint` rule name `banned_knob_name` is the only exception).

**Banned suffixes on `pub` types:** `*Opts`, `*Cfg`, `*Ctx`, `*Ctrl`, `*Err`, `*Problem`, `*Info`, `*Bank`, `*Manager`, `*Handler`, `*Helper`, `*Util`, `*Type` (use `Kind`), `*V2`/`*V3` (version numbers belong only in quoted wire literals like `"BKU1"`), and `*3D` on inherently 3D nouns.

---

## 4. Closed Verb Rubric (aligned with Blood `style.md` §4)

| Form | Contract | Example |
|---|---|---|
| `new` / `empty` / `default` | Pure constructor, **zero I/O** | `Mix.new`, `Timeline.empty`, `Assets.empty` |
| `from_*` | Construct from typed input (may `fails`); **never `of_*` or `make_*`** | `Budget.from_frame`, `Mesh.from_text`, `Timebase.new` |
| `as_*` / `as_*_mut` | Borrow → view, O(1), no alloc, infallible | `buf.as_bytes()` |
| `to_*` | Borrow → owned value (may copy/alloc/fail) | `field.to_normal(...)`, `seq.to_mix(...)` |
| `into_*` | Move → owned value (reuses storage) | `err.into_error()` |
| `parse` / `format` | Text grammar ↔ value | `Params.parse`, `Timebase.timecode` |
| `decode` / `encode` | Encoded bytes ↔ value (`pack`/`unpack` = `bind.Pack` only) | `exr.decode`, `png.encode` |
| `with_*` | Returns configured `Self` (borrow on `Copy`, `move` on owning); prefer `..base` for 1-field edits | `pose.with_two_bone_ik(...)` |
| `set_*` | Mutates `mut self` in place | `mix.set_effects(bus, fx)` |
| Imperative vs participle | Imperative mutates `mut self`; participle returns new value | `m.transform(t)` vs `m.transformed(t)`, `m.beveled(...)`, `mask.inverted()` |
| `insert` / `push` vs `add` | `insert`/`push` for collections & builders; **`add` reserved for arithmetic** | `mix.insert(bus, cue)`, `a.mesh(m)` (not `add_voice`, `add_shot`) |
| `builder` … `finish` | Staged mutable builder → consuming validated product | `Timeline.builder()` → `tb.finish()`, `Assembly.new()` → `a.finish()` |
| `open` / `close` | I/O or native resource lifecycle | `Encoder.open` / `close` |
| Bare noun getters | **No `get_*` prefix** (except keyed `Map.get(k) -> Option`) | `id.index()`, `cache.bytes(k)`, `s.canvas()` |
| `try_*` | **Only** immediate non-blocking, non-allocating attempts (never `try_parse`) | — |
| `*_opt`, `*_view`, `*_fast`, `*_ex`, `*_v2`, `*_fail`, `*_spec` | **Forbidden** on `pub fn` (use `Option<T>`, `fails`, and retire positional twins!) | `s.panel(...)` (not `draw_panel` + `draw_panel_spec`) |
| `.None` enum variant | **Forbidden** on all `pub` and `priv` enums (collides with `Option.None`) | Use `Option<T>` or `.Off`, `.Idle`, `.Empty`, `.Clean`, `.Bypass`, `.Silent` |

---

## 5. Naming Decisions

Each naming fork below is locked to a single choice aligned with Blood's style guide, alongside the rejected alternative and why it was skipped.

| # | Fork | **Locked decision** | Status | Rejected alternative (1-line why) |
|---|---|---|---|---|
| 1 | `*3D` / `*2D` suffix policy (125 `*3D` vs 8 `*2D`) | **Drop `*3D` on inherently 3D nouns** (`Mesh`, `Material`, `Groom`, `Volume`, `Camera`, `Light`, `SdfGrid`, `Daylight`, `Wrap`). Keep `2D` only to disambiguate a true pair (`Camera2D`, `Field2D`, `Color2D`, `Mask2D`, `Transform2D`). | Planned for `0.2` (not yet renamed in `0.1.0`; `SdfGrid` done) | Keep `*3D` everywhere — stutters on `HairKnot3D`, `Burl3D`, `SunDisk3D`, and even `UV3D` (a 2D coord!). |
| 2 | `V3` vs `Vec3` | **Adopt `pkg/math` directly** (`math.{Vec2, Vec3, Vec4, Quat, Mat4, Transform}`, `f32`, `@repr(C)`). Add `DVec3` (`f64`) only for precision solvers. Delete `V3`, `Transform3D`, and `src/character/rig/math3.blood`. | Planned for `0.2` (not yet renamed in `0.1.0`) | Keep `V3` — violates `style.md` §1.5, duplicates `pkg/math` already in `workspace.blood`, reads like a version tag. |
| 3 | Codenames (`Aether`, `Bisque`, `Kite`, `Marrow`, `bm_`) | **Plain domain nouns; freeze wire magic bytes.** `Aether` → `CoupledPlume`, live EXR stream plate → `StreamPlate` (keep `"BKU1"` literal frozen in codec), `Bisque` → `Ceramic`, `Kite` → `ProxyBody` (`mannequin.blood` already exists), `Marrow` → **delete** (0 refs), `bm_` → `bs_`. | ✅ Done for `pub` `.blood` API in `0.1.0` (`banned_codename` enforced; `"BKU1"` magic, `bloodshot_*` C externs, `src/mac/pathtrace_aether*`, and `Kite_Skin` GLB node stay frozen); `kBm*` → `kBs*` ✅ done | Keep codenames as brand flavor — forces readers and agents to search the repo to learn what they mean. |
| 4 | `performance` vs `character` vs `mocap` | **`src/character/` (`namespace bloodshot.character`)**, dropping all 150 `Perf*` and 686 `perf_*` prefixes. (`src/project/` gets `namespace bloodshot.project`, dropping 91 `Proj*` and 1,915 `proj_*`.) | Folders ✅ done in `0.1.0`; `namespace bloodshot.{character,project}` & dropping `Perf*`/`Proj*` planned for `0.2` (not yet renamed in `0.1.0`) | `mocap` is too narrow (excludes IK, puppet, skinning, visemes); `performance` collides with `perf/` speed benchmarks. |
| 5 | `stage2d` vs `stage` (and `scene3d` vs `scene`) | **`src/stage/` (`Stage`, 2D/2.5D) and `src/scene/` (`Scene`, 3D).** One word across folder, type, and docs. | Folders ✅ done in `0.1.0`; `Scene3D` → `Scene` planned for `0.2` | `stage2d/` + `scene3d/` — redundant once `Scene<T>` becomes `Film<P>` and `Stage` is strictly 2D/2.5D. |
| 6 | `MotionHost` / `MotionCli` / `MotionVerdict` | **`Host`**, **`FilmCli`**, **`Verdict`**, and `MotionReport` → **`priv struct VertexMotionReport`** (`ClearanceReport` already belongs to `check_mesh_clearance`). `TextMetricsHost` → **`TextHost`**. | ✅ Done in `0.1.0` | `NativeHost` — redundant; `Host` matches `std.sys.Host` and finishes the `blood-motion` → `bloodshot` rename. |
| 7 | `Scene<T>` / `Rig` / `Shot` / `Track` | **`Film<P>`** (was `Scene<T>`), **`Scene`** (was `Scene3D`), **`Model`** (was `shot.Rig`), **`Rig`** (character only), **`Lens.Framing`** (was `camera.Shot`), **`Channel`** (was `core/track`), **`Tracker`** (was `src/track`). | Planned for `0.2` (not yet renamed in `0.1.0`) | Keep overloaded nouns — forces constant disambiguation across 4 `Rig`s, 5 `Track`s, and 2 `Scene`s. |

---

## 6. Mechanical Rename Table

| Was (pre-`0.1.0`) | Live `0.1.0` / Canonical | Status | Where |
|---|---|---|---|
| `MotionHost`, `TextMetricsHost`, `MotionCli`, `MotionVerdict` | `Host`, `TextHost`, `FilmCli`, `Verdict` | ✅ Done (`0.1.0`) | `src/host/ffi/service.blood`, `src/stage/text/metrics.blood`, `src/host/commands/command.blood`, `src/verify/rules.blood` |
| `MotionReport` | `priv struct VertexMotionReport` (returned only by `priv fn check_vertex_motion`; `pub struct ClearanceReport` stays for `check_mesh_clearance`) | ✅ Done (`0.1.0`) | `src/verify/scene/clearance3d.blood` |
| `PJsonOpts`, `ProjMetalRenderOpts` | `ProjJsonOptions`, `ProjMetalRenderOptions` (`project.{JsonOptions,MetalRenderOptions}` in `0.2`) | ✅ Done (`0.1.0`); prefix drop `0.2` | `src/project/{doc/json,render/metal_exec}.blood` |
| `TrackOpts` (`viseme`) | `viseme.Options` (`character.Viseme.Options` in `0.2`) | ✅ Done (`0.1.0`) | `src/character/rig/viseme.blood` |
| `CompareOpts`, `AuditOpts`, `ContourOpts` | `CompareOptions`, `AuditOptions`, `ContourOptions` | ✅ Done (`0.1.0`) | `src/verify/measure/*.blood` |
| `opts` / `cfg` params | `options` / `config` (enforced by `blood lint` `banned_knob_name` on `pub` API) | ✅ Done (`0.1.0`) | `src/` |
| `HostErr` | `HostErrorChannel` (selects a C error buffer, not a failure) | ✅ Done (`0.1.0`) | `src/host/ffi/service.blood` |
| `ProjProblem` | `ProjError` (`project.Error` in `0.2`) | ✅ Done (`0.1.0`); prefix drop `0.2` | `src/project/doc/json.blood` |
| `farm.Problem`, `frames.Problem`, `transport.Problem`, `PreflightInfo` | `Error`, `PreflightReport` | ✅ Done (`0.1.0`) | `tools/{farm,frames,transport}/` |
| `PerfError`, `PerformanceError`, `PerformanceFileError`, `PerfCliError` | `character.Error` (with `Error.Kind`), `character.FileError`, `character.CliError` | Planned for `0.2` (not yet renamed) | `src/core/`, `src/character/`, `src/host/` |
| `edit.EditError`, `shot.ShotError` | `edit.Error`, `shot.Error` (`Assembly.Error` in `0.2`) | ✅ Done (`0.1.0`) | `src/edit/sequence.blood`, `src/scene/assembly/rig.blood` |
| `ErrorKind`, `LinalgErrorKind`, `RationalErrorKind`, `PuppetErrorKind`, `RigErrorKind` | `Error.Kind`, `LinalgError.Kind`, `RationalError.Kind`, `PuppetError.Kind`, `RigError.Kind` | Partial: all 4 non-root kinds (`RigError.Kind`, `PuppetError.Kind`, `LinalgError.Kind`, `RationalError.Kind`) migrated; only root `ErrorKind` remains (planned for `0.2`) | `src/core/`, `src/character/rig/` |
| `color.ColorMatrix`, `gpu.GpuBudget` | `color.ColorMatrix` (`pkg/color`), `gpu.Budget` | ✅ Done (`pkg/color` reused) | `pkg/color/primaries.blood`, `src/scene/budget.blood` |
| `GpuBudget.of_frame` | `gpu.Budget.from_frame` | ✅ Done (`0.1.0`) | `src/scene/budget.blood` |
| `make_dir` | `create_dir` (or `priv`) | ✅ Done (`0.1.0`) | `src/host/measure/measure_cli_args.blood` |
| `PerfGodotGodotInfo` | `PerfGodotRun` (`character.GodotRun` in `0.2`) | ✅ Done (`0.1.0`); prefix drop `0.2` | `src/character/eval/godot_check_json.blood` |
| `VideoInfo`, `ProjMediaInfo` | `VideoMetadata`, `ProjMediaMetadata` (`project.MediaMetadata` in `0.2`) | ✅ Done (`0.1.0`); prefix drop `0.2` | `src/host/io/video_source.blood`, `src/project/media/probe.blood` |
| `FieldBank`, `ShaderBank` | `FieldTable`, `ShaderTable` (fold into `Assets` in `0.2`) | ✅ Done (`0.1.0`) | `src/shading/stamps/{field,shader_table}.blood` |
| `SdfGridV2` (alongside dense `SdfGrid3D`) | `SdfGrid` (sparse-brick struct; retiring dense `SdfGrid3D` in `0.2`) | ✅ Done (`0.1.0`) | `src/geometry/sdf/{sdf3d,sdf_grid}.blood` |
| `Wrap2D` + `Wrap3D` | `Wrap { Repeat, Clamp, Mirror }` (fix ordinal order) | Planned for `0.2` (not yet renamed) | `src/shading/texture/tex2d.blood`, `src/scene/scene3d.blood` |
| `FractalType`, `NoiseType` | `FractalKind`, `NoiseKind` | ✅ Done (`0.1.0`) | `src/core/noise/fractal_noise.blood` |
| `LayerXform`, `TokGeom`, `CamFit` | `LayerTransform`, `TokenBounds`, `CameraFit` | ✅ Done (`0.1.0`) | `src/stage/layer/transform.blood`, `src/stage/kit/`, `src/scene/assembly/` |
| Legacy live-plate types and methods | `StreamPlate`, `StreamPlateSpec`, `ExrPlateSource.open_stream`, `Stage.stream_plate` (`"BKU1"` magic kept; C extern `bloodshot_exr_plate_open_stream`) | ✅ Done (`0.1.0`) | `src/stage/exr_plate.blood`, `src/host/io/exr_plate.blood` |
| `PerfKite{Mesh,Run,Soup}` | `PerfProxyBody{Mesh,Run,Soup}` (`character.ProxyBody*` in `0.2`) | ✅ Done (`0.1.0`); prefix drop `0.2` | `src/character/mesh/{kite,kite_mesh,skin,skin_carton}.blood` |
| `bloodshot.bisque` (`bisque.blood`) | `bloodshot.ceramic` (`ceramic.blood`) | ✅ Done (`0.1.0`) | `src/sim/fracture/{ceramic,cleave}.blood` |
| `CameraPose.layer_xform`, `AuditView.xform_of_seg` | `CameraPose.layer_transform`, `AuditView.segment_transform` | ✅ Done (`0.1.0`) | `src/stage/camera/rig2d.blood`, `src/verify/audit_view.blood` |
| `TrafficLightState`, `draw_traffic_lights` | `WindowControls`, `draw_window_controls` | ✅ Done (`0.1.0`) | `src/stage/kit/{macos,terminal}.blood` |
| `CrackPt`, `SilRowAudit`, `LumaDist`, `SibChain`, `ScaleDials` | `CrackPoint`, `SilhouetteRowAudit`, `LumaDistribution`, `SiblingChain`, `ScaleParams` (`GateRun.scale`) | ✅ Done (`0.1.0`) | `src/geometry/sdf/sdf3d_ops.blood`, `src/verify/` |
| `CinemaGrade.kaiju_35mm`, `Budget.of` | `CinemaGrade.kodak_5219_35mm`, `Budget.from_buffers` | ✅ Done (`0.1.0`) | `src/shading/grade/cinema_stocks.blood`, `src/scene/budget.blood` |
| `Vol3D`, `VolFormat3D`, `VolId`, `UV3D`, `CachedTex2D`, `Tex` | `Volume`, `Volume.Format`, `VolumeId`, `math.Vec2`, `CachedTexture`, `TextureRef` | Planned for `0.2` (not yet renamed) | `src/shading/`, `src/host/`, `src/scene/assembly/` |
| `av_open_ex` | `av_open` (merge with `av_open_with_bitrate` via `Encoder.Options`) | Planned for `0.2` (not yet renamed) | `src/host/ffi/service.blood` |
| `AssetCache.get_{bytes,mesh,tex}` | `AssetCache.{bytes,mesh,texture}` | ✅ Done (`0.1.0`) | `src/host/io/asset_cache.blood` |
| `ActiveShots.None`, `FireSurface3D.None`, `ElasticModel.None` | `ActiveShots.Empty`, `FireSurface3D.Off`, `ElasticModel.Rigid` (`Option<Material.Fire>` & `.Other` cleanup in `0.2`) | ✅ Done (`0.1.0`) | `src/core/reel.blood`, `src/shading/materials/material3d.blood`, `src/verify/scene/fluid_gates.blood` |
| 6 `priv` enum `.None` variants | `.Idle` / `.Unchanged` / `.Pending` | ✅ Done (`0.1.0`) | `src/host/viewer/` |
| `pub` types in test files | `priv struct` (0 leaked `pub` items in `*_tests.blood`) | ✅ Done (`0.1.0`) | `src/**/*_tests.blood` |
| 52 `gpu_pathtrace_tests_*.blood` | `pathtrace_*_tests.blood` in `src/host/tests/` | ✅ Done (`0.1.0`) | `src/host/tests/` |
| 15 `foo/foo.blood` files | Concept name (`sequence.blood`, `service.blood`, `runner.blood`, etc.) | ✅ Done (`0.1.0`) | `src/*/` |
| `draw_{panel,pill,text,masked_rise,slot_roll}` + `*_spec` | `Stage.{panel,pill,text}` (delete positional twins & `_spec` suffix) | Partial: `*_spec` twins retired (`0` remaining); `Stage.*` move planned for `0.2` | `src/stage/draw.blood` |
| `MixGraph.add_{voice,music}`, `ReelPlan.add_shot*`, `ShapePath.add_*` | `Mix.insert`, `Reel.push`, `ShapePath.push_*` | Planned for `0.2` (not yet renamed) | `src/audio/`, `src/core/reel.blood`, `src/stage/shape/` |

**Wire/hash literal freeze:** Do **not** alter `"BKU1"`, `perf/results.jsonl` keys, `project` JSON schema field names, or shader-cache hash domains during symbol renames unless bumped in a dedicated format-version PR.

---

## 7. CI Lint Gate Specification

### 7.1 `blood-lint.json` (repo root)
```json
{
  "lexicon": true,
  "allow": [],
  "affine": [
    "bloodshot.Coupled",
    "bloodshot.Hooked"
  ]
}
```
**Live and enforced in `0.1.x`:** `0` warnings and `0` `advice` beyond `unwired_export` (up to `unwired_cap`) and the temporary per-rule `advice_caps` ratchet (`112` total across 6 Blood `0.0.29` lexicon rules; any other `advice` stays `0`), both tracked in `scripts/lib/checks.sh` (`affine` skips `unmarked_copy` on `bloodshot.Coupled` and `bloodshot.Hooked`).

### 7.2 `tools/lexicon.blood` (pure-Blood, `std`-only, live and enforced via `--check`)
Scans `src/` and `tools/` (skipping `pkg/`, `target/`, comments, strings, raw strings, multi-line shaders, and `${...}` interpolations so embedded MSL, WGSL, and C never false-positive). `tools/lexicon.blood --check` is **live and enforced** for rules 1–10 (`banned_suffix`, `none_variant`, `leaked_test_pub`, `trailing_semi`, `folder_breadth` in `src/` — currently max 20, `same_name_file` in `src/`, `misnamed_test`, `banned_codename`, `pub_fn_budget` — `709 → 0`, and `default_const` — no `pub`/`priv`/bare `const DEFAULT_*`), exiting `1` on any violation. `--strict` additionally enforces `deep_nesting` (indent `≥ 32`, max 31 leading spaces; down to `2` from `147`), `file_prefix` (2–4 letter `priv fn` prefixes and `*3D` `pub` type suffixes), and exact `V3`. Items below note where the full `0.2` spec extends what `--check` enforces today (items 3, 8, and 9 are planned for `0.2` and not yet checked by `tools/lexicon.blood`):

1. **Banned `pub` type suffixes:** live `--check` rejects `Opts`, `Cfg`, `Ctx`, `Ctrl`, `Err`, `Problem`, `Mgr`, `Manager`, `Helper`, `Util`, `Info`, `Bank`, `V2`..`V4`; `--strict` adds `3D` (under `file_prefix`) and exact `V3`. Planned for `0.2`: `Handler`, `Type`, `V5`..`V9`, and `2D` restricted to the 5 disambiguated pairs (`Camera2D`, `Field2D`, `Color2D`, `Mask2D`, `Transform2D`).
2. **Banned `pub` type prefixes & retired codenames:** live `banned_codename` rejects `MotionHost`, `MotionCli`, `MotionVerdict`, `Aether`, `Bisque`, `Kite`, `Marrow`. Planned for `0.2`: `Perf`, `Proj`, `Motion`, `LayerXform`, `TokGeom`, `Vol3D`, `SdfGridV2`, `Wrap2D`, `Wrap3D`, and default-enforced exact `V3`.
3. **Banned `pub fn` patterns *(planned for `0.2`)*:** `get_*` (except `get`), `of_*`, `make_*`, `*_opt`, `*_opts`, `*_cfg`, `*_ex`, `*_v2`, `*_fast`, `*_fail`, `*_spec`, `*_view`, `*_begin`/`*_end` (outside `priv` or `extern service`).
4. **Banned `.None` enum variants:** any `pub` or `priv` `enum` declaring a variant literally named `None`.
5. **Banned `pub` declarations in test files:** any `pub struct|enum|trait|fn|const` in `*_tests.blood`, and any file matching `*_tests_*.blood` (live `misnamed_test`; `*_test.blood` planned for `0.2`).
6. **Banned 2–4 letter `priv fn` file-scope prefixes *(`--strict` only)*:** any free `priv fn <p>_*` where `<p>` is 2–4 lowercase chars, appears `≥ 3` times in a file, and is not in a small allowlist of real English verbs/domain words (`is`, `has`, `set`, `add`, `sub`, `mul`, `div`, `min`, `max`, `new`, `run`, `put`, `pop`, `map`, `mix`, `dot`, `read`, `load`, `save`, `emit`, `push`, `find`, `from`, `into`, `pack`, `draw`, `fill`, `trim`, `skip`, `sort`, `copy`, `open`, `step`, `eval`, `wrap`, `clip`, `blur`, `bake`, `join`, `hash`, `next`, `prev`, `take`, `drop`, `swap`, `with`, `to`, `as`, `at`, `fmt`, `hex`, `rgb`, `exr`, `png`, `wav`, `utf8`, `json`, `sdf`, `bvh`, `lerp`, `norm`, `zero`, `test`).
7. **Folder shape & breadth:** live `--check` enforces `≤ 25` non-test `.blood` files and zero `foo/foo.blood` under `src/**` (currently max 20; `tools/` is not yet checked by `folder_breadth` and holds 29 non-test `.blood` files). Policy also keeps zero `util/`/`misc/`/`helpers/`/`common/` folders and max folder depth `≤ 3` under `src/` (e.g. `src/sim/fluid/`).
8. **Arity cap (ratchet):** no new `pub fn` (excluding `extern service`) with `≥ 6` parameters; use a defaulted `Options`/`Spec` struct.
9. **Sentinel ban:** no `0xFFFF_FFFF` / `4294967295` in `pub` struct defaults or `pub const` (excluding bitmask `& 0xFFFF_FFFF` and `native/` ABI headers).
