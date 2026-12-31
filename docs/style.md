# Bloodshot Style & DSL Guide

Status: **normative** (`0.1.x` live contract; `0.2` targets are explicitly labeled and **not yet in `src/`**).  
Inherits [Blood's normative style guide](https://github.com/anomalyco/blood/blob/dev/docs/style.md) in full, and pairs with [docs/GLOSSARY.md](GLOSSARY.md) for canonical domain nouns and renames.

> **Live `0.1.x` vs. Target `0.2`:** Every symbol below is labeled **Live `0.1.x`** (exists in `src/`; call it today) or **Target `0.2`** (planned; do **not** call it yet). The 5-batch DAG, studio folder hierarchy, `blood-lint.json`, `tools/lexicon.blood --check`, and the `0.1.0` renames in [GLOSSARY.md §6](GLOSSARY.md#6-mechanical-rename-table) (`Host`, `TextHost`, `FilmCli`, `Verdict`, `LayerTransform`, `SdfGrid`, `FieldTable`, `ShaderTable`, `*Options`) are live. Dropping `*3D`, replacing `V3`/`Transform3D` with `pkg/math` `Vec3`/`Transform`, `Scene<Rig>` → `Film<P>`, `Scene3D` → `Scene`, and `namespace bloodshot.{character,project}` (dropping `Perf*`/`Proj*`) are **Target `0.2`**. Search live APIs with `./scripts/bloodshot catalog "<query>" --json` or [skills/bloodshot/](../skills/bloodshot/SKILL.md).

---

## 1. The Five Pillars

Every pillar is validated before playback and sampled deterministically as a pure function of `Sample` (zero I/O in `draw`).

| Pillar | Namespace / folder | Live `0.1.x` (use today) | Live `0.1.x` IDs | Target `0.2` (not yet in `src/`) |
|---|---|---|---|---|
| Timeline & film | `bloodshot` (`src/core/`, `src/stage/`) | `Timeline.new()` → `Timeline.compile()` (`CompiledTimeline`), `Scene<Rig>`, `FilmParams`, `Geometry3D`, `FieldTable`, `ShaderTable`; run via `run_cli`, `run_scene_cli`, `run_parametric_cli` under `FilmHost` | `TrackId`, `BeatId`, `MeshId`, `VolId`, `Map3D`, `FieldId`, `ShaderId`, `ui.ImageId` | `Timeline.Builder` (`finish()`), `Assets`, `Film<P>`, `Film.run`, `ChannelId<T>`, `TextureId`, `VolumeId`, `ImageId` |
| 2D / 2.5D stage | `bloodshot` (`src/stage/`) | `Stage` + `ui.View<PreviewMsg>`, `Stage.layer_begin`/`layer_end` (`LayerTransform`), `Stage.bleed_begin`/`bleed_end`, `Stage.set_cinema_grade` (`CinemaGrade`) | `CompId`, `LayerId`, `LayerInstanceId`, `ShaderId`, `FieldId` | `LayerStage`, scoped `s.layer(t) { mut l => ... }`, `Stage.grade` (`Grade.Display`), `Layer.Matte`, `MatteId`, `FontId` |
| 3D scene | `bloodshot`, `bloodshot.shot` (`src/scene/`) | `Scene3D` (on `Stage.scene3d`), `Trace3D`, `Assembly.new` → `Assembly.seal() -> Rig` | `MeshId`, `Map3D`, `VolId`, `PartId`, `Seat` | `Scene`, `Assembly.finish() -> Model`, `Grade.Linear`, `GroomId`, `IesId`, `HdriId` |
| Audio mix | `bloodshot` (`src/audio/`) | `MixGraph.new` → `MixGraph.bounce_report() -> MixBounce` (`audio.Buffer` voice, `audio.sfx.Track` music/foley), `SampleKit`, `Ensemble`, `AudioClip` | — | `Mix`, `AudioSource.Mix` (`Host` bounce), `BusId`, `AudioId` |
| NLE edit | `bloodshot.edit` (`src/edit/`) | Immutable `Sequence` (`Sequence.new`, `Sequence.insert`, `Sequence.undo`), `Inverse.between`, `Timebase` | `SourceId`, `TrackId`, `ClipId` | `Sequence.Builder` (`finish()`), `(Sequence, Inverse)` returns, `SequenceId` |

---

## 2. Ten Authoring Rules

1. **One lifecycle; effects at the edges.**
   - *Live `0.1.x`:* Build `Scene<Rig>` and launch via `run_cli`, `run_scene_cli`, or `run_parametric_cli` inside `provide { bloodshot.FilmHost }`. Never touch `std.sys.Fs` or `write_wav_i16` in `draw`. Films with synthesized audio still write their mastered WAV via `write_wav_i16` before `run_scene_cli` to populate `Scene.audio`, guarded by `FilmCli.uses_audio()` so silent commands skip synthesis (see `src/examples/flagship/copper_relay.blood`).
   - *Target `0.2`:* `Film.run` builds a pure `Film<P>` from `Assets` descriptors (including `AudioSource.Mix`); `Host` loads, deduplicates, caches, and bounces audio so `build` performs zero I/O.
2. **Total, infallible `draw`.**
   - *Live `0.1.x`:* `Painter.draw(rig: Self, sample: Sample, mut stage: Stage, mut v: ui.View<PreviewMsg>)` never fails, carries cross-frame state, or reads wall-clock/unseeded RNG. Validate invariants at build time (`fails { Error }`); run pre-render QA with `bloodshot.verify`.
   - *Target `0.2`:* 3-arg `Painter.draw(self, sample, mut stage)` and per-frame `stage.check(...)`.
3. **Closed noun, suffix, verb, and companion rubrics.** Follow [GLOSSARY.md](GLOSSARY.md) and [Blood `style.md` §3–§5](https://github.com/anomalyco/blood/blob/dev/docs/style.md):
   - **No stutter, full words.** The path is the first word; never repeat the package/namespace name. Spell out words (`Options`, `Config`, `Context`, `Error`); keep only ubiquitous short forms (`id`, `len`, `gpu`, `svg`, `--json`).
   - **Suffixes & errors.** `Options` (per-call `Copy` defaults), `Config` (long-lived setup), `Spec` (what to create/draw), `Params` (required bundle / live parameters), `Kind` (tag), `Mode` (policy), `Id` (opaque handle). Use a flat `enum Error` when variants share no metadata, else `struct Error` starting with `kind: Error.Kind` *(live `0.1.x` still has `ErrorKind`; unifying in `0.2`)*.
   - **Companions & layers.** Use `Owner.Companion` on **real** owner types only (never empty dummy `struct Foo {}`), capped at **2 `UpperCamel` segments** for hand-written APIs; never reuse an owner's enum variant name. Name service layers `Service.Impl` (`.Live`, `.Memory`, `.Fixed`, `.Null`, `.Test`); group layers with `layer Name = { ... }` (e.g. `FilmHost`).
   - **Defaults.** Put defaults on `Options`/`Config` fields — **no `pub const DEFAULT_*`** (`0` in `src/`). Expose `pub const MAX_*` only for caller-visible hard rejection ceilings.
   - **Banned.** `*Opts`, `*Cfg`, `*Ctx`, `*Ctrl`, `*Err`, `*Problem`, `*Info`, `*Bank`, `*Mgr`, `*Manager`, `*Handler`, `*Helper`, `*Util`, `*Type`, `*V2`+, new `*3D` on inherently 3D nouns, `get_*`, `of_*`, `make_*`, `*_opt`, `*_spec`, `*_view`, `*_ex`, `*_fast`, and `.None` enum variants (service-layer `.None` is separate).
   - **Verbs.** Imperative mutates (`mut self`); participle returns a value; `with_*` returns configured `Self` (prefer `..base` for 1-field edits). Reserve `add` for arithmetic; use `insert`/`push` on builders.
4. **The 3-option struct rule & `< 6` arity cap.** Keep 1–2 obvious args positional (`key`, `rect`, `content`). Any call with 3+ options takes a defaulted `Options`/`Spec` struct. New `pub fn`s (outside `extern service`) must take `< 6` parameters; retire positional twins in the same PR instead of leaving `foo` + `foo_spec` side by side. *(See §3 for tracked `0.1.x` debt.)*
5. **Builder on the left, callback last.** Put the builder first, data/options next, content callback last; avoid new manual `begin_*`/`end_*` pairs when a scoped closure works.
   - *Live `0.1.x`:* Call `Stage.layer_begin` / `Stage.layer_end` and `Stage.bleed_begin` / `Stage.bleed_end`.
   - *Target `0.2`:* Scoped `s.layer(transform) { mut l => ... }` over `LayerStage`.
6. **Illegal states unrepresentable; zero sentinels; no trapping `pub` constructors.**
   - Prefer `Option<T>` and `@derive(Copy)` enums over `bool` mode params and sentinels (`0xFFFF_FFFF`, `0`, `-1.0`, `-120.0`). Keep `priv` fields with validating constructors that return `fails { Error }` or `Option<T>` — **never** trap in `pub` constructors or put `requires` on caller-supplied runtime inputs.
   - *Live `0.1.x`:* Existing IDs wrap plain `u32` (not yet `std.NonMaxU32`), `MixGraph.room_tone_dbfs` is `Option<f32>` defaulting to `.None` (off), `Timebase` has `pub` fields `{ num, den }`, and grading uses `CinemaGrade` (`Stage.set_cinema_grade`) and `Trace3D`.
   - *Target `0.2`:* Back IDs with `priv raw: std.NonMaxU32` (+ `priv owner: u32` on `Assets` IDs), add validating `Timebase.new`, split mutually exclusive modes into enums (`Grade.Optics`, `Denoise`, `Reverb`, `Master`, `Layer.Matte`), and separate `Grade.Linear` from `Grade.Display`.
7. **One math & unit system.**
   - *Live `0.1.x`:* Existing 3D APIs use `V3` and `Transform3D`; prefer `pkg/math` (`math.{Vec2, Vec3, Vec4, Quat, Mat4, Transform}`) for new math. 3D uses SI metres and radians (`mm`, `deg` in `src/scene/assembly/look.blood`). 2D/engine scalars carry explicit suffixes (`_pt`, `_px`, `_em`, `_db`, `_hz`, `_rad`). `Scene`/`Timeline` take `u64` nanoseconds (`ms`, `sec` in `src/core/time.blood`); newer modules (`src/core/events.blood`, `src/core/time_map.blood`) use `std.time.Duration`.
   - *Target `0.2`:* Replace `V3`/`Transform3D` with `pkg/math` (plus `DVec3` for `f64` solvers), and unify time on `std.time.Duration` (`Option<std.time.Duration>` for absent/disabled, never `0`) and `Timebase`.
8. **Canonical Blood `0.0.29` syntax & callables.** Explicit `pub`/`priv` on items and fields (bare items still parse as public in `0.0.29`); `let` (never `let mut`); no trailing `;`; `.len()`; leading-dot variants (`.Some(x)`); `key: value` attributes (never `=`); `..base` updates; explicit error type in `catch` arms (never bare or leading-dot); brace closures (`{ x => ... }`, `{ => ... }`); `A -> B` for borrowed, non-escaping callbacks vs. `fn(A) -> B` for capture-free code pointers; `@derive(Copy)` strictly `≤ 64` B. Put `@budget(max_heap_allocs: 0)` / `max_buffer_copies: 0` on `priv` test helpers only so production leaves stay inlinable. *(See §3 for tracked `0.1.x` debt.)*
9. **Folders, namespaces, visibility, and file sizes.**
   - **Breadth & depth (repo gate):** In `src/`, aim for `~15` non-test `.blood` files per folder; warn `> 20`, **fail `> 25`** (live `src/` max is **20**; 0 folders `> 20`). Max folder depth **3** under `src/` (e.g. `src/sim/fluid/`).
   - **Namespaces:** Nested dot-chained namespaces are allowed when they clarify call sites (two segments are usually the sweet spot; extra dots must earn their keep). Never create grab-bags (`util/`, `misc/`, `helpers/`, `common/`) or `foo/foo.blood`.
   - **No file-scope prefixes:** Never add 2–4 letter `priv fn` prefixes (`proj_`, `perf_`, `wc_`, `vu_`) on new code. In Blood `0.0.29`, `priv fn Type.method` is **file-local**, and a child namespace cannot call a parent's free `priv fn` or mutate its `priv` fields — share cross-file internal helpers inside the parent `namespace` as clearly named free `priv fn`s (or `pub fn Type.method` on a `priv` type), never short prefixes or dummy owners.
   - **Tests:** End in plural `*_tests.blood` (never `*_tests_*.blood`) and declare **zero** `pub` items.
   - **File sizes:** Engine and `tools/` `.blood` files `< 750` non-test lines (`< 800` total; films exempt). Native `.c`/`.m`/`.h` in `src/mac/`, `src/linux/`, `src/win/`, `src/gpu/`, top-level `src/*.h`, and non-vendor `tools/` `≤ 750` lines. Non-vendor `src/**/*.inc`, `tools/**/*.inc`, and `scripts/**/*.sh` `≤ 750` lines.
10. **Zero-cliff escape hatches & CLI conventions.**
    - *Live `0.1.x` escape hatches:* `mut v: ui.View<PreviewMsg>` in `Painter.draw`, `ShaderTable.add` + `CustomShaderSpec` / `ShaderKind.custom`, `FieldTable.add`, `Geometry3D.add` / `Mesh3D.obj` / `Geometry3D.glb`, and `Scene3D.instance`.
    - *Target `0.2` escape hatches:* `s.ui() { mut v => ... }`, `ShaderStamp.Custom`, `a.field_history`, `Mesh.builder()`, `s.draw_glyphs`, and `sc.instance_with`.
    - *CLI:* Keep `--json` as the sole alias for `--format=json`. Never put both `--apply` and `--dry-run` on the same command.

---

## 3. Enforcement vs. Tracked Debt

| Gate | Status | What it enforces |
|---|---|---|
| `blood-lint.json` | Live (default CI) | `{"lexicon": true, "allow": [], "affine": ["bloodshot.Coupled", "bloodshot.Hooked"]}` (`affine` skips `unmarked_copy` on those two types). `0` errors, `0` warnings except `unwired_export` up to `unwired_cap`, and `0` `advice` except the temporary per-rule `advice_caps` ratchet (`112` total across 6 Blood `0.0.29` lexicon rules; any other `advice` stays `0`) in `scripts/lib/checks.sh`. |
| `tools/lexicon.blood --check` | Live (default CI) | Rules 1–10: `banned_suffix` (`Opts`, `Cfg`, `Ctx`, `Ctrl`, `Err`, `Problem`, `Mgr`, `Manager`, `Helper`, `Util`, `Info`, `Bank`, `V2`–`V4`), `none_variant`, `leaked_test_pub`, `trailing_semi`, `folder_breadth` (`src/` only, `≤ 25` non-test `.blood` files), `same_name_file` (`src/` only, no `foo/foo.blood`), `misnamed_test` (no `*_tests_*.blood`), `banned_codename` (`MotionHost`, `MotionCli`, `MotionVerdict`, `Aether`, `Bisque`, `Kite`, `Marrow`), `pub_fn_budget` (no `@budget(...)` on `pub fn`; `709 → 0`), `default_const` (no `pub`/`priv`/bare `const DEFAULT_*`). |
| `tools/lexicon.blood --strict` | Opt-in (not in default CI) | Adds `deep_nesting` (indent `≥ 32`, max 31 leading spaces), `file_prefix` (2–4 letter `priv fn` prefixes appearing `≥ 3` times per file, plus `*3D` `pub` type suffixes), and exact `V3`. |
| `tools/md_links.blood` | Live (default CI) | Checks relative Markdown links, reference definitions, HTML `href`/`src` attributes, and `#anchor` fragments across repository `.md` files (run by `check` and `lint --check`). |
| `./scripts/bloodshot dag` | Live (default CI) | 5-batch DAG `core < scene < verify < host < leaf`, tests included. |
| `./scripts/bloodshot static` | Live (no compiler / `pkg/`) | Examples layout, `ARCHITECTURE.md` batch-docs parity, file-size budgets (incl. `scripts/**/*.sh` `≤ 750` lines), native `c_sources`/export parity, and hygiene guards. |
| Pure-Blood gate | Live (default CI) | Rejects foreign scripting files, shebangs, and inline scripts across `src/`, `tools/`, `scripts/`, and `.github/workflows/`. |

**Tracked `0.1.x` debt (do not add more; not yet 0-violation or gated by `--check`):**
- `pub_fn_budget` is now default-enforced (`709 → 0` `pub fn`s carrying `@budget(...)`).
- `2` lines remain under `deep_nesting` (down from `147`, both in `src/host/viewer/preview.blood`; still `--strict`-only).
- `86` existing non-test `pub fn`s in `src/` still take `≥ 6` parameters (`7` take `≥ 8`, `0` take `≥ 10`, max arity `8`; down from `195` / `67` / `22` / `16`).
- `0` `draw_*_spec` positional twins remain in `src/stage/draw.blood` (down from `5`), and `0` shader `*_spec()` constructors remain in `src/shading/stamps/` (all 12 live on `CustomShaderSpec.*`).
- Manual `Stage.{layer,bleed}_{begin,end}` pairs, plain-`u32` IDs (`0` `std.NonMaxU32` uses in `src/`), and `0.2` renames (`*3D`, `V3`, `Transform3D`, `Perf*`, `Proj*`, root `ErrorKind`). (`MixGraph.room_tone_dbfs` is now `Option<f32>` defaulting to `.None`.)
- `tools/` top-level currently holds `29` non-test `.blood` files (`folder_breadth` and `same_name_file` check `src/` only). See [GLOSSARY.md §7](GLOSSARY.md#7-ci-lint-gate-specification) for the full `0.2` gate spec.
