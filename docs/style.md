# Bloodshot Style & DSL Guide

Status: **normative** (`0.1.0` contract; see the `0.2` note below for symbols not yet renamed).  
Inherits [Blood's normative style guide](https://github.com/anomalyco/blood/blob/dev/docs/style.md) in full, and pairs with [docs/GLOSSARY.md](GLOSSARY.md) for canonical domain nouns and renames.

> **Live `0.1.0` vs planned `0.2`:** The 5-batch DAG, studio folder hierarchy, `blood-lint.json` (`{"lexicon": true, "allow": []}`), `0` `advice`, `tools/lexicon.blood --check`, and the `0.1.0` renames in [GLOSSARY.md §6](GLOSSARY.md#6-mechanical-rename-table) (`Host`, `TextHost`, `FilmCli`, `Verdict`, `LayerTransform`, `SdfGrid`, `FieldTable`, `ShaderTable`, `*Options`, etc.) are **live and enforced**. The remaining API-wide renames — dropping `*3D` suffixes (`Mesh3D` → `Mesh`, `Material3D` → `Material`), replacing `V3`/`Transform3D` with `pkg/math` `Vec3`/`Transform`, `Scene<T>` → `Film<P>` and `Scene3D` → `Scene`, and `namespace bloodshot.{character,project}` dropping `Perf*`/`Proj*` — are **planned for `0.2` (not yet renamed in `0.1.0`)** (public `Aether`/`Bisque`/`Kite` codenames are already cleared and enforced in `0.1.0`). When writing `0.1.0` code, use the live symbol names documented in [skills/bloodshot/](../skills/bloodshot/SKILL.md).

---

## 1. The Five Pillars

Every pillar is pure to build (zero disk I/O), validated once before playback, and sampled deterministically as `(Self, Sample) -> Frame`.

| Pillar | Namespace / folder | Builder | Mutability | Finalize | Primary IDs |
|---|---|---|---|---|---|
| Timeline & film | `bloodshot` (`src/core/`) | `Timeline.Builder`, `Assets` | `mut` | `finish()` / `Film.run` | `ChannelId<T>`, `BeatId`, `MeshId`, `TextureId`, `VolumeId`, `ImageId` |
| 2D / 2.5D stage | `bloodshot` (`src/stage/`) | `Stage`, `LayerStage` | `mut` (scoped) | frame end | `MatteId`, `FontId`, `ShaderId` |
| 3D scene | `bloodshot` (`src/scene/`) | `Assembly`, `Scene` | `mut` (scoped) | `Assembly.finish() -> Model` | `PartId`, `Seat`, `GroomId`, `IesId`, `HdriId` |
| Audio mix | `bloodshot` (`src/audio/`) | `Mix` | `mut` | `Host` bounce | `BusId`, `AudioId` |
| NLE edit | `bloodshot.edit` (`src/edit/`) | `Sequence.Builder` / `Sequence` | immutable | `finish()` / `(Sequence, Inverse)` | `SourceId`, `TrackId`, `ClipId`, `SequenceId` |

---

## 2. Ten Authoring Rules

1. **One lifecycle, zero I/O in `build`.** `Film.run({ mut p, mut a => ... })` builds a pure `Film<P>` using typed descriptors (`a.texture`, `a.gltf`, `a.capture`, `a.audio`, `AudioSource.Mix`). `Host` loads, deduplicates, caches (`a.cached`), and bounces audio. Never call `write_wav_i16` or `std.sys.Fs` inside `build` or `draw`.
2. **Total, infallible `draw`.** `Painter.draw(self, sample, mut stage)` never fails or reads wall-clock/unseeded RNG. Validate invariants in `build` (`fails { Error }`); report per-frame QA assertions with `stage.check(name, severity, ok, msg)`.
3. **Closed noun, suffix, and verb rubrics.** Follow [docs/GLOSSARY.md](GLOSSARY.md) and [Blood `style.md` §3–§5](https://github.com/anomalyco/blood/blob/dev/docs/style.md):
   - `Options` (per-call `Copy` defaults), `Config` (long-lived setup), `Spec` (what to create/draw), `Params` (required bundle / live parameters), `Error` + `Error.Kind`, `Kind` (tag), `Mode` (policy), `Id` (opaque `std.NonMaxU32`).
   - Use `Owner.Companion` on **real** owner types only (never empty dummy `struct Foo {}`).
   - Banned: `*Opts`, `*Cfg`, `*Err`, `*Problem`, `*Info`, `*Bank`, `*Type`, `*V2`, `*3D` (on inherently 3D nouns; dropping existing `*3D` suffixes is planned for `0.2`), `get_*`, `of_*`, `make_*`, `*_opt`, `*_spec`, `*_view`, `*_ex`, `*_fast`, and `.None` enum variants.
   - Imperative mutates (`m.transform(t)`); participle returns a value (`m.transformed(t)`). Reserve `add` for arithmetic; use `insert`/`push` on builders.
4. **The 3-option struct rule & `< 6` arity cap.** Keep 1–2 obvious args positional (`key`, `rect`, `content`). Any call with 3+ options takes a defaulted `Options`/`Spec` struct. No `pub fn` (outside `extern service`) may take `≥ 6` parameters. Retire old positional twins in the same PR — never leave `foo` + `foo_spec` side by side.
5. **Builder on the left, callback last.** `tb.spring(ch, at, to, spring)`, `a.texture(.Field(f), options)`, `s.layer(transform) { mut l => ... }`. Never expose manual `begin_*`/`end_*` pairs when a scoped closure works.
6. **Illegal states unrepresentable; zero sentinels.**
   - Back IDs with `priv raw: std.NonMaxU32` (+ `priv owner: u32` on `Assets` IDs). Use `Option<T>`, never `0xFFFF_FFFF`, `0`, `-1.0`, or `-120.0`.
   - Split mutually exclusive modes into enums (`Grade.Optics`, `Denoise`, `Reverb`, `Master`, `Layer.Matte`) and separate `Grade.Linear` (`Scene.Options`) from `Grade.Display` (`Stage.grade`).
   - Keep `priv` fields with validating constructors (`Timebase.new`).
7. **One math & unit system.** Target `pkg/math` (`math.{Vec2, Vec3, Vec4, Quat, Mat4, Transform}`) for `f32` and `DVec3` for `f64` solvers *(replacing live `V3` and `Transform3D` is planned for `0.2`; use `V3`/`Transform3D` in `0.1.0`)*. 3D uses SI metres and radians (`mm()`, `deg()` helpers). 2D and engine scalars carry explicit suffixes (`_pt`, `_px`, `_em`, `_db`, `_hz`, `_rad`). Time uses `std.time.Duration` (`std.time.millis`, `seconds`, `nanos`) and `Timebase`.
8. **Modern Blood `v0.0.23+` syntax.** Explicit `pub`/`priv`; `let` (never `let mut`); no trailing `;`; leading-dot variants; `..base` updates; `@derive(Copy)` strictly `≤ 64` B; `@budget(...)` only on `priv` test helpers (never on `pub fn`).
9. **Folder breadth, nesting, and visibility.**
   - Aim for **~15** non-test `.blood` files per folder; warn `> 20`, **fail `> 25`** (live `src/` max is **20**; 0 folders `> 20`).
   - Max folder depth **3** under `src/` (target 2, e.g. `src/sim/fluid/`).
   - Never create `util/`, `misc/`, `helpers/`, `common/`, or `foo/foo.blood`.
   - Never use 2–4 letter `priv fn` file-scope prefixes (`proj_`, `perf_`, `wc_`, `vu_`); use owner methods or the owning child namespace.
   - Test files end in plural `*_tests.blood` (never `*_tests_*.blood`) and declare **zero** `pub` items.
   - Engine `.blood` files stay `< 750` non-test lines (`< 800` total); native C/Obj-C files and headers in `src/mac/`, `src/linux/`, `src/win/`, `src/gpu/`, top-level `src/*.h`, and non-vendor `tools/` stay `≤ 750` lines, and non-vendor `src/**/*.inc` and `tools/**/*.inc` shader includes and `scripts/**/*.sh` shell scripts stay `≤ 750` lines.
10. **Zero-cliff escape hatches.** Every high-level helper mixes cleanly with the layer below: `s.ui() { mut v => ... }`, `ShaderStamp.Custom`, `a.field_history`, `Mesh.builder()`, `s.draw_glyphs`, and direct `sc.instance_with` beside `sc.model`.

---

## 3. Enforcement

- **`blood-lint.json` (live and enforced):** `{"lexicon": true, "allow": []}` — 0 warnings and 0 `advice` except the shrinking `unwired_export` ratchet (see [GLOSSARY.md §7](GLOSSARY.md#7-ci-lint-gate-specification)).
- **`tools/lexicon.blood --check` (live and enforced):** enforces banned `pub` suffixes, retired `pub` codenames (`banned_codename`), `.None` enum variants, zero `pub` test exports, trailing semicolons, `≤ 25` non-test `.blood` files per folder (currently max 20 in `src/`), zero `foo/foo.blood`, and plural `*_tests.blood` naming. `--strict` additionally checks deep nesting, 2–4 letter `priv fn` prefixes / `*3D` suffixes, and standalone `V3` (tracked for `0.2`).
- **5-batch DAG (live and enforced):** `core < scene < verify < host < leaf` (tests included), enforced by `./scripts/bloodshot dag`.
- **Pure Blood (live and enforced):** CI rejects foreign scripting files, shebangs, and inline scripts across `src/`, `tools/`, `scripts/`, and `.github/workflows/`; the engine, films, tests, and tooling stay in Blood alongside the native platform hosts.
