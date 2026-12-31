# Bloodshot: rules for agents

A deterministic, code-first, agent-native film studio in Blood — 2D/2.5D compositing, pre-comp layers,
tracking, kinetic typography, MetalRT path tracing, OpenPBR materials, procedural geometry and
simulation, non-linear timelines, linear EXR plates, AgX film grading, and BS.1770-4 audio mastering.
Every film is a pure function `t_ns -> Frame`: one executable checks itself on the CPU,
scrubs live, and renders frame-exact 60 fps picture and sound.

Layout: the engine (`src/` minus `src/examples/`), native platform hosts (`src/mac/`, `src/linux/`,
`src/win/`), the films (`src/examples/`), and the repo's own commands and checks (`tools/`, `std` only; nested folders with their own `workspace.blood` stay standalone).

- **Workflow:** Load the `bloodshot` skill or read [skills/bloodshot/SKILL.md](skills/bloodshot/SKILL.md).
- **Map:** [ARCHITECTURE.md](ARCHITECTURE.md) — read before moving code across folders or touching
  capture, a Metal pass, the mix, or the verifier.
- **Style & glossary:** [docs/style.md](docs/style.md), [docs/GLOSSARY.md](docs/GLOSSARY.md), and [Blood's style guide](https://github.com/anomalyco/blood/blob/dev/docs/style.md).
- **Commands:** `./scripts/bloodshot help`. **Films:** `./scripts/bloodshot list`.
  **Catalog:** `./scripts/bloodshot catalog "<query>" --json` searches recipes, signatures, CLI
  commands, and film examples. [Film, editing and tracking guides](docs/).
- **Language:** Blood `0.0.29` (pinned in [scripts/install-toolchain.sh](scripts/install-toolchain.sh) and [scripts/BLOOD_SHA](scripts/BLOOD_SHA); `priv`, `let`, `@derive(Copy)`). A primitive's
  contract is the `///` header of its file.
- **Security:** [.github/SECURITY.md](.github/SECURITY.md).

## The gate

`./scripts/bloodshot check` must exit 0 before calling work done:

- **DAG.** Live 5-batch DAG: `core < scene < verify < host < leaf`, tests included. Reusable engine code
  lives in `core`/`scene`/`verify`/`host` (simulation solvers in `src/sim/`, host and GPU tests in `src/host/tests/`).
  Code needed by a lower batch moves down; never import up.
- **Engine and tools files stay small.** Under 750 lines outside tests, under 800 total. Split by capability
  into a new file in the same folder. Films are exempt.
- **Native C/Obj-C, shader, and shell files stay small.** Each `.c`, `.m`, and `.h` file in `src/mac/`,
  `src/linux/`, `src/win/`, `src/gpu/`, top-level `src/*.h`, and non-vendor `tools/` is at most 750 lines, and each non-vendor `src/**/*.inc` and `tools/**/*.inc`
  shader include and `scripts/**/*.sh` shell script is at most 750 lines. Every `src/mac/*.m` and non-vendor `src/{linux,win,gpu}/**/*.c` is listed in `c_sources`
  in `src/package.blood`; macOS Obj-C compiles under `-std=c23 -fobjc-arc -Wall -Wextra -Werror`
  and exports only `bloodshot_*` symbols.
- **Lint is clean.** `blood-lint.json` is `{"lexicon": true, "allow": [], "affine": ["bloodshot.Coupled", "bloodshot.Hooked"]}` — 0 warnings and 0
  `advice` beyond `unwired_export` (up to `unwired_cap`) and the temporary per-rule `advice_caps` ratchet (112 total across 6 Blood `0.0.29` lexicon rules; any other `advice` stays 0), both tracked in `scripts/lib/checks.sh`. Every `catch`
  names and reports or re-fails the expected error; duplicate owners with `.clone()` or hand them
  over with `move`.
- **Tests are hermetic.** Write generated fixtures under `target/`. `target/`, `pkg/`, and
  `.blood/` are gitignored.
- **Only Blood, no Python.** Every engine module, CLI tool, generator, QA check, and test is
  written in Blood (with C23/Obj-C/MSL/WGSL only for native platform/GPU hosts and minimal
  POSIX/bash glue in `scripts/`). Zero `.py`, `.pyw`, `.pyi`, or `.py.inc` files, zero Python
  shebangs, zero inline Python (`-c` / heredoc), and zero runtime `python3` subprocesses; PRs
  adding Python are rejected in review and by `tools/python_files.blood` (across `src/`, `tools/`,
  `scripts/`, and `.github/workflows/`).
- **Films keep their place.** Each film in `src/examples/{flagship,bgrep,hex,studies}/` is either a
  single file `<short_name>.blood` or a folder `<short_name>/main.blood` with sibling `*.blood`
  helpers, using `namespace bloodshot.<short_name>` and a unique short name. The `leaf` batch in
  `src/package.blood` includes `src/examples/**/*.blood` (covering empty groups and multi-file
  subfolders without manifest edits); a new top-level group joins `EXAMPLE_GROUPS` in `scripts/bloodshot`.
- **Pure frames.** No wall clock, unseeded randomness, or cross-frame state in `draw`.
- **`pkg/` is read-only.** Its 19 packages match `scripts/BLOOD_SHA`. Make library changes
  upstream. Reserve `./scripts/bloodshot sync` for a matching Blood checkout: it replaces
  the packages and resets the stores.

While iterating, run only what you changed (`./scripts/bloodshot test --only <path>`); run the full
gate once at the end. Any change to a shader, layer, text, effect, or path tracer also runs
`./scripts/bloodshot pictures` on macOS (inspect `target/pictures/<name>.diff.png`; re-run with
`--approve` only when the change is intentional).

## Style, naming, and layout

Bloodshot follows [Blood's normative style guide](https://github.com/anomalyco/blood/blob/dev/docs/style.md) to the letter, plus our repo-specific [Style & DSL Guide](docs/style.md) and [Canonical Glossary](docs/GLOSSARY.md).

- **One concept, one word.** Check [docs/GLOSSARY.md](docs/GLOSSARY.md) before introducing a public noun. `Stage` is 2D/2.5D, `Rig` is a character skeleton, `Track` is an NLE lane, `Channel` is an animated curve, `Bus` is an audio mixer bus, and `Tracker` is optical matchmove. Never introduce private codenames or versioned names (`*V2`, `*_ex`, `*_fast`). *(In `0.1.0`, call the live symbols `Scene<T>`, `Scene3D`, `Mesh3D`/`*3D`, `V3`/`Transform3D`, and `Perf*`/`Proj*`; `Scene<T>` → `Film<P>`, `Scene3D` → `Scene`, dropping `*3D`, `pkg/math` `Vec3`/`Transform`, and `namespace bloodshot.{character,project}` are planned for `0.2` — see [docs/GLOSSARY.md](docs/GLOSSARY.md#5-naming-decisions).)*
- **Closed suffixes & verbs.** `Options` (per-call `Copy` defaults), `Config` (long-lived setup), `Spec` (what to create/draw), `Params` (required bundle / live parameters), `Error` + `Error.Kind`, `Kind` (tag), `Mode` (policy), `Id` (`priv raw: std.NonMaxU32`). Use `Owner.Companion` dotted names on real owner types (never empty dummy owners). No `*Opts`, `*Cfg`, `*Err`, `*Problem`, `*Info`, `*Bank`, `*Type`, or new `*3D` on inherently 3D nouns. No `get_*`, `of_*`, `make_*`, `*_opt`, `*_spec`, `*_view`, or `.None` enum variants. Reserve `add` for arithmetic; use `insert`/`push` on builders.
- **No sentinels, no positional soup.** Use `Option<T>` and `std.NonMaxU32` (never `0xFFFF_FFFF`, `0`, `-1.0`, or `-120.0` for "absent/off"). Any `pub fn` with 3+ options takes a defaulted `Options`/`Spec` struct; keep `pub fn` arity `< 6` parameters. Prefer `pkg/math` (`math.Vec3`, `math.Transform`) for new math (migrating existing `V3`/`Transform3D` is planned for `0.2`).
- **Modern Blood syntax.** Explicit `pub`/`priv` on every item and field; `let` (never `let mut`); no trailing `;`; `.len()`; leading-dot variants (`.Some(x)`); `key: value` attributes; `..base` updates; brace closures (`{ x => ... }`) and `A -> B` borrowed callbacks vs `fn(A) -> B` code pointers; prefer scoped trailing-brace closures over new manual `begin`/`end` pairs (in `0.1.x`, call live `Stage.layer_begin`/`layer_end` and `Stage.bleed_begin`/`bleed_end`; scoped `s.layer(t) { mut l => ... }` is planned for `0.2`); `@derive(Copy)` strictly `≤ 64` B; `@budget(...)` only on `priv` test helpers, never on `pub fn` (default-enforced by `pub_fn_budget`, `709 → 0`).
- **No file-scope prefixes.** Never write 2–4 letter `priv fn` prefixes (`proj_`, `perf_`, `wc_`, `vu_`) on new code. In Blood `0.0.29`, `priv fn Type.method` is file-local, so share cross-file internal helpers inside the parent `namespace` as clearly named free `priv fn`s (or `pub fn Type.method` on a `priv` type), or move standalone sub-APIs to their owning child namespace.
- **Folder breadth & nesting.** The studio folder hierarchy is live under `src/` (currently max **20** non-test `.blood` files per folder; 0 folders > 20). Aim for **~15** non-test `.blood` files per folder; **hard cap 25** enforced on `src/` (warn > 20). Max nesting depth **3** under `src/` (e.g. `src/sim/fluid/`). Never add `util/`, `misc/`, `helpers/`, `common/`, or `foo/foo.blood`. Every test file ends in plural `*_tests.blood` (never `*_tests_*.blood`) and exports **zero** `pub` items.
- **CI enforcement (live and enforced).** `blood-lint.json` is `{"lexicon": true, "allow": [], "affine": ["bloodshot.Coupled", "bloodshot.Hooked"]}` (0 warnings and 0 `advice` beyond `unwired_export` up to `unwired_cap` and the temporary per-rule `advice_caps` ratchet of 112 across 6 Blood `0.0.29` lexicon rules in `scripts/lib/checks.sh`; any other `advice` stays 0), `tools/lexicon.blood --check` enforces banned suffixes, retired `pub` codenames (`banned_codename`), `.None` variants, zero `pub` test exports, trailing semicolons, plural `*_tests.blood` naming, zero `@budget(...)` on `pub fn` (`pub_fn_budget`), no `DEFAULT_*` constants (`default_const`), and (in `src/`) no `foo/foo.blood` and the `≤ 25` folder-breadth cap (with `--strict` adding `deep_nesting` — down to `2` from `147`, `file_prefix` incl. `*3D`, and exact `V3`), `./scripts/bloodshot dag` enforces the 5-batch DAG, and the pure-Blood gate above rejects foreign scripts. See [docs/GLOSSARY.md](docs/GLOSSARY.md#7-ci-lint-gate-specification).

## Making or changing a film

1. Start from the nearest flagship in `src/examples/flagship/` or [skills/bloodshot/references/first-film.md](skills/bloodshot/references/first-film.md).
   List editable controls with `./scripts/bloodshot params <film>` (or `./target/<film> --params --json`)
   and adjust them without rebuilding via `--set NAME=VALUE`.
2. Run `./scripts/bloodshot verify <film>` until it prints `CLEAN`. Fix the scene, not the thresholds.
3. Inspect `./scripts/bloodshot beats <film>` or `strip <film>` beside your reference before rendering.
   To render selected shuttered frames in one bake, run `./target/<film> --stills <dir> --at f0,f12,...`
   (writes `<dir>/fN.png`; optional `--json`, `--views`, `--negative`, `--resume`, `--loop`).
4. Run `./scripts/bloodshot render <film>` for 1080p60 only once stills match; check motion and sound.

## Cinema craft

Summary of the core rules (full guides live in `skills/bloodshot/references/`).

- **Material & light.** Use `Stage.surface` (`.glass`, `.sculpted`, `.brushed`) over flat grey
  boxes, `Stage.shader` stamps (`OpticalBeam`, `HatchSpan`) in linear light, SF Symbols via
  `ImageSpec.sf_symbol`, and a `CinemaGrade` (`apple_dark`, `crimson_halation`, `editorial_print`,
  or `studio_neutral` for calibrated 3D).
- **Groups move as layers.** Wrap moving/fading groups in `Stage.layer_begin` .. `layer_end`
  (up to `LAYER_MAX` = 64 flat layers; 8 linear stack slots).
- **Audio.** Keep silence silent by default — never inject `add_studio_bed` or synthetic room-tone
  unless explicitly asked (`MixGraph.new` defaults `room_tone_dbfs` to `.None`). Master once to a
  BS.1770-4 target (`MixGraph` with voice, `audio.sfx.Track.master_clean` without); leave ~0.5 dB
  headroom for AAC and never master sparse foley alone to `-16 LUFS` or with single-pass `loudnorm`.
- **Timing & easing.** Put picture and sound cues on one `BeatGrid`; declare hard cuts in
  `Scene.cuts`. Never use `Smoothstep`/`smoother` on position, scale, or camera glides — use
  `Ease.snap()`, `Ease.whip()`, `ExpoOut`, `CircOut`, `Bezier`, or springs (`spring_snappy`,
  `spring_smooth`, `spring_camera`, `spring_tactile`, `spring_settle`; `src/core/ease.blood`).
- **Camera, bleed & type.** Zoom with `CameraRig` (keep `MacroLens` zoom near 1.0). Declare
  off-frame placement with `Stage.place_bleed` or `Stage.bleed_begin` .. `bleed_end`. Measure type
  with `SfText` / `TypeStyle.tracking(em)` and stay inside frame budgets (4,096 tris/quads/strokes,
  256 shader rects).

## Worktrees, builds and renders

- **Toolchain.** On macOS arm64 and Linux x86-64, run `./scripts/bloodshot setup` in a fresh
  checkout or worktree. It installs the pinned Blood `0.0.29` compiler, its standard library and the
  workspace packages at `scripts/BLOOD_SHA`. See [setup](docs/setup.md) for prerequisites, overrides, Windows and recovery.
- **Linked worktrees.** To reuse a matching installation, copy `pkg/` as real files
  (`cp -cR <main>/pkg pkg` on macOS or `cp -a <main>/pkg pkg` on Linux), and export
  `BLOOD_BIN=<main>/.toolchain/blood-0.0.29-$(cut -c1-9 scripts/BLOOD_SHA)/bin/blood` and
  `BLOOD_STD_STORE=<main>/.toolchain/blood-0.0.29-$(cut -c1-9 scripts/BLOOD_SHA)/bin/std-store` (or
  `<main>/.blood/std-store` for `sync`-populated checkouts). Blood 0.0.29 stores workspace
  caches under `<cache>/v1/ws/<key>/f52/` (override with a `0700` `BLOOD_CACHE_DIR` outside the checkout).
- **Builds & remote renders.** `verify`, `strip`, `beats`, and `render` rebuild incrementally and
  notice timestamp-preserving edits. `target/<film>` is a standalone macOS executable; copy it
  with its referenced assets (preserving repo-relative paths) to run on another compatible Mac.
  Nothing rendered is committed.
