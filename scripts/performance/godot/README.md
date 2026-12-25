# Godot 4 runtime fidelity

`./scripts/bloodshot performance godot-check` (`src/host/character/performance_godot.blood`) loads an exported performance GLB in headless Godot 4 with
`GLTFDocument`, plays it through `AnimationPlayer` on its own `1/fps` clock,
and compares the world skeleton with `capture.motion` and `fit.json`.

## Godot

Use the official macOS build from https://github.com/godotengine/godot/releases.
Unpack it under `target/fidelity/godot/toolchain`, or point to it with
`GODOT_BIN`, `--godot`, or `godot` on `PATH`. Nothing is installed globally.

## Run

```sh
./scripts/bloodshot performance godot-check \
  target/horizon/variants/turnfull/tall \
  target/horizon/variants/stand/tall
```

```sh
./scripts/bloodshot performance godot-check target/horizon/variants
```

Reports and raw skeleton dumps land in `target/fidelity/godot/{reports,raw}`;
exit status is 0 only when every case passes.

## Checks

| check | proves |
|---|---|
| `clock` | frames/fps/length, key count, non-looping, seek at `i/fps`, and a fixed `1/fps` advance loop |
| `skeleton` | joint order, hierarchy, identity transform, rest offsets and leg scale |
| `world` | every joint and frame matches `capture.motion`; the pose is not frozen |
| `travel` | Root stays at floor height, does not rotate, and follows the motion path |
| `support` | fit intervals match motion flags; flat plants and toe-pad holds do not drift; check joint heights against the planted datum where available |

Godot's `generate_scene` defaults to `bake_fps=30`; the sampler passes the
source fps, or a 25 fps take loads at 30 fps and planted feet move by
millimetres. Clips are right-handed Y-up (+X actor left, +Z forward), so a
mirrored or converted import fails `world`.

The floor check uses joint origins, not shoe vertices. Run `performance verify` as well to test the actual sole and toe skin at keys and half frames.

Rest offsets come from `fit.target.offsets_m` when present, else
`fit.observed.offsets_m` (already metres, boot at bind scale 1). Target wins.

## Tests

```sh
./scripts/bloodshot test --only src/character/eval/godot_check
```

Hermetic mutations cover mirroring, resampling, root height, planted
drift, flags, rest offsets, frozen pose, and observed vs target offsets.
