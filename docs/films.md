# Example films and rendering

Run commands from the repository root after [setup](setup.md). To write your own
scene, start with [the first film tutorial](../skills/bloodshot/references/first-film.md).

## Starter films

| Film | What it is | Length |
|---|---|---|
| [`celadon`](../src/examples/flagship/celadon.blood) | Silent 3D path-traced study of a turned ceramic cup (with `FilmParams`) | 2.0 s |
| [`copper_relay`](../src/examples/flagship/copper_relay.blood) | Pin meets socket at 120 BPM; one contact drives lamp and sound | 2.5 s |

For the guided 3D walkthrough of `celadon`, see
[Lesson 2](../skills/bloodshot/references/first-film.md#lesson-2-turn-a-rim-into-a-volume--scene3d).

`./scripts/bloodshot list` shows every film under `src/examples/` grouped by folder.
Only `flagship/` is populated today; the launcher also accepts `bgrep/`, `hex/` and `studies/`.

## Build and render

```sh
./scripts/bloodshot check                  # the gate: layout, types, DAG, lint, file sizes, tests
./scripts/bloodshot list                   # every film, by folder

./scripts/bloodshot build copper_relay     # compile a film -> target/copper_relay
./scripts/bloodshot verify copper_relay    # check all 150 frames on the CPU
./scripts/bloodshot beats copper_relay     # 1080p stills at every beat
./scripts/bloodshot render copper_relay    # the full 1080p60 film -> target/copper_relay.mp4
```

Use the short name regardless of the film’s folder. `verify`, `beats` and `render` build it if needed.
On macOS, the compiled film also accepts these commands:

```sh
./target/copper_relay --preview                    # interactive scrubber
./target/copper_relay --still frame.png --at 1.5s  # one sRGB still
./target/copper_relay -o review.mp4 --layout-size  # 1 px/pt preview (keeps framing, fps, shutter, audio)
./target/copper_relay -o out.mp4 --preset master   # export presets: master, social-x, prores, ...
```

`copper_relay` synthesises its own audio to a temporary WAV file on audio-using runs (guarded by `FilmCli.uses_audio()`, so silent commands such as `--still`, `--stills`, `--crop`, `--dump-layout` and `--lint --no-audio` skip it; pass `--audio-out target/copper_relay.wav` to save a copy) and needs no external assets.

## Follow the preview with external audio

On macOS, give the film scrubber a dedicated file in an existing writable directory:

```sh
./target/copper_relay --preview --preview-state target/play.json
```

The window stays silent. An external player can reopen the file on each poll to
read the latest JSON object. Each update atomically replaces the file:

```json
{"playing":true,"frame":90,"time_ns":1500000000}
```

Seek to `time_ns` (nanoseconds from film start at the zero-based `frame` and
effective FPS), then play or pause according to `playing`. Expect an initial
snapshot, updates on play, pause, seek and loop, and a refresh about every
100 ms while playing. Slow frames can delay updates; inputs within one window
poll share a snapshot. A paused, idle window does no writes. Normal close
leaves `playing:false`. After publishing, a preview that encounters an error
also tries to write `playing:false` at the latest frame. Stop audio on process
exit too, since a crash or failed write can leave an older snapshot.

Use a local path because writes are synchronous. For a filename beginning with
`-`, pass `./-name` so it cannot be mistaken for an option. A failed write ends preview
with a diagnostic. `--preview-state` requires explicit `--preview` and no other
output mode. Omit it to disable file updates.
