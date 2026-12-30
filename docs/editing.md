# Editing and playback

[Inspect a movie](#inspect-an-encoded-movie) ·
[Edit a take](#edit-a-take-without-rebuilding) ·
[Cut a timeline](#cut-a-live-shot-into-a-timeline) ·
[Live stream-plate clips](#live-stream-plate-clips-macos-and-linux)

Run these commands from the repository root after [setup](setup.md).

## Inspect an encoded movie

```sh
./scripts/bloodshot frames cut.mp4 --at f180 --out still.png
./scripts/bloodshot frames cut.mp4 --at 0,180,359 --out picks.png --json
./scripts/bloodshot frames cut.mp4 --around f180 --out strip.png --json
```

`--at` takes zero-based presentation frames. One frame gives a full-size still. A list
gives a labeled contact sheet in request order, including repeats. `--around` includes
four neighbors on each side by default. `--span 60 --step 15` picks every fifteenth
frame out to 60 frames on either side, clipped to the movie. Sheets hold up to 121 pictures.

`--json` reports each frame's `index`, `time_s` and exclusive `end_s` on the source clock.
`--at` also reports `tile` as `[x,y,width,height]` in PNG pixels, excluding the label.
With audio, `peak` is the largest absolute sample on any channel in that interval
(1.0 is full scale). AAC is decoded from the start to preserve its history. Use
`--no-audio` for a faster picture-only pass on long recordings.

Use local indexed, constant-rate MP4/MOV files with unrotated, square-pixel, progressive
8-bit SDR H.264 (4:2:0). The tool reads the first video track and, if present, the first
audio track. It accepts AAC timed in samples at the decoded rate (up to 8 channels at
192 kHz). Use `--no-audio` to ignore other audio formats. Videos can have up to two
million frames and 40 megapixels per picture, with neither side over 8192 pixels.
For variable-rate footage, rotated phone video, other codecs or project comparisons,
use `./scripts/bloodshot review cut.mp4 --around f180 --out strip.png --json`.

The first call builds `target/bloodshot-frames` with the pinned Blood toolchain
([scripts/install-toolchain.sh](../scripts/install-toolchain.sh), [scripts/BLOOD_SHA](../scripts/BLOOD_SHA)) and its standard library.
This tool can build without `bloodshot sync` or a GPU. On macOS it uses Apple's
built-in frameworks (AVFoundation, CoreMedia, CoreVideo, CoreGraphics, CoreText
and ImageIO) for decoding, RGB conversion, PNG encoding and captions in one
process, with no FFmpeg, ImageMagick or Homebrew packages required. On Linux it
links FFmpeg 8+ (including libavfilter) and FreeType; for byte-exact Linux
picture comparisons, use the same FFmpeg version on both sides, because the `scale`
filter changed how it places chroma samples in 9.1.

The Linux build expects FFmpeg 8+ development libraries in the system
paths or under `/usr/local`, and FreeType development headers (for example
`libfreetype-dev` on Debian/Ubuntu; no ImageMagick required). Windows
users can use `review`. The standalone binary uses
`assets/fonts/ibm-plex-mono-400.ttf` from the working directory for sheets; set
`BLOODSHOT_FRAMES_FONT` to the font's full path when running it elsewhere. Run
`blood run tools.frames_parity.main` with FFmpeg (including libx264) and ffprobe
to compare test movies with `review` (byte-exact pictures and AAC peaks on Linux,
bounded MAE and AAC peak tolerances on macOS for VideoToolbox chroma upsampling
and AudioToolbox AAC rounding, and bounded caption-bar MAE against `magick` for
native FreeType and CoreText rasterization).

To find shot boundaries and audio cues on an editing frame grid, run `project landmarks`:

```sh
./scripts/bloodshot project landmarks cut.mp4 --rate 30
```

Each entry in `cuts` gives `frame`, `seconds`, `kind` and `strength`, ordered by
`(frame, kind)`. Video streams report hard cuts as `"picture"` using FFmpeg's 0..1 RGB
scene-change score (default `--picture-threshold 0.3`, range `0.01..0.99`). Audio streams
report `"onset"` and `"beat"` normalized to the strongest onset in the requested range.
Simultaneous audio and picture hits on the same frame are both kept with their distinct
`kind` labels; `--min-gap-ms` collapses nearby hits within each modality separately.
When `--limit` truncates `cuts`, it ranks the combined audio and picture list by
`strength` descending (comparing normalized audio strength directly with the 0..1 RGB
scene-change score; ties break by `frame`, then `beat`, `onset`, `picture`), outputs the
kept entries in `(frame, kind)` order, and records the dropped count in `truncated.cuts`.
Audio-only inputs skip video analysis, and video-only inputs report picture cuts with
`null` audio metrics and an empty `silences` list.

## Edit a take without rebuilding

A film that declares `FilmParams` (`src/host/commands/params.blood`) owns its editable controls.
`src/examples/flagship/` ships `celadon` (which declares `FilmParams` such as `key_width` and
`glaze`) and `copper_relay` (which declares none). The commands below use `<film>` as a
placeholder for a parameterized film (for example, one exposing a `take` choice, a `return_hit`
cue, a material roughness, and `camera.azimuth`).

`params` lists control names, types, limits and current values. Pass edits on the command
line with `--set` (or load a JSON object with `--params-json` / `BLOODSHOT_PARAMS`, where
precedence is `BLOODSHOT_PARAMS < --params-json < --set`):

```sh
./scripts/bloodshot params <film>
./scripts/bloodshot frame <film> f100 target/look.png \
  --set take=alt --set return_hit=+350ms --set surface.roughness=0.37
./scripts/bloodshot render <film> target/impact.mp4 \
  --params-json target/look.json --around return_hit --pad f12 \
  --set camera.azimuth=-12deg
```

Signed time edits shift a cue relative to its previous value in whole milliseconds. A
`--set` passed to `render` lasts for that render only. Named material controls survive
changes to mesh fragment count or order.

Use `--set` and `--params-json` to pass overrides from the CLI. Native `motion.take/1`
overlay resolution (`src/project/schema/overlay.blood`), the resident `TakeSource` /
`TakeFilm<Pose>` pipe (`src/host/io/take_source.blood`), and inline `motion.take/1` timeline
playback (`src/project/media/live_take.blood`, below) run in Blood.

## Import a numbered image sequence

To import a numbered PNG or JPEG sequence as one clip without a lossy intermediate encode,
pass an EXR-style frame pattern (`%d`, `%04d`, or a run of `1..12` `#` marks in the file
name) and `--source-rate` (defaults to `--rate`):

```sh
./scripts/bloodshot project init frames/f_%04d.png --source-rate 25 -o target/cut.json
```

Pass directory names literally to `init`. In a project JSON pattern, write `%%` for
each literal `%`, including in parent directories and when using `####`.
`init` discovers `frame_origin` and `count` from matching files and writes a
`type: "image_sequence"` media entry (explicit `files` lists are also accepted, and
`package` rewrites patterns into content-addressed `files` entries checked by
`verify-package`). Validation inspects every frame header (up to 128 MiB, 16384 px per side,
32 megapixels; no animated PNGs or mixed PNG/JPEG sequences) and reports missing frames,
format mismatches and oriented size changes with the offending `frame` number. Every frame
is tracked in `project` dependencies, `validate --hash` / `inspect --hash`, protected-output
checks, `package` input stamps and preview stale-frame checks.

A sequence can contain up to 100,000 frames. A package can contain **4,096 distinct
assets** totaling at most 64 GiB across all sequences, other media, fonts, pins and
rewritten child projects. Identical file contents count once, even at different
paths. The packed project and each child are limited to 16 MiB each and the manifest
to 2 MiB. `project package --dry-run` checks these limits before writing. `--max-bytes`
sets a separate total budget including metadata (default 1 GiB).

PNG and JPEG sequences render on the native compositor (`--engine auto`, `metal` or
`vulkan`; `--engine linear` remains EXR/10-bit-HEVC only, and `--engine ffmpeg` rejects
them). Each frame decodes lazily (with a stat-checked single-frame cache) into associated
linear-sRGB `RGBA16F` (11-bit significand), including PNG alpha and `tRNS`.

- On macOS, a deep canvas bypasses the 8-bit UI target only when the source exactly
  matches the canvas size, fills it without crop, pan or scaling, has unit tint and
  has no active `fx.picture`. Other placements can lose 16-bit PNG precision.
- On Linux and Windows, the project compositor binds external plates as straight
  sRGB `RGBA8`. `StreamPlate` backdrops retain `RGBA16F`.
- macOS uses ImageIO and Core Graphics color management, including embedded profiles.
  Linux and Windows assume sRGB for JPEG and untagged PNG, ignore ICC profiles, and
  use the sRGB curve for PNG `sRGB` or `gAMA` near 0.45455. Other supported explicit
  `gAMA` values use a power curve. Profiled images can therefore differ across hosts.

## Cut a live shot into a timeline

The native project player can cut a registered `motion.take/1` producer like footage
(register the executable, assets and render environment in `src/project/media/live_take.blood`). It copies the pose into the cut, so you can change
the camera without editing the original take. The preview and export use the same
[picture channel](../ARCHITECTURE.md#2-the-frame-pipeline). This path has been exercised
on macOS and Linux. The Windows reader has been cross-compiled; native playback still
needs a Windows check.

```sh
./scripts/bloodshot project init target/take.json -o target/edit.json --rate 60 --size 320x400
./scripts/bloodshot project preview target/edit.json
```

Send `{"at":92}`. Copy the returned revision into `base` and ask for the same
timeline frame with a different lens angle:

```json
{"at":92,"base":"…","ops":[{"op":"patch","media":"src1","props":{"camera.azimuth":-12}}]}
```

`takes.src1.frame` is the source picture the cut requested. Slip the clip and that
number changes. `builds` counts recordings, so a camera change or a slip leaves it
at one, while an edit that invalidates a baked field or simulation advances `builds`
to two. `frame_hash` identifies the composite; the source has its own hash under
`takes.src1`. Send the returned `undo` array as `ops` to restore the previous shot.

Save the cut with `{"save":"target/wide.json"}` (saving refuses with
`stale_revision` if the project file on disk changed since it was loaded). When
another process rewrites the project file in place (for example `project apply`),
send `{"reload":true}` to re-read and validate it without restarting the
session; the reply returns `reloaded: true` and the new `revision`. If the
session has unsaved in-memory `ops`, `reload` fails with `unsaved_changes`
unless you pass `{"reload":true,"force":true}` (optional `base` checks the
session's current revision, matching `at`, `ops` and `save`). A missing,
malformed or invalid file on disk fails the request and leaves the loaded
document intact. After the preview ends, render it:

```sh
./scripts/bloodshot project render target/wide.json --frame-hashes -o target/wide.mp4
```

The live input supplies opaque pictures. Put sound on its own track. Clip
`gain_db` accepts either a number in `-120..36` or a `transform.keys` list in
clip-local project frames (`linear`, `hold`, `smooth`, or `bezier`, plus
optional `audio_range` from `project audio-keys --tag-range`), interpolated in
dB per 48 kHz sample after `speed`/`ramp` and before `fade_in`/`fade_out`. Each
render, mux, or loudness window allows up to 64 varying `gain_db` spans and 300
envelope-seconds (57,600,000 bytes of temporary 48 kHz mono `f32le`; constant
spans use no envelope file), and `project loudness --emit-ops` shifts every key
value while retaining any first-key `audio_range` tag unchanged. Use
`./scripts/bloodshot project schema --section live_take` for the source fields
and `--section audio_gain` for volume automation.

To export a single-clip audio edit (such as scalar or keyframed `gain_db`)
without re-encoding the approved picture, pass `--preserve-video`:

```sh
./scripts/bloodshot project render cut.json --preserve-video -o out.mp4
```

`--preserve-video` stream-copies the source clip's video packets and original
track timescale (`-c:v copy -video_track_timescale`) while running the normal
48 kHz project audio mix (`aac` 256 kbps for H.264/HEVC, `pcm_s24le` for
ProRes, or omitted with `--no-audio`). It is strictly opt-in and fails closed
before creating any output or staging directory (field `preserve-video`) when
new pictures or re-timing would be needed. Eligible projects have exactly one
untrimmed clip covering the full timeline (`at: 0`, `in: 0`, `duration` equal
to source frame count, full render range `[0, extent)`), `video: true`,
`speed: 1`, `clock: "time"`, `opacity: 1`, full-canvas `rect`, `blend:
"normal"`, no `ramp`, `effects`, `transform`, `pin`, `parent`, `matte`,
`matte_visible`, `fit_align`, `optical_glow`, shutter sampling, or live
`stream_plate` entries in `media` (even if unused; audio-only fields `gain_db`,
`fade_in`, `fade_out`, `audio_offset_samples`, and `audio` are allowed). The
source must be an MP4 or MOV (with an explicit `format_name` and
`format.start_time` of 0) with one non-attached-picture, explicitly
`progressive`, opaque, 1:1-SAR video stream with an identity display matrix (no
rotation, mirror/flip, scale, shear, or translation) and no non-zero legacy
`rotate` tag, explicit limited-range BT.709 tags (`color_range: tv`,
`color_space: bt709`, `color_primaries: bt709`, `color_transfer: bt709`), in
`h264`/`hevc` (`yuv420p`) or `prores` (`yuv422p10le`, `.mov` output), matching
project size and constant frame rate (both `avg_frame_rate` and
`r_frame_rate`), `start_pts` 0, exact `frames / rate` duration, a `1/N`
`time_base` with integer ticks per frame, and no whole-millisecond quantized
PTS (checked with a fallible `V:0` packet probe that rejects probe failures and
missing `pts`). Use `--engine auto` or `--engine ffmpeg`, omit `--codec` or
match the source codec (`h264`, `hevc`, or `prores`), and do not combine it
with `--quality`, `--keyframes`, `--draft`, `--frame-hashes`, `--transparent`,
`--proof-bg`, `--video-mbps`, `--max-bytes`, or `--audio-kbps`. The receipt
adds `"preserve_video": true` after verifying the staged output's codec,
`codec_tag_string`, present exact `start_pts` 0, nominal rate (`r_frame_rate`),
rational `time_base`, and duration. Container metadata and chapters are
still stripped (`-map_metadata -1 -map_chapters -1`), and CFR is checked from
stream headers plus the whole-millisecond prefix probe rather than scanning
every packet in advance. See `project schema --section preserve_video`.

## Character animation

[Performance Studio](../scripts/performance/README.md) fits single-person movie observations directly
to an animated GLB and a Blood joint track with `./scripts/bloodshot performance mocap`. For a box
transfer, the separate score compiler directs mass, grip geometry, fatigue and timing.

## Live stream-plate clips (macOS and Linux)

`--engine linear` can read a scene already open in a local external stream-plate daemon session over
pure-binary `plate.bin-rpc/1` (`BKU1`, opcodes `0x0f` `SessionInfo`, `0x10`
`RenderFrame`, `0x1a` `RenderSequence`; zero JSON on the wire and zero
Psychoscript). Use one session for each live scene file: `blend` for a Blender
`.blend` file (enforces the `.blend` suffix), or `source` for any other regular
file served by a non-Blender `plate.bin-rpc/1` producer (set exactly one of
`blend` or `source`). For example, after opening `shotA.blend` and `yard.scene`
as `shotA` and `shotB`, save this `edit.json` beside them:

```json
{
  "version": 1, "size": [1920, 1080], "rate": "24",
  "media": {
    "a": {"type":"stream_plate", "blend":"shotA.blend", "session":"shotA", "scene":"Scene",
          "camera":"Cam_Hero", "passes":["beauty"], "frames":48, "frame_origin":1},
    "b": {"type":"stream_plate", "source":"yard.scene", "session":"shotB", "frames":48}
  },
  "clips": [
    {"id":"first", "src":"a", "at":0, "in":0, "duration":48, "track":0},
    {"id":"second", "src":"b", "at":48, "in":0, "duration":48, "track":0}
  ]
}
```

```sh
./scripts/bloodshot project preview edit.json --engine linear
# Send JSON lines on stdin, e.g. {"at":47}, {"at":48}, {"at":47}
./scripts/bloodshot project render edit.json --engine linear --codec exr -o delivery --no-audio
./scripts/bloodshot project freeze edit.json -o frozen_takes
```

* `in` is a zero-based picture index. The native sequence clock applies slips,
  trims, reverse, holds and ramps before adding `frame_origin` (default 1).
  Set `frames` to enforce the shot's edit bounds. The default scene is `Scene`.
* `camera` selects an existing camera object. Optional `engine` (`CYCLES` /
  `EEVEE` for `blend`, defaulting to `CYCLES`; `AUTO` / `CYCLES` / `EEVEE` for
  `source`, defaulting to `AUTO`, wire tag `2` for "producer-chosen / neither"),
  `device` (`AUTO`, `CPU`, `GPU`, `OPTIX`, `METAL`), `samples`,
  `percentage`, `file_format` (`OPEN_EXR` / `OPEN_EXR_MULTILAYER`) and
  `film_transparent` override the render. Scene and light edits stay in
  `ba run *.blood` or the external producer (inline `lights` overrides were removed). HALF or FLOAT EXR
  channels decode into associated RGBA16F.
* `SessionInfo` (`0x8f`) replies may append an optional trailing `opt_str`
  `producer` label (up to 256 UTF-8 bytes, no ASCII control characters) after
  `sequence_digest`; older replies without it remain valid. When non-empty,
  `project render` receipts record it at `stream_sources.<id>.producer`, and
  full `project inspect` (without `--compact` or `--at`) writes it at
  `sources.<id>.stream_plate.producer`. Full `project inspect` probes each
  distinct `session` once with a 1 s timeout, reusing that `SessionInfo`
  reply (including failures) across sources sharing the session for that
  `inspect` call only while still verifying session, file and scene identity
  per source. The `producer` key is omitted when the reply omits it or leaves
  it empty, or on `inspect` when the session is missing, unreachable, times
  out, fails, or does not match that source (without failing `inspect`).
* Live `stream_plate` sources carry picture only (`audio: false`). Put sound on
  its own audio media entry and track in `edit.json`, aligned to the clip's
  `at` frame.
* Multi-layer EXR (`OPEN_EXR_MULTILAYER`) is supported on `SEQ_STREAM` on both
  macOS and Linux: set `layer` (e.g. `"ViewLayer.Depth"`) to select one named
  EXR layer, or `layers` to map pass roles (`shadow_mult`, `indirect_add`,
  `beauty`, `matte`) to EXR layer names. Slots sharing the same render settings
  share one cached multi-layer EXR per frame.
* No daemon is spawned or stopped by Bloodshot. `BLOODSHOT_PLATE_RUNTIME_DIR` defaults to
  `~/.stream-plate`. A missing session, wrong open file/scene, malformed reply or
  timeout fails the request; failed renders are not replayed. Use
  `bloodshot project freeze` to seal cached live stream-plate sources into portable
  `plate.take/1` bundles before packaging.

Rendered EXRs live in the stream-plate daemon's persistent `ba-frames` store (`use_cache: true`)
and are never deleted by Bloodshot. Freshness uses two tiers: a fast O(1)
`(pid, producer_generation)` fence (read-only commands never bump it) followed
by a per-camera `sequence_digest` check when the fence moves, so editing one
camera leaves sibling cameras in the same scene file cached and undoing an edit
hits the persistent EXR cache with zero renders. On `project render`, Bloodshot
preflights the exact needed frames and batches them through `RenderSequence`.
Replies include `cache_stats`, `stream_renders`, `stream_cached` and `frame_hash`.

The `BKU1` wire codec and IPC helpers live in `src/project/plate/plate_wire*.blood` and
`src/project/plate/plate_ipc.blood`.
