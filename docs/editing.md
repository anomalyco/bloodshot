# Editing and playback

[Inspect a movie](#inspect-an-encoded-movie) ·
[Extract audio](#extract-audio-to-wav) ·
[Edit a take](#edit-a-take-without-rebuilding) ·
[Cut a timeline](#cut-a-live-shot-into-a-timeline) ·
[Trim and join movies](#trim-and-join-movies-without-re-encoding) ·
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

## Extract audio to WAV

Extract an audio stream from a movie or audio-only file to a 16-bit PCM WAV
without creating a project or changing its level (also available in the standalone
`bloodshot audio` binary):

```sh
./scripts/bloodshot audio talk.mp4 --from 60s --to 120s --rate 16000 --mono --out talk.wav
./scripts/bloodshot audio rec.mkv --stream 1 --mono --rate 16000 -o mic.wav
```

- **Stream:** `--stream N` counts only audio streams, starting at `0` (the default).
  Use `--stream 1` for the second audio track even when video comes first.
  WAV accepts only `0`. A missing stream fails without writing output.
  `source.stream` reports the selected number.
- **Range and clamping:** `--from` (inclusive, default `0s`) and `--to` (exclusive,
  default EOF) or `--duration` (mutually exclusive with `--to`) are interpreted on
  the zero-based container timeline (relative to `format.start_time`). Times
  require an explicit unit or clock format: `0`, `60s`, `1.5s`, `1500ms`,
  `MM:SS[.frac]`, or `HH:MM:SS[.frac]`. Extraction returns the intersection with
  the actual audio stream without inserting synthetic silence:
  - **Delayed stream starts:** `source.start_s` reports `max(0, stream.start_time - format.start_time)`.
    When `--from` is omitted, extraction begins at `source.start_s` without setting
    `clamped`. An explicit `--from` earlier than `source.start_s` is clamped forward
    to `source.start_s` and sets `"clamped": true`.
  - **End clamping:** on the direct WAV path, `clamped` is `true` when the rounded
    `--to` frame exceeds the exact source frame count. On the FFmpeg path, `clamped`
    is derived from the actual decoded output frame count (not potentially
    approximate container duration headers), comparing against the requested
    `[max(from, source.start_s), to)` span with a rounding tolerance of
    `max(2, ceil(dst_rate / src_rate) + 1)` output frames.
  - **Empty and tiny ranges:** selections that end at or before `source.start_s`,
    start at or past EOF, are shorter than one source or output sample, or decode
    to 0 samples fail with exit code `2` without writing an output file.
- **Rate and channels:** `--rate` accepts `8000..192000` Hz (default: source rate).
  Pass `--channels 1..8`, `--mono`, or `--stereo` (default: source channel count).
  No loudness normalization, gain, or limiter is applied (`"gain_db": 0`). Both
  paths duplicate mono to stereo at unity (`L = R = M`, via explicit
  `pan=stereo|c0=c0|c1=c0` on FFmpeg rather than its `-3 dB` default) and downmix
  stereo to mono as `0.5 * (L + R)` (explicit `pan=mono|c0=0.5*c0+0.5*c1` on
  FFmpeg).
- **JSON output:** prints one JSON object to stdout (and accepts `--json`) with
  `status`, `input`, `out`, `format` (`"pcm_s16le"`), `bits_per_sample` (`16`),
  `sample_rate`, `channels`, `samples` (frames per channel), `total_samples`
  (`samples * channels`), `from_s`, `to_s`, `duration_s`, `range_s`, `clamped`,
  `gain_db`, and `source` (`stream`, `codec`, `sample_rate`, `channels`, `start_s`,
  `duration_s`). For non-WAV containers, `source.duration_s` is the
  container-reported value (which may be approximate), while `samples`,
  `duration_s`, `from_s`, `to_s`, and `clamped` reflect the actual decoded output.
- **Safe output:** `-o`/`--out` must end in `.wav`. Output is staged in a private
  sibling directory and published atomically under the parent directory lock.
  Existing files are refused unless `--replace` is passed; symlinks (including
  dangling ones), directories, non-regular files, and the input file itself
  (including hard links) are always refused.
- **Decoding and metadata:** RIFF/RF64 WAV inputs are scanned strictly on a single
  file descriptor (validating container bounds, even-byte chunk padding, sample
  rate/alignment, and rejecting duplicate `ds64`/`fmt `/`data` chunks).
  Uncompressed mono/stereo RIFF/WAVE inputs (`8000..192000` Hz) targeting mono or
  stereo run directly in Blood—reading and decoding only the selected slice—when
  the preflighted peak memory (input slice + optional stereo `f32` decode +
  resampler + PCM16 + WAV output) fits within 256 MiB and the output fits in a
  4 GiB RIFF container. Same-rate 16-bit PCM slices (and mono-to-stereo) copy raw
  samples verbatim, and rate changes use `audio.PolyphaseResampler`. Movies,
  compressed audio, RF64, >2-channel conversions, out-of-range source rates, and
  extractions exceeding the memory or 4 GiB RIFF limit stream through local
  `ffprobe` and `ffmpeg` with `-protocol_whitelist file`, `-map_metadata -1`,
  `-map_chapters -1`, and `-rf64 auto` (stripping input metadata so oversized tags
  cannot bloat the output WAV header).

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

## Match a project to a video

```sh
./scripts/bloodshot project init portrait.mp4 --match-source -o target/cut.json
```

`--match-source` uses the first video file's `project probe` values: `display_size`
(including pixel aspect ratio and quarter-turn rotation) and `rate` (the average
frame rate, including fractions such as `30000/1001`). Pass `--size 1080x1920` or
`--rate 24` to override either setting independently. Without `--match-source`,
the defaults remain 1920x1080 at 60 fps.

Audio, stills, numbered sequences and nested compositions do not supply these
settings. Matching requires a video file. Sequences default to the resulting
project rate unless you pass `--source-rate`.

## Overlay a static PNG with FFmpeg

For CPU export, add a PNG matching the canvas dimensions to `media` as a single
file (`"title":"title.png"`). Place it above the video in `clips`, for example:

```json
{"id":"card","src":"title","track":1,"at":8,"in":0,"duration":24}
```

`project validate edit.json --engine ffmpeg` checks the graph. Running
`project render edit.json --engine ffmpeg --codec h264 -o out.mp4` shows the card on frames 8 through 31,
including when an excerpt starts inside that interval. The CPU path uses straight
PNG alpha in 8-bit BT.709 YUV before output chroma subsampling. `auto` keeps
stills on the native compositor for linear-light blending and color management.

Use an upright, full-frame still with source `in: 0`, normal speed, unit opacity
and no alignment, fades, transforms, effects or special blending. Other image
placements, JPEGs and numbered sequences still require the native compositor.

## Prepare the next cut during preview

On Linux and Windows, try the experimental H.264 preview option for edits
where cuts land far from a keyframe. Start a new session with:

```sh
BLOODSHOT_PREVIEW_PREROLL=1 ./scripts/bloodshot project preview target/edit.json
```

After consecutive forward frame requests, the resident BGRA renderer looks
ahead up to 24 timeline frames. It can prepare one upcoming movie picture
on a separate decoder, including a cut back into the current file. At the
cut it uses the prepared decoder only if the reader, picture and timeline
frame match and decoding has finished. Otherwise it decodes as usual.

This costs extra CPU and memory during playback. A seek, reload or piece
request cancels pending work. Linear previews, multi-sample shutters and
macOS skip preparation. To compare, restart without the variable and replay
the same sequence. Save each cut and the following frame to separate `.bgra`
files, compare their bytes across runs and check `elapsed_ms` in the replies.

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

## Keep SVG motion targets across revisions

```sh
./scripts/bloodshot project svg cut.json --input mark.svg --prefix mark \
  --element-ids --track 0 --duration 24 --emit-ops > target/mark.json
```

Plan each revision against the same base project with the same prefix. With
`--element-ids`, a circle with `id="Left"` produces clip `mark.id.Left` and
source `mark.id.Left.path`. Replay clip edits against `mark.id.Left` even if
another shape moves ahead of it. Fill and stroke share that clip. A transform
on Left creates group `mark.g.id.Left`; a named `<g>` follows the same rule.
Tracks still follow paint order. Without the flag, IDs remain positional
(`mark.p001`, `mark.g001`).

IDs are case-sensitive across the SVG root, groups and shapes. Unique names
of 1–64 ASCII letters, digits, dots, dashes or underscores appear verbatim.
Other nonempty unique names use `mark.hash.` plus the SHA-256 hex digest of
the UTF-8 name. Missing or empty IDs keep positional names; **all** occurrences
of a duplicate get positional names such as `mark.dup002` or `mark.g.dup001`.
Rename those elements before reusing motion. A collision with an existing
clip, source or group in its respective namespace fails the plan.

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

The live input supplies opaque pictures. Put sound on its own track.
`project render` and `project loudness` copy mono clips to both stereo channels
at unity (`L = R = M`), just like `audio --stereo`. Stereo channels stay
independent, and multichannel sources use FFmpeg’s stereo downmix.

Clip `gain_db` accepts either a number in `-120..36` or a `transform.keys` list in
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

## Trim and join movies without re-encoding

To cut or concatenate MP4/MOV movies without creating a project or re-encoding
pictures or sound, use `bloodshot movie` (also available in the standalone
`bloodshot` binary):

```sh
./scripts/bloodshot movie trim take.mp4 --from 60s --to 120s --out part.mp4
./scripts/bloodshot movie join a.mp4 b.mp4 --out whole.mp4
```

Both subcommands stream-copy compressed packets through local `ffmpeg` and
`ffprobe` with `-protocol_whitelist file`, preserve the video track timescale
(`-video_track_timescale`), color tags (`+write_colr` when any source color tag
is specified for `.mp4`, or primaries, transfer, or matrix for `.mov`, so
untagged clips and range-only `.mov` files do not gain a synthetic `colr` atom),
HEVC `hvc1` tag, and
quarter-turn rotation (`0`/`90`/`180`/`270`), and verify the staged output
before publishing atomically under the output directory lock. `trim` also
preserves container metadata tags (including `creation_time`, `location`, and
`com.apple.quicktime.*` keys such as `creationdate` and `location.ISO6709`) via
`-map_metadata 0` and `+use_metadata_tags`, clearing `ftyp`-derived brand tags
(`major_brand`, `minor_version`, `compatible_brands`) so `.mov`/`.mp4` remuxes
keep the output container's brands. (`join` reads through FFmpeg's `concat`
demuxer, which does not propagate per-input container format tags.)

- **Supported inputs by default:** `.mp4` and `.mov` files with `format.start_time` of `0`,
  one non-attached-picture video stream (`h264`, `hevc`, or `prores`, `start_pts`
  `0`, `1/N` `time_base`), at most one audio stream (`aac`, `alac`, or
  uncompressed `pcm_*`, `start_pts` `0`), and no subtitle, data, or
  attached-picture streams (so nothing is dropped silently). ProRes and PCM
  audio require a `.mov` output path. Mirror, scale, shear, and translation
  display matrices are refused.
- **Stream selection (`trim` only):** `--audio-stream N` keeps the zero-based
  audio stream `N` and drops the other audio streams. `--drop-data` omits all
  data tracks, including MOV timecode (`tmcd`). The flags work independently:
  `movie trim take.mov --audio-stream 1 --drop-data --out mic.mov` keeps the
  second audio stream. Missing ordinals, subtitles and attached pictures are
  refused. The receipt lists each dropped stream by type and absolute input
  index. JSON includes `audio_stream` (ordinal or `null`) and `dropped_streams`
  (`index`, `codec_type`, `codec_tag_string` for each omission).
- **`trim`:** `--from` (default `0`) and `--to` (exclusive, default EOF; must be
  `> --from` and `<=` video duration) accept `0`, `60s`, `1.5s`, `1500ms`,
  `MM:SS[.frac]`, or `HH:MM:SS[.frac]`. When `--from` is not on a video
  keyframe, the start moves back to the nearest preceding keyframe and is
  reported (`start_moved: true` in `--json`). With B-frames, `--to` moves back
  to the latest closed presentation-order packet boundary at or before `--to`
  (`end_moved: true`) so no kept frame loses a reference or leaves a PTS gap.
  Pass `--exact` to refuse instead of moving either boundary. Open-GOP leading
  frames that present before the start keyframe are refused. Bounded trims cut
  video and audio with packet-drop bitstream filters (`-bsf:v`/`-bsf:a
  noise=drop=...`, leaving kept packet bytes untouched) and partition audio
  packets by `pts + duration`: packets ending at or before the start keyframe
  that the demuxer retains (initial priming at PTS `0`, or packets ending after
  the start keyframe's DTS when seeking) are counted as preroll, while packets
  with `actual_from < pts + duration <= actual_to` (including a packet
  straddling `actual_from`) are counted as audible. An explicit `--to` applies
  this audio cutoff even when `--to` equals video EOF, so audio tails extending
  past the video end (including a trailing AAC packet whose raw `pts + duration`
  exceeds `--to`) are dropped rather than leaked. Omitting `--to` copies both
  video and audio through their own EOFs (keeping any trailing audio tail and
  verifying audio duration against the source audio end). Adjacent trims
  `[0, T)` and `[T, U)` therefore partition audio packets with no duplicates or
  loss.
- **`join`:** takes two or more inputs and refuses before staging—naming the
  differing field—when video codec, codec tag, profile, level, size, SAR, pixel
  format, field order, color tags (`color_range`, `color_space`,
  `color_primaries`, `color_transfer`), rotation, `r_frame_rate`, `time_base`,
  or extradata hash differ, or when audio presence, codec, tag, profile, sample
  format, sample rate, channels, channel layout, `time_base`, or extradata hash
  differ. Each input must start on a video keyframe at PTS `0` with audio and
  video durations within 50 ms of each other. Before staging, `join` also checks
  every adjacent audio seam and refuses non-monotonic, overlapping, or `> 50 ms`
  gap seams (`field: "audio_seam"`) instead of silently truncating or shifting
  packets (for example, joining two non-adjacent trims whose straddling AAC
  packets overlap). Because FFmpeg's `concat` demuxer matches streams
  positionally by index, any input not already in canonical `[0: video, 1:
  audio]` order (such as an audio-first MP4) is remapped into a staged copy
  before concatenation; on inputs after the first, fully-discarded negative-PTS
  audio preroll (`pts + duration <= 0`, such as AAC priming packets) is dropped
  in the same staged pass (`dropped_audio_preroll_packets` in `--json`).
- **Optional AAC overlap handling:** `movie join head.mp4 tail.mp4
  --drop-overlapping-aac --out cut.mp4` permits dropping one incoming AAC
  packet per overlapping seam if it straddles time zero and the next packet
  passes the usual seam checks. This discards audible samples and can leave
  an audible gap. Clean seams keep all audible packets. Non-monotonic starts,
  residual overlaps and gaps over 50 ms still fail. The receipt reports the
  affected inputs and planned gaps (`dropped_audio_overlap_packets` and
  `audio_overlap_drops` with one-based `input` and `gap_s` in JSON). The first
  retained packet after each drop must match its planned PTS and byte size.
- **Verification and safe output:** before publishing, the staged file is
  re-probed for canonical `[0: video, 1: audio]` stream order, matching codec,
  tag, size, pixel format, color tags, rotation, `time_base`, `start_pts == 0`,
  keyframe start, exact video packet count and `duration_ts` (plus first-packet
  size on `trim`), monotonic video/audio DTS, exact audio packet count and
  preroll/audible split on **both** `trim` and `join` (`audio_packets`,
  `audio_preroll_packets`, `audio_audible_packets` in `--json`), audio start
  drift `<= 25 ms`, and audio duration drift `<= 50 ms`. Raw `--out` spellings
  are validated before path normalization: trailing separators (`out.mp4/`,
  `out.mp4\` on Windows) and `.` / `..` leaves (`out.mp4/.`, `out.mp4/..`) are
  always refused, even with `--replace`, preserving any existing file's bytes.
  Existing files are refused without `--replace`; symlinks (including dangling),
  non-regular files, and any input file (including hard links) are always
  refused. Pass `--json` for a single JSON receipt on stdout (and structured
  JSON errors on stderr).
- **Resource limits for long recordings:** each stream—and each joined output
  stream—is capped at `2,000,000` packets (`code: "limit_exceeded"`, roughly
  9.2 h at 60 fps, 18.5 h at 30 fps, 23.1 h at 24 fps, or 11.8 h of 48 kHz
  AAC-LC with 1024-sample frames). For `join`, declared `nb_frames` totals for
  video and compressed audio are preflighted before running `-show_packets`, and
  actual aggregate video and kept audio packet counts (including PCM, whose
  container `nb_frames` counts samples rather than packets) are checked before
  staging or remuxing. Packet-header CSV is streamed line-by-line (never
  buffered whole) with a `128 MiB` per-stream byte cap, a `4 KiB` per-line cap,
  and an initial vector reservation capped at `65,536` entries; `ffprobe` is
  aborted immediately when a limit is hit. Metadata JSON and `ffmpeg`
  diagnostic capture are capped at `4 MiB`. Timeouts are `60 s` per `ffprobe`
  call and `10 min` per `ffmpeg` remux (`code: "timeout"`).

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
./scripts/bloodshot project validate edit.json --engine linear
./scripts/bloodshot project preview edit.json --engine linear
# Send JSON lines on stdin, e.g. {"at":47}, {"at":48}, {"at":47}
./scripts/bloodshot project render edit.json --engine linear --codec exr -o delivery --no-audio
./scripts/bloodshot project freeze edit.json -o frozen_takes
```

* Ordinary `project validate` checks the edit and local files offline. With
  `--engine linear`, validation also asks each distinct live session for
  `SessionInfo` once (5 s timeout), checks its ID, open file, scene, PID and
  producer generation for each media entry, and runs the native schedule check.
  It does not render or freeze frames. If you get `NOT_FOUND`, start the named
  session and check `BLOODSHOT_PLATE_RUNTIME_DIR`. For a mismatch, open the
  indicated file and scene in that session. Frozen EXR sequences need no session.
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

### Freeze only the pictures used by an edit

By default `freeze` seals the full declared source, including handles for later
trimming. To keep only the pictures the linear renderer selects for source `a`:

```sh
./scripts/bloodshot project freeze edit.json -o review --used-only --media a
```

`--used-only` plans only selected top-level live sources. It applies the
picture clock, scalar speed or ramp to each clip and skips disabled video
and zero opacity (including animated `transform.opacity` on the clip's local
clock). It keeps pictures covered by other layers. It combines repeated
pictures and skips sources with no pictures left.

Planning allows 100,000 timeline samples across the selection, counting
repeated clips and ramp durations. A speed-zero hold costs one sample, or
the number of opacity keys plus two endpoint checks for animated opacity.
Each source can use up to **950 distinct pictures**. This keeps one sorted,
cache-enabled `RenderSequence` request, generation check and sequence digest
per source. The cap budgets 4,096 bytes per path plus record overhead and
256 KiB for the digest and header within BKU1's 4 MiB reply limit. Larger
replies still fail protocol validation. Both planning limits are checked
before contacting any producer and apply only to `--used-only`.

Use a new or empty output directory. Bloodshot stages and validates all
takes privately before publishing them. A copy or validation failure leaves
the directory empty for retry.

For example, `frame_origin: 1`, `frames: 12`, `in: 4`, `duration: 3` seals
`frame_0005.exr` through `frame_0007.exr` with `available: [5,8]`. Import
`review/a/take.json` with `project import-take` to start a three-picture
project at `in: 0`. If cuts or retiming leave gaps, each continuous run gets
its own validated `review/a/from_<first>/take.json`. The JSON receipt lists
these under `takes.a.runs` with individual `take`, `available`, `frames` and
`manifest_sha256` fields; cache and render counts cover the source as a whole.
As with a full freeze, the bundles contain source pictures. The original
timeline, effects, and sound remain in `edit.json`.

The `BKU1` wire codec and IPC helpers live in `src/project/plate/plate_wire*.blood` and
`src/project/plate/plate_ipc.blood`.
