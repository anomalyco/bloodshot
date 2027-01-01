# Edit an HLG or PQ phone clip in SDR

```sh
./scripts/bloodshot project conform phone.mov --tonemap bt709 -o phone_sdr.mov
./scripts/bloodshot project init phone_sdr.mov --rate 30 -o cut.json
```

Use the new file alongside SDR sources. Choose the project rate for your edit:
conform preserves each presentation timestamp and the video end, including
variable cadence, so a fixed-rate project can repeat or skip pictures.
`--preserve-pts` is implicit; `--grid` is incompatible. Ordinary FFV1 conform
and the project renderer's refusal of HDR inputs are unchanged.

Requires FFmpeg with `zscale` (libzimg), `tonemap`, `sidedata`, `prores_ks`
and ffprobe. The input must declare BT.2020 primaries, BT.2020 non-constant
luminance matrix, full or limited range and HLG (`arib-std-b67`) or PQ
(`smpte2084`). These tags must describe the whole clip. The filter linearizes
to floating-point RGB with 100 nit nominal white, converts primaries to
BT.709, applies Hable with a fixed 1000 nit peak and desaturation disabled,
then encodes limited-range BT.709 with ordered dithering. Very bright and
out-of-gamut colors can clip. This is a fixed SDR interpretation; it ignores
mastering, content light levels, HDR10+, Dolby Vision and HDR Vivid adjustments
and needs a usable base layer. Conform removes these frame metadata types
before linearization and preserves display rotation. FFmpeg 6.1.1 accepts
numeric Dolby Vision and HDR Vivid types even though `ffmpeg -h filter=sidedata`
omits their names.

When ffprobe omits the ProRes stream range, conform requires every decoded
frame to report limited range (`tv`). It also checks every SDR output frame.
Other input codecs still require an explicit stream range.

* Local MOV/MP4, one progressive square-pixel video (4:2:0 8/10-bit or
  4:2:2 10-bit), even dimensions 16–4096, quarter-turn rotation. Auxiliary
  data tracks and chapters are dropped. At most one MOV-compatible audio
  stream on a sample clock up to 192 kHz, copied without re-encoding.
* Up to 512 MiB input, 300 seconds of video, 16,384 frames, 4 GiB output,
  180 seconds per subprocess. Requires a nonnegative video start, frame
  count, duration and exact shared MOV timescale. Complex edit lists,
  timestamp gaps in audio or incompatible display matrices may fail.
* The new ProRes 422 HQ MOV is staged beside the destination. Before
  publication conform checks decoded picture timestamps, duration, geometry,
  rotation, SDR tags and side data, audio timing and a decoded waveform hash.
  Existing files are never replaced. The JSON reports `source_transfer`,
  `pictures`, `time_base`, `duration_ns`, `rotation_ccw` and `audio_copied`.
