# Setup

Use the repository launcher, `./scripts/bloodshot`, to build and render films. The
[standalone CLI](#standalone-cli-macos-arm64) runs the viewer and manages its own updates.

## Install from source

For Linux and Windows, start with the [Linux dependencies](#linux-headless) or
[PowerShell instructions](#windows-x64-headless). On macOS 15+ with Apple Silicon,
install Xcode Command Line Tools with C23 `#embed` support, then run:

```sh
./scripts/bloodshot setup
./scripts/bloodshot verify copper_relay
```

Expect `CLEAN` across 150 frames. The first `verify` compiles the film.
[Render a movie, open the preview or export a still](films.md#build-and-render).

For Bloodshot 0.1.0, [add your film](../skills/bloodshot/references/first-film.md) to
the checkout. A Git dependency on `src/` alone leaves out the local packages listed
in [workspace.blood](../workspace.blood). Blood looks for `pkg/abi` before it can
lock the dependency.

## What setup installs

`setup` runs [install-toolchain.sh](../scripts/install-toolchain.sh). It downloads the official
[Blood 0.0.23 release](https://github.com/anomalyco/blood/releases/tag/v0.0.23)
for `macos-arm64`, `linux-x86_64` or `linux-arm64` (plus the pinned `pkg/` source archive at
[scripts/BLOOD_SHA](../scripts/BLOOD_SHA)), checks the compiler archive's SHA-256 before extraction
and caches it under `.toolchain/blood-0.0.23-<sha9>/`, where `<sha9>` is `$(cut -c1-9 scripts/BLOOD_SHA)`. The launcher finds `bin/blood` and `bin/std-store` there.
The installer uses `curl` over HTTPS and falls back to `gh` if needed. Private mirrors
can set `BLOODSHOT_TOOLCHAIN_REPO=owner/repo` and authenticate with `gh auth login` or `GH_TOKEN`.

- **Packages.** If `pkg/` is absent, setup copies the 15 workspace packages
  from the bundle. Native sources also include
  headers from `pkg/ui/`. Treat the copy as read-only. Setup checks existing packages
  for manifests and native headers, leaves them in place and rejects symlinks to package
  directories. If your copy is incomplete or from a different revision, move it aside
  and rerun setup. `setup --no-pkg` installs only the toolchain.
- **Overrides.** `BLOOD_BIN` and `BLOOD_STD_STORE` take precedence over automatic
  discovery. Keep the compiler and standard library together. See
  [linked worktrees](../AGENTS.md#worktrees-builds-and-renders) to reuse a local installation.
- **Upstream development.** `./scripts/bloodshot sync` replaces the packages and resets the
  stores from a matching Blood checkout (`../blood` or `BLOOD_REPO`) at the revision in
  [scripts/BLOOD_SHA](../scripts/BLOOD_SHA) (`v0.0.23`).

Compiled films, project tools, performance tools, and `./scripts/bloodshot check`
all run natively in Blood (plus minimal POSIX/bash glue).
Install rsync for `sync`. See the [command guides](README.md) for additional dependencies.

## Linux (headless)

The `linux-x86_64` compiler requires x86-64-v3 (AVX2/BMI2) and glibc 2.27+.
Tested on Arch x86-64 with RADV and Mesa software Vulkan. Install the Vulkan
driver, Clang with C23 `#embed`, `glslc`, rsync, util-linux, FFmpeg
8.1+ with development headers and zscale, Wayland/XCB, xkbcommon, Fontconfig,
HarfBuzz, FreeType, FriBidi, ICU headers, GLU, cairo, libpng, libexif, and zlib.
Install Noto Sans, DejaVu Sans and Liberation Sans for the text fixtures.
The launcher uses `scripts/fonts-linux.conf` unless `FONTCONFIG_FILE` is set.
It also reads fonts from `$XDG_DATA_HOME/bloodshot/fonts`.

Extract [wgpu-native v29.0.1.1](https://github.com/gfx-rs/wgpu-native/releases/tag/v29.0.1.1)
under `~/.local/opt/wgpu-29` or point `WGPU_HOME` at its `include/` and `lib/`
parent directory. The wrapper prefers the archive for relocatable binaries.

```sh
./scripts/bloodshot setup
./scripts/bloodshot verify copper_relay
./scripts/bloodshot frame copper_relay f90 target/frame.png
./scripts/bloodshot render copper_relay target/relay.mp4 --backend vaapi
./scripts/bloodshot render copper_relay target/relay.mp4 --backend nvenc
./scripts/bloodshot project init target/relay.mp4 -o target/edit.json --rate 60 --size 1920x1080
./scripts/bloodshot project render target/edit.json --engine vulkan --codec h264_vaapi -o target/cut.mp4
./scripts/bloodshot project render target/edit.json --engine vulkan --codec h264_nvenc -o target/cut-nvenc.mp4
blood run tools/linux_proof.blood
./scripts/bloodshot check
```

* VAAPI uses `/dev/dri/renderD128` through FFmpeg (AMD/Intel); `--backend nvenc`
  (and project codecs `h264_nvenc` / `hevc_nvenc`) uses NVIDIA NVENC through
  FFmpeg when a compatible NVIDIA driver and NVENC-enabled FFmpeg are present.
  Omit the hardware flags for software encoding. The final frame crosses CPU
  memory on both paths.
* The Vulkan canvas draws text, images, video, triangles, particles and puppet
  meshes, transforms and blends layers, and applies a lens and a linear-light
  shutter. Some effects and grades still use CPU passes. The custom stamp path
  translates the project's rectangular kernel subset to GLSL for `glslc`;
  it doesn't compile arbitrary Metal programs.
* `project preview` serves BGRA, PNG and JPEG over JSONL, and with
  `--engine metal` (macOS only) short silent pieces of video:
  `{"at":120,"frames":30,"out":"piece.mp4"}` writes fragmented 10-bit HEVC that
  starts on a keyframe. Pieces can be made in any order; a web page appends them
  to one `<video>` with `timestampOffset` set to `at / fps`. `--engine linear`
  handles signed HALF EXR stills and sequences with matching progressive,
  unrotated, constant-rate Rec.709 10-bit HEVC 4:2:0 MOV/MP4. This is a CPU
  reference path; backwards seeks decode again from the start.
* Known gaps include nested compositions, mesh surface tracks, adjustment and
  matte layers, LUTs, pinned project fonts, linear optical glow and the full
  SF Symbols catalog. See [unsupported features](../src/linux/unsupported.c).
  The Linux tests cover output on this backend. The GPU timing target applies to macOS.

## Windows x64 (headless)

Windows support is experimental. There is no Windows toolchain bundle.
Use Git for Windows, LLVM 19+ with compiler-rt and lld, Visual Studio C++ Build
Tools and the Windows SDK. Supply a compatible x64 Blood 0.0.23 compiler, its sealed
standard-library store and synced 15-package `pkg/` snapshot. The host uses
`pkg/ui/win` for DirectWrite and D3D12 and wgpu-native v29 for WGSL post passes.

Example from the checkout in PowerShell (replace the prefixes with yours):

```powershell
.\scripts\windows-setup.ps1 -BloodSource C:\tools\blood.exe `
  -StdStore C:\tools\std-store -Packages C:\tools\bloodshot-pkg `
  -FfmpegRoot C:\deps\ffmpeg -ZlibRoot C:\deps\zlib
.\scripts\bloodshot.cmd warmup
.\scripts\bloodshot.cmd check
```

`-Packages` is only needed if the read-only packages are absent. Match the compiler and
packages to the pinned Blood `0.0.23` toolchain snapshot (`scripts/BLOOD_SHA`).
Use an MSVC zlib prefix with `include`
and `lib`, and shared FFmpeg 8.1 with headers, import libraries, DLLs,
`ffmpeg.exe` and `ffprobe.exe`. Include any extra codec DLLs on PATH. Custom
stamps require `glslc.exe` from shaderc or the Vulkan SDK. The script downloads
wgpu-native and stages the tools under `target\win`. Run Git Bash commands from
the checkout; `bloodshot` loads that environment automatically.

```bash
source target/win/env.sh
./scripts/bloodshot render copper_relay target/relay.mp4 --from f12 --to f15 --frame-hashes
```

- `--backend ffmpeg` uses software encoding; `--backend nvenc` and `--backend mf`
  select FFmpeg's NVIDIA or Media Foundation encoders explicitly. They require a
  compatible driver and an FFmpeg build that exposes the selected encoder.
  The project equivalents are `h264_nvenc`, `hevc_nvenc`, `h264_mf` and `hevc_mf`.
- Use `--engine linear --codec exr` for signed scene-linear sequences. This is the
  CPU reference path shared with Linux. The proof checks ZIP/HALF under a Unicode
  path, shuffled resident seeks, byte-exact preview/export and a shuttered title.
- The UI hands off BGRA through CPU readback, so a shutter sample includes an
  upload. The current upstream Windows UI clears headless targets to opaque dark
  gray, which affects transparency and layer compositing.
  Keep the checkout path short on machines without system long-path support.

## Standalone CLI (macOS arm64 and Linux x86_64)

The signed, notarized macOS build and the ed25519-signed Linux build ship from
[Anomaly Releases](https://anoma.ly/release/bloodshot/cli/stable.json). The
[dev manifest](https://anoma.ly/release/bloodshot/cli/dev.json) lists the current dev build.

```sh
# macOS arm64 or Linux x86_64, direct install with an install.json receipt
curl -fsSL https://anoma.ly/release/bloodshot/cli/stable/install | sh

# Homebrew (macOS and Linux)
brew install anomalyco/tap/bloodshot

# Arch Linux
yay -S bloodshot-bin

# Windows uses source builds
```

`BLOODSHOT_INSTALL_CHANNEL=dev` selects the dev channel; `BLOODSHOT_INSTALL_DIR` overrides
`~/.local/bin`. To build either binary locally, run the packaging script on that platform
(it installs the toolchain first):

```sh
bash scripts/package-cli.sh --target macos-arm64 --version 0.0.0-local --channel dev --out target/bloodshot
# or --target linux-x64 on Linux
./target/bloodshot --version
./target/bloodshot
```

* `bloodshot --version` prints the stamped CLI version.
* `bloodshot` or `bloodshot view` (optionally passing `--open PATH`, `--compare A B`,
  `--playlist FILE`, `--size WxH`, `--headless`) launches the native desktop viewer from a
  trusted directory.
* `bloodshot update --check` checks the release manifest over HTTPS. `bloodshot update`
  verifies the archive SHA-256 and, on macOS, the code signature or, on Linux, the ed25519
  release signature, in a private temporary directory, then atomically replaces the
  executable. It refuses package-manager-managed prefixes.
