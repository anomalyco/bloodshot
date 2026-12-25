# Setup

Install the [standalone CLI](#standalone-cli-macos-arm64-and-linux-x86_64) to run built-in
demos, inspect media, open the viewer, and scaffold or build standalone film projects.
Use the repository launcher, `./scripts/bloodshot`, when working inside a Bloodshot
checkout.

## Standalone film projects

You do not need a Bloodshot checkout to write a film. Bloodshot is a standard root
`blood pkg` library ([package.blood](../package.blood), no `.Net` capability).

1. Install `bloodshot` (see [Standalone CLI](#standalone-cli-macos-arm64-and-linux-x86_64))
   and try `bloodshot demo` (no compiler required).
2. Install [Blood `0.0.23`](https://github.com/anomalyco/blood) to compile `.blood` films:

   ```sh
   curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh && sh install.sh
   export PATH="$HOME/.blood/bin:$PATH"
   ```

3. Check your environment and scaffold a project:

   ```sh
   bloodshot doctor
   bloodshot new cup && cd cup && bloodshot still --at f57
   ```

`bloodshot new` works offline and writes `package.blood`, `main.blood`, `.gitignore`,
`AGENTS.md`, and `assets/`. Pass `--example celadon` (default), `copper_relay`, or
`blank`, and optionally `--tag`, `--branch`, `--rev`, or `--repo`. To wrap an existing
file instead, run `bloodshot init [file.blood]` (for example after
`bloodshot demo celadon --source > main.blood`).

`bloodshot build`, `still`, `render`, `verify`, and `dev` locate `blood` via `BLOOD_BIN`,
`PATH`, then `~/.blood/bin/blood`, run `blood pkg lock` automatically when `package.lock`
is absent, and invoke plain `blood build <entry> -o target/<name>`. You can also run
`blood build` and `blood run` directly.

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

The repository [workspace.blood](../workspace.blood) groups the root library (`.`), the
standalone CLI (`cli`), the example films (`examples`), and repo tools (`tools`). See the
[first-film guide](../skills/bloodshot/references/first-film.md) for authoring details.

## What setup installs

`setup` runs [ci-install-blood.sh](../scripts/ci-install-blood.sh). It downloads the official
[Blood 0.0.23 release](https://github.com/anomalyco/blood/releases/tag/v0.0.23)
for `macos-arm64`, `linux-x86_64` or `linux-arm64`, checks the compiler archive's SHA-256
before extraction, and caches it under `.toolchain/blood-0.0.23/`. The launcher finds
`bin/blood` and `bin/std-store` there. The installer uses `curl` over HTTPS and falls back
to `gh` if needed. Private mirrors can set `BLOODSHOT_TOOLCHAIN_REPO=owner/repo` and
authenticate with `gh auth login` or `GH_TOKEN`.

- **Packages.** First-party Blood dependencies use `source: .Blood` and are pinned in
  [package.lock](../package.lock). `setup` runs `blood pkg fetch` to populate the package
  cache (`BLOOD_PKG_CACHE`, default `~/.cache/blood/v1/pkgs`); pass `setup --no-fetch` to
  install only the compiler. Native C/Obj-C sources include the vendored `ui` headers in
  `src/vendor/ui/`, which `./scripts/bloodshot static` checks byte-for-byte against the
  locked `ui` package.
- **Overrides.** `BLOOD_BIN` and `BLOOD_STD_STORE` take precedence over automatic
  discovery. Keep the compiler and standard library together. Set `BLOOD_CACHE_DIR` (mode
  `0700`, outside the checkout) to relocate Blood's workspace cache.

Compiled films, project tools, performance tools, and `./scripts/bloodshot check`
all run natively in Blood (plus minimal POSIX/bash glue).
See the [command guides](README.md) for additional dependencies.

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
./scripts/bloodshot project init target/relay.mp4 -o target/edit.json --rate 60 --size 1920x1080
./scripts/bloodshot project render target/edit.json --engine vulkan --codec h264_vaapi -o target/cut.mp4
blood run tools/linux_proof.blood
./scripts/bloodshot check
```

* VAAPI uses `/dev/dri/renderD128` through FFmpeg. Omit the hardware flags
  for software encoding. The final frame crosses CPU memory on both paths.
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
Tools and the Windows SDK. Supply a compatible x64 Blood 0.0.23 compiler and its sealed
standard-library store; first-party dependencies are pinned in [package.lock](../package.lock)
and fetched with `blood pkg fetch`. The host uses Blood's `ui` package (with vendored
headers under `src/vendor/ui/win/`) for DirectWrite and D3D12 and wgpu-native v29 for WGSL
post passes.

Example from the checkout in PowerShell (replace the prefixes with yours):

```powershell
.\scripts\windows-setup.ps1 -BloodSource C:\tools\blood.exe `
  -StdStore C:\tools\std-store `
  -FfmpegRoot C:\deps\ffmpeg -ZlibRoot C:\deps\zlib
.\scripts\bloodshot.cmd warmup
.\scripts\bloodshot.cmd check
```

Match the compiler and standard library to the pinned Blood `0.0.23` release in
[workspace.blood](../workspace.blood).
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

* `bloodshot --version` prints the stamped CLI version; `bloodshot doctor` checks `blood`,
  `ffmpeg`, and the current directory's `package.blood` and `package.lock`.
* `bloodshot demo [celadon | copper_relay]` renders a built-in procedural film without a
  compiler; add `--source` to print its standalone editable `.blood` source.
* `bloodshot new`, `init`, `build`, `still`, `render`, `verify`, and `dev` manage
  standalone film projects (see [Standalone film projects](#standalone-film-projects)).
* `bloodshot` or `bloodshot view` (optionally passing `--open PATH`, `--compare A B`,
  `--playlist FILE`, `--size WxH`, `--headless`) launches the native desktop viewer from a
  trusted directory.
* `bloodshot update --check` checks the release manifest over HTTPS. `bloodshot update`
  verifies the archive SHA-256 and, on macOS, the code signature or, on Linux, the ed25519
  release signature, in a private temporary directory, then atomically replaces the
  executable. It refuses package-manager-managed prefixes.
