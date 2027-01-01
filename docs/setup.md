# Setup

Use the repository launcher, `./scripts/bloodshot`, to build and render films. The
[standalone CLI](#standalone-cli-macos-arm64-and-linux-x86_64) runs the viewer and manages its own updates.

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

For Bloodshot 0.1.x, [add your film](../skills/bloodshot/references/first-film.md) to
the checkout. A Git dependency on `src/` alone leaves out the local packages listed
in [workspace.blood](../workspace.blood). Blood looks for `pkg/abi` before it can
lock the dependency.

## What setup installs

`setup` runs [install-toolchain.sh](../scripts/install-toolchain.sh). It downloads the official
[Blood 0.0.30 release](https://github.com/anomalyco/blood/releases/tag/v0.0.30)
for `macos-arm64`, `linux-x86_64`, `linux-arm64` or `windows-x86_64` (plus the pinned `pkg/` source archive at
[scripts/BLOOD_SHA](../scripts/BLOOD_SHA)), checks both archives' SHA-256 before extraction
and caches them under `.toolchain/blood-0.0.30-<sha9>/`, where `<sha9>` is `$(cut -c1-9 scripts/BLOOD_SHA)`. The launcher finds `bin/blood` and `bin/std-store` there (on Windows, `bin/blood.exe` and `share/blood/std-store`, and `setup` then runs [windows-setup.ps1](../scripts/windows-setup.ps1) to stage native dependencies in `target\win`).
The installer uses `curl` over HTTPS and falls back to `gh` if needed. Private mirrors
can set `BLOODSHOT_TOOLCHAIN_REPO=owner/repo` and authenticate with `gh auth login` or `GH_TOKEN`.

- **Packages.** If `pkg/` is absent, setup copies the 19 workspace packages
  from the bundle. Native sources also include
  headers from `pkg/ui/`. Treat the copy as read-only. Setup checks existing packages
  for manifests and native headers, leaves them in place and rejects symlinks to package
  directories. If your copy is incomplete or from a different revision, move it aside
  and rerun setup. `setup --no-pkg` installs only the toolchain.
- **Open Image Denoise (macOS arm64).** After installing the toolchain, `setup` runs
  [install_oidn.blood](../tools/install_oidn.blood) to download and SHA-256-verify the official
  Metal-enabled [OIDN 2.5.1 release](https://github.com/RenderKit/oidn/releases/tag/v2.5.1)
  into `~/.local/opt/oidn-2.5.1` (symlinked at `~/.local/opt/oidn`), because Homebrew's
  `open-image-denoise` formula omits `libOpenImageDenoise_device_metal`. Skip it with
  `./scripts/bloodshot setup --no-oidn` or `BLOODSHOT_SKIP_OIDN=1`, override the parent
  directory with `BLOODSHOT_OIDN_PREFIX`, or point `BLOODSHOT_OIDN_LIB` at a specific dylib.
- **Overrides.** `BLOOD_BIN` and `BLOOD_STD_STORE` take precedence over automatic
  discovery. Keep the compiler and standard library together. See
  [linked worktrees](../AGENTS.md#worktrees-builds-and-renders) to reuse a local installation.
- **Upstream development.** `./scripts/bloodshot sync` replaces the packages and resets the
  stores from a matching Blood checkout (`../blood` or `BLOOD_REPO`) at the revision in
  [scripts/BLOOD_SHA](../scripts/BLOOD_SHA) (`v0.0.30`).

Compiled films, project tools, performance tools, and `./scripts/bloodshot check`
all run natively in Blood (plus minimal POSIX/bash glue).
See the [command guides](README.md) for additional dependencies.

## Linux (headless)

The `linux-x86_64` compiler requires x86-64-v3 (AVX2/BMI2) and glibc 2.27+.
Tested on Arch x86-64 with RADV and Mesa software Vulkan. Install the Vulkan
driver, Clang with C23 `#embed`, `glslc`, util-linux, FFmpeg with matching
development headers and zscale, Wayland/XCB and xkbcommon
development headers (on Debian/Ubuntu: `libwayland-dev`, `libxcb1-dev`,
`libxkbcommon-dev`), Fontconfig,
HarfBuzz, FreeType, FriBidi, ICU headers, GLU, cairo, libpng, and zlib.
Install Noto Sans, DejaVu Sans and Liberation Sans for the text fixtures.
The launcher uses `scripts/fonts-linux.conf` unless `FONTCONFIG_FILE` is set.
It also reads fonts from `$XDG_DATA_HOME/bloodshot/fonts`.

For Linux films built from source, the oldest verified FFmpeg version is
6.1.1 (Ubuntu 24.04 LTS). The optional `bloodshot frames` tool requires
FFmpeg 8+ (`libavfilter` 11+). Prebuilt Linux releases still target the
FFmpeg 8 shared library ABI.

Use FFmpeg 8.1+ for ProRes `alpha_mode` metadata tagging, premultiplied-alpha
detection, and `--transparent` WebM VP9 or ProRes 4444 export from premultiplied
frames. FFmpeg 6.1.1 lacks the `setparams=alpha_mode` and `scale=in_transfer`
options used to convert those frames to straight alpha.

The Wayland, XCB, and xkbcommon headers (`wayland-client.h`, `wayland-util.h`,
`xcb/xcb.h`, `xkbcommon/xkbcommon.h`, and `xkbcommon/xkbcommon-keysyms.h`) are
required even for headless stills and renders (`BLOODSHOT_TRACE=cpu` included):
`pkg/ui/linux/ui_linux.h` checks them with `__has_include` and otherwise
compiles a fail-closed `WindowShell` stub. `./scripts/bloodshot setup`,
`build` (and commands that build on demand, plus `golden`), `./scripts/view`,
and `scripts/package-cli.sh` probe those headers with ambient include-path
variables (`CPATH`, `C_INCLUDE_PATH`, `CPLUS_INCLUDE_PATH`,
`OBJC_INCLUDE_PATH`, `OBJCPLUS_INCLUDE_PATH`, and `CCC_OVERRIDE_OPTIONS`)
cleared (matching `blood build`), fail early when any are missing, and reject
any newly built binary that still links the headerless stub before replacing
the previous output. Bloodshot does not modify compiler-owned caches; because
Blood 0.0.23 does not invalidate cached `#b2-hdr4:` C depfile receipts when
headers are newly installed under system include roots (deleting
`~/.cache/blood/objs` alone does not clear them), if an earlier headerless
build cached the stub, rebuild with a fresh `0700` `BLOOD_CACHE_DIR` outside
the checkout and reuse it for subsequent builds:

```sh
cache="$(mktemp -d "${TMPDIR:-/tmp}/bloodshot-cache.XXXXXX")"
BLOOD_CACHE_DIR="$cache" ./scripts/bloodshot build <example>
```

If `BLOOD_DB` is set, it overrides `BLOOD_CACHE_DIR`; unset it
(`env -u BLOOD_DB BLOOD_CACHE_DIR="$cache" ...`) or point `BLOOD_DB` at a fresh
store directory.

Extract [wgpu-native v29.0.1.1](https://github.com/gfx-rs/wgpu-native/releases/tag/v29.0.1.1)
(`wgpu-linux-x86_64-release.zip`) so `include/webgpu/webgpu.h` and `lib/` sit
directly under `~/.local/opt/wgpu-29` (for example
`unzip wgpu-linux-x86_64-release.zip -d ~/.local/opt/wgpu-29`), or point
`WGPU_HOME` (or `WGPU_NATIVE_DIR`) at that directory. Because Blood 0.0.23
clears `CPATH` and `C_INCLUDE_PATH` when invoking the C compiler,
`./scripts/bloodshot`, `./scripts/view`, `./scripts/measure` and
`scripts/package-cli.sh` wrap `BLOOD_CC` via `target/wgpu-cc` to pass `-I` and
`-L` directly, preferring `libwgpu_native.a` for relocatable binaries (and
adding `-Wl,-rpath` only when only `libwgpu_native.so` is present).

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
* Under WSL2, set `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1` (or `true`) to
  let the headless `wgpu-native` compute tracer see non-conformant Vulkan
  adapters such as Mesa Dozen instead of only `llvmpipe`. It is off by default,
  and non-conformant drivers may have missing or broken features.
* For `Scene3D`, see [wgpu media and fallback](#wgpu-media-and-fallback)
  for Linux and Windows.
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

Windows support is experimental. Install Git for Windows, LLVM 19+ (with
`lld-link`, `llvm-ar`, `llvm-dlltool` and `compiler-rt`), Visual Studio C++
Build Tools (x64) and the Windows 10/11 SDK. Set `BLOOD_CC` to `clang.exe` if
LLVM lives outside `C:\Program Files\LLVM` or Visual Studio's bundled LLVM.
Custom stamps also require `glslc.exe` from the Vulkan SDK or shaderc. The host
uses `pkg/ui/win` for DirectWrite and D3D12, and wgpu-native v29 for WGSL
compute and post passes.

Run the one-command setup from the checkout in PowerShell (5.1 or 7):

```powershell
.\scripts\windows-setup.ps1
.\scripts\bloodshot.cmd verify copper_relay
.\scripts\bloodshot.cmd warmup
```

On Windows x64, `bloodshot.cmd`, `scripts/view`, `scripts/measure` and the
Windows CLI packager ask Clang about the current host on each invocation.
They keep Blood's `x86-64-v3` default when the CPU and OS support it and
use `BLOOD_CPU=generic` if any feature is missing or the probe fails. This
avoids `0xC000001D` on older CPUs without rebuilding the standard library.
Cached executables with a missing or different `.cpu` marker are rebuilt;
run `warmup` again before using `BLOODSHOT_PREBUILT_ONLY=1`.

An explicit `BLOOD_CPU` takes precedence. Set `$env:BLOOD_CPU = 'generic'`
in PowerShell (or `export BLOOD_CPU=generic` in Git Bash) for direct
`blood.exe` builds on older machines or to package a CLI for older hosts.

Or run `.\scripts\bloodshot.cmd setup` (or `./scripts/bloodshot setup` in Git
Bash), which installs `.toolchain/` via `install-toolchain.sh` and then chains
`windows-setup.ps1`. Setup never changes global tools, the registry or your user
`PATH`. It downloads and SHA-256-verifies:

- Official `blood-0.0.30-windows-x86_64.zip` (`bin\blood.exe` and
  `share\blood\std-store`),
- The pinned `pkg/` snapshot at [scripts/BLOOD_SHA](../scripts/BLOOD_SHA) (all 13
  top-level directories and 19 `package.blood` members, copied as real files
  with no junctions or symlinks),
- `wgpu-native` `v29.0.1.1` (MSVC x64 release),
- `FFmpeg-Builds` `8.1.3` shared development build, regenerating short-format
  COFF import libraries from `lib\*.def` with `llvm-dlltool` so `lld-link`
  honors `/DELAYLOAD:` (allowing pure tests and `--version`/`--help` to run with
  only `System32` on `PATH`), and
- `zlib` `1.3.2`, compiled statically from source with `clang` (`/MD`) and
  `llvm-ar` into `target\win\lib\zlib.lib`.

Options and overrides:

- `-FfmpegLicense gpl|lgpl` selects the pinned FFmpeg build. It defaults to
  `gpl` for local development and tests because software H.264/HEVC encoding
  uses `libx264`/`libx265`. Pass `-FfmpegLicense lgpl` for MIT-compatible DLL
  redistribution when packaging the CLI (paired with `--backend nvenc` or
  `--backend mf`).
- `-BloodSource`, `-StdStore`, `-Packages`, `-FfmpegRoot` and `-ZlibRoot`
  override individual downloads with local prefixes. `-Force` re-extracts and
  re-stages `target\win` and `pkg/`; `-NoPkg` leaves `pkg/` untouched;
  `-SkipVerify` skips the `deps_check.exe` and `DelayImport` check.
- **Checkout on exFAT:** point `BLOODSHOT_STAGE_ROOT` at a writable directory
  on NTFS. The wrappers create private build directories there and publish
  completed executables and `.cpu` markers under `target` on the checkout drive.
  By default ordinary builds stage under `target`. Relative stage paths are
  resolved from the checkout root, including for nested tools.

  ```powershell
  $env:BLOODSHOT_STAGE_ROOT = 'C:\Bloodshot Build\stage'
  $env:BLOOD_CACHE_DIR = 'C:\Bloodshot Build\cache'
  .\scripts\windows-setup.ps1
  .\scripts\bloodshot.cmd build copper_relay
  ```

  `BLOOD_CACHE_DIR` controls the compiler cache separately. If overriding it,
  use a native Windows path on NTFS outside the checkout. Set it in each
  session; setup does not save it. `BLOOD_DB` takes precedence over this cache.
  In Git Bash you can use `export BLOODSHOT_STAGE_ROOT='/c/Bloodshot Build/stage'`.
- Setup saves nonempty `BLOODSHOT_STAGE_ROOT` and `BLOOD_CPU` values as defaults
  in both generated environment files. A nonempty value in the calling shell
  wins. To clear saved defaults, unset them and rerun setup from a fresh shell.
  Leaving `BLOOD_CPU` unset keeps automatic CPU detection.
- If a build stops during publication, it may leave a `.publish.lock` directory
  beside the executable. Wait for other builds to finish and retry. Only after
  confirming no build is active, run the `rmdir` command printed by the wrapper
  in Git Bash to remove that exact empty directory. Never delete it recursively.

Setup writes `target\win\env.ps1` and `target\win\env.sh` (both set `BLOOD_CC`
and preserve caller-set `BLOOD_BIN` and `BLOOD_STD_STORE`). `bloodshot`,
`scripts/view` and `scripts/measure` load `target/win/env.sh` automatically; to
use the staged tools directly in Git Bash:

```bash
source target/win/env.sh
./scripts/bloodshot render copper_relay target/relay.mp4 --from f12 --to f15 --frame-hashes
```

- **GPU backend selection.** Set `BLOODSHOT_WGPU_BACKEND` to `auto` (default),
  `vulkan` or `d3d12`. `auto` prefers Vulkan so large WGSL and SPIR-V compute
  shaders avoid FXC, while choosing D3D12 when `dxcompiler.dll` is found (on
  an absolute `PATH` entry, beside the executable, or in the system directory)
  and D3D12 offers a higher-tier adapter. When D3D12 falls back to FXC as the
  only available backend, `Scene3D` falls back to CPU tracing under
  `BLOODSHOT_TRACE=auto` (and fails with a DXC diagnostic under
  `BLOODSHOT_TRACE=wgpu`). The same [wgpu media and fallback](#wgpu-media-and-fallback)
  rules apply on Windows and Linux.
  Set `BLOODSHOT_GPU_INFO=1` (any set value) to log the selected
  adapter and GPU diagnostics to stderr.
- **Video encoding.** `--backend ffmpeg` uses software encoding (`libx264` /
  `libx265`, requires the `gpl` FFmpeg build); `--backend nvenc` and
  `--backend mf` select FFmpeg's NVIDIA or Media Foundation encoders
  explicitly. They require a compatible driver and an FFmpeg build that exposes
  the selected encoder. The project equivalents are `h264_nvenc`, `hevc_nvenc`,
  `h264_mf` and `hevc_mf`.
- **Linear EXR.** Use `--engine linear --codec exr` for signed scene-linear
  sequences. This is the CPU reference path shared with Linux. The proof checks
  ZIP/HALF under a Unicode path, shuffled resident seeks, byte-exact
  preview/export and a shuttered title.
- **Readback and path length.** The UI hands off BGRA through CPU readback, so a
  shutter sample includes an upload. Keep the checkout path short on machines
  without system long-path support.
- **Current gaps.** `bloodshot frames` is unavailable on Windows (use
  `review`), and `bloodshot update` plus published `windows-x64` release
  downloads are not shipped yet.

## 3D path tracing on Linux and Windows

`BLOODSHOT_TRACE` selects the path tracer independently of the canvas and video encoder.

| Value | Behavior |
| --- | --- |
| `auto` (default) | Try direct Vulkan on an integrated or discrete GPU, then hardware wgpu, then CPU. A CPU fallback prints one warning per process. |
| `vulkan` | Require direct Vulkan ray queries. Allow a software ICD such as lavapipe. Report an error if the driver or scene is unsupported. |
| `wgpu` | Require the existing wgpu compute tracer, including software adapters. |
| `cpu` | Use the CPU reference tracer. |

Direct tracing loads `libvulkan.so.1` or the system `vulkan-1.dll` at runtime.
The device needs Vulkan 1.2, a compute queue, and `VK_KHR_acceleration_structure`,
`VK_KHR_ray_query`, `VK_KHR_buffer_device_address` and `VK_KHR_deferred_host_operations`.
It also needs eight storage buffers per stage, filterable RGBA32F and enough
storage range for the frame (96 bytes per pixel), geometry and lighting tables.
For example, the 1080p frame alone needs a storage buffer of about 190 MiB.
Set `BLOODSHOT_GPU_INFO=1` to see the adapter, fallback reason, cache status,
dispatch count and number of mesh acceleration structures rebuilt.

The direct path handles static triangle meshes, changing instance transforms
between frames, visibility and reflection sets, vertex paint, GGX, metal,
clearcoat, diffuse transmission, smooth dielectric glass, thin walls and
emission. It supports filtered material maps, area lights, spherical or
point sources, spotlights, directional disks, HDR environments, depth of
field, analytic height fog, contact shadows, spatial denoising and
`BLOODSHOT_AOV_DIR`. Each rendering thread retains mesh acceleration structures
and rebuilds the instance hierarchy per frame. The compute shader samples
lights by power and area and combines light and material samples using
multiple importance sampling. Shader execution reordering stays off.

Each submission traces at most eight samples per pixel for a horizontal
slice. Slice height shrinks as resolution or bounce count rises. Up to eight
submissions can be in flight. The tracer reads back the completed frame and
its guides together. These bounds reduce watchdog risk on Windows; the
execution time of a batch still depends on the GPU and scene.

`auto` hands unsupported scenes to wgpu. Examples include deforming meshes,
temporal history, reservoir reuse, probe grids, photons, plumes, grooms,
`SphereCloud3D` and active `Medium3D`. Direct Vulkan supports `Scene3D.star`
and `Material3D.fiber` on explicit tube and ribbon meshes. It supports
`triplanar_scale`, `specular_aa`, `dielectric_priority` and `matte_group`,
but hands off material masks, `Material3D.weather` and `Material3D.weave`
under `auto`. Alpha cutouts and holdouts run on direct Vulkan, wgpu and CPU.
Ordinary instances use linear red coverage: a positive cutoff keeps values
at or above the cutoff; zero samples fractional coverage.

The driver pipeline cache lives in `${XDG_CACHE_HOME:-$HOME/.cache}/bloodshot/vk-pso/`
or `%LOCALAPPDATA%\bloodshot\vk-pso\`. Device, driver, cache UUID and shader
bytes identify the entry. The tracer ignores corrupt entries and continues
if it cannot write a cache.
Set `BLOODSHOT_NO_CACHE=1` to disable disk reads and writes.

The build uses checked-in SPIR-V and needs no Vulkan SDK. After changing
[the GLSL](../src/linux/trace/vk/shaders/path.comp), run
`blood run tools/build_vk_spv.blood` with glslangValidator 15.1.0 and SPIRV-Tools.
To exercise the driver from a POSIX shell:

```sh
BLOODSHOT_TRACE=vulkan BLOOD_NO_VERDICT_CACHE=1 ./scripts/bloodshot test --only src/host/tests/pathtrace_vulkan_tests.blood
```

### wgpu media and fallback

On Linux and Windows, wgpu supports `Weave` sheer porosity, active mesh
`Medium3D` volumes and analytic `SphereCloud3D` surfaces. Check these
diagnostics when a visible object carries `medium_id`:

* `Scene3D SphereCloud3D medium_id is unsupported on wgpu`: the CPU tracer
  also ignores the sphere's medium. Use a mesh for volumetric effects.
* `Scene3D MatExt is unsupported on wgpu`: check for a mesh carrying
  `medium_id` when no medium table is attached. This can
  happen with clear refractive glass whose only volume has zero density.
  Omit the inactive medium to keep the glass on wgpu.

In both cases `BLOODSHOT_TRACE=auto` (the default) falls back to CPU.
Forcing `BLOODSHOT_TRACE=wgpu` reports an error. Set `BLOODSHOT_GPU_INFO=1`
to check which backend ran.

### Inspect one Linux wgpu pixel across sample batches

With denoising off and `BLOODSHOT_GPU_INFO=1`, set `BLOODSHOT_WGPU_BATCH_PIXEL=X,Y`
to a zero-based frame coordinate. Unset, malformed and out-of-frame coordinates
produce no batch pixel logs or extra transfers. For #1326, run on the affected
adapter with default driver settings:

```sh
BLOODSHOT_GPU_INFO=1 BLOODSHOT_WGPU_BATCH_PIXEL=9,3 BLOOD_TEST_TIMEOUT_MS=120000 \
  ./scripts/bloodshot test --engine native --show-output \
  bloodshot.sph_sss_wgpu_fractional_metallic_matches_cpu
```

Report the `trace: wgpu batch pixel` lines, adapter, variant, batch summary
and any non-finite diagnostics. `batch=[first,end)` gives zero-based dispatch
bounds. `budget` is the dispatch sample ceiling; `samples` is the pixel's
assigned count, which can exceed the work completed so far. `sum` shows
cumulative RGB and the fourth accumulator, with unpacked second-hit and guide
counts. `normalized` uses the final shader output (exposed RGB and, for this
fixture, variance). A zero final `w` does not establish finite RGB.

The probe reuses the final readback. Each earlier batch in the selected strip
adds one synchronous 96-byte read after the dispatch drains, outside the
pacer's measured interval. This can still change timing, adaptive batch
boundaries and reproducibility. The shader variant and sample budget stay
unchanged. A single-batch run shows only the normalized result.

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

# Windows uses source builds (published windows-x64 release downloads are not available yet)
```

`BLOODSHOT_INSTALL_CHANNEL=dev` selects the dev channel; `BLOODSHOT_INSTALL_DIR` overrides
`~/.local/bin`. To build either binary locally, run the packaging script on that platform
(it installs the toolchain first):

```sh
bash scripts/package-cli.sh --target macos-arm64 --version 0.0.0-local --channel dev --out target/bloodshot
# or --target linux-x64 on Linux
./target/bloodshot --version
./target/bloodshot

# On Windows x64 (Git Bash), package a local .zip with bloodshot.exe and runtime DLLs
# (run scripts/windows-setup.ps1 -FfmpegLicense lgpl first for MIT-compatible redistribution):
bash scripts/package-cli.sh --target windows-x64 --version 0.0.0-local --channel dev --out target/bloodshot-0.0.0-local-windows-x64.zip
```

* `bloodshot --version` prints the stamped CLI version.
* `bloodshot` or `bloodshot view` (optionally passing `--open PATH`, `--compare A B`,
  `--playlist FILE`, `--size WxH`, `--headless`) launches the native desktop viewer from a
  trusted directory.
* `bloodshot update --check` checks the release manifest over HTTPS. `bloodshot update`
  verifies the archive SHA-256 and, on macOS, the code signature or, on Linux, the ed25519
  release signature, in a private temporary directory, then atomically replaces the
  executable. It refuses package-manager-managed prefixes.
