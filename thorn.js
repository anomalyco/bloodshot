// Builds the standalone Bloodshot CLI from source.
//
// Uses the pinned official Blood 0.0.23 compiler and std-store from
// anomalyco/blood GitHub Releases plus the matching pkg/ source snapshot.
const version = thorn.version ?? "0.1.0"
const mac = thorn.platform === "darwin-arm64"
if (!mac && thorn.platform !== "linux-amd64") throw new Error("bloodshot supports linux-amd64 and darwin-arm64")

const sysrootRelease = "https://github.com/anomalyco/bloodshot/releases/download/toolchain-0.0.16-6c2d55e2c"
const sourceRelease = `https://github.com/anomalyco/bloodshot/releases/download/v${version}`
const bloodVer = "0.0.23"
const bloodSha = "f3fc22cb0beab5bef698feaf274a7d472deb61af"
const toolchainUrl = `https://github.com/anomalyco/blood/releases/download/v${bloodVer}/blood-${bloodVer}-${mac ? "macos-arm64" : "linux-x86_64"}.tar.gz`
const toolchainSha = mac
  ? "f211878a859e2c230a952092a10b07979783afc18d68ab321f4ea927c3e34355"
  : "22bc7b4896607dfc0d69dab91db54416b94367b81646e77d12054f682866ec9a"

const toolchain = thorn.build({
  name: "bloodshot-toolchain",
  version: bloodVer,
  source: { url: toolchainUrl, sha256: toolchainSha, strip: 0 },
  script: `
    mkdir -p "$out/bin"
    cp -a blood std-store "$out/bin/"
    chmod +x "$out/bin/blood"
    chmod -R u+w "$out"
  `,
})

const bloodPkg = thorn.build({
  name: "bloodshot-pkg",
  version: bloodVer,
  source: {
    url: `https://github.com/anomalyco/blood/archive/${bloodSha}.tar.gz`,
    sha256: "c60354962c04f70e8a442c07977edf244d5383e2d626469df023f9e4fc55b4f9",
    strip: 1,
  },
  script: String.raw`
    set -e
    mkdir -p "$out/pkg"
    for d in abi ui audio color timeline noise math materials motion; do
      cp -a "pkg/$d" "$out/pkg/$d"
    done
    find "$out/pkg" -type d -name tests -prune -exec rm -rf {} +
    find "$out/pkg" -type f -name '*_tests.blood' -delete
    rm -rf "$out/pkg/abi/export_tests" "$out/pkg/math/tex" \
      "$out/pkg/ui/android" "$out/pkg/ui/app" "$out/pkg/ui/desktop" "$out/pkg/ui/examples" \
      "$out/pkg/ui/inbox" "$out/pkg/ui/ios" "$out/pkg/ui/terminal" "$out/pkg/ui/web"
    for m in $(find "$out/pkg" -name package.blood | sort); do
      awk '
        {
          t = $0; sub(/^[[:space:]]+/, "", t)
          if (index(t, "Batch { name: \"tests\"") == 1) next
          if (index(t, "test_deps:") == 1) next
          line = $0
          gsub(/"[^"]*_tests\.blood",?[[:space:]]*/, "", line)
          gsub(/,[[:space:]]*\]/, "]", line)
          gsub(/,[[:space:]]*exclude:[[:space:]]*\[[[:space:]]*\]/, "", line)
          print line
        }
      ' "$m" > "$m.tmp"
      mv -f "$m.tmp" "$m"
    done
    chmod -R u+w "$out"
  `,
})

// Linux needs Clang, libc and the third-party development headers in the build
// sysroot. The sysroot tarball carries those bootstrap tools; runtime libraries
// (font stack, Cairo, GLU, ...) come from the host, as upstream documents for
// Linux. Only libwgpu_native and FFmpeg are packaged because they are not
// system libraries. Drop the tarball's FFmpeg headers so the imported ffmpeg
// sysroot provides matching headers and libraries.
const linuxSysrootUrl = `${sysrootRelease}/bloodshot-linux-sysroot-6c2d55e2c.tar.gz`
const linuxSysrootSha = "7a39735f655d0ab10c04f621b8da4a4f36acee39106c6952894fd091037431d4"
const linuxSysroot = mac ? null : thorn.build({
  name: "bloodshot-linux-sysroot",
  version: "0.0.16",
  source: { url: linuxSysrootUrl, sha256: linuxSysrootSha, strip: 0 },
  sysroot: true,
  script: `
    mkdir -p "$out"
    cp -a tool/. "$out/"
    rm -rf "$out"/include/libav* "$out"/include/libsw*
    chmod -R u+w "$out"
  `,
})
const wgpu = mac ? null : thorn.build({
  name: "bloodshot-wgpu-runtime",
  version: "0.0.16",
  source: { url: linuxSysrootUrl, sha256: linuxSysrootSha, strip: 0 },
  script: `
    mkdir -p "$out"
    cp -a runtime/lib "$out/"
    chmod -R u+w "$out"
  `,
})
// Bloodshot's C bindings use the FFmpeg 8 API and SONAMEs
// (libavcodec.so.62, libavformat.so.62, libavutil.so.60, libswscale.so.9).
const ffmpeg = mac ? null : thorn.import("ffmpeg@8")

const source = thorn.version
  ? {
      url: `${sourceRelease}/bloodshot-source-${version}.tar.gz`,
      checksums: `${sourceRelease}/bloodshot-source-${version}.tar.gz.sha256`,
    }
  : "."

const linuxSetup = mac ? "" : `
    mkdir -p stublib
    for spec in 'GLU libGLU.so.1' 'fribidi libfribidi.so.0' 'exif libexif.so.12' 'cairo libcairo.so.2' 'z libz.so.1' 'png libpng16.so.16' 'harfbuzz libharfbuzz.so.0' 'fontconfig libfontconfig.so.1' 'freetype libfreetype.so.6' 'wgpu_native libwgpu_native.so'; do
      set -- $spec
      clang -x c /dev/null -shared -Wl,-soname,"$2" -o "stublib/lib$1.so"
    done
    cat > ccwrap <<'WRAP'
#!/bin/sh
case " $* " in
  *" -c "*) exec clang -I"$deps/include" "$@" ;;
  *) exec clang "$@" -L"$PWD/stublib" -L"$deps/lib" -Wl,--unresolved-symbols=ignore-all ;;
esac
WRAP
    chmod +x ccwrap
    export BLOOD_CC="$PWD/ccwrap"
`

export default thorn.build({
  name: "bloodshot",
  version,
  source,
  tools: mac ? [toolchain, bloodPkg] : [toolchain, bloodPkg, linuxSysroot],
  requires: mac ? [] : [wgpu, ffmpeg],
  env: { TC: toolchain.path(), PKG: bloodPkg.path() },
  script: `
    set -e
    mkdir -p .blood pkg "$out/bin"
    cp -a "$PKG/pkg/." pkg/
    chmod -R u+w pkg
    cp -a "$TC/bin/std-store" .blood/std-store
    # Blood 0.0.23+ requires BLOOD_CACHE_DIR outside the checkout and mode go-w.
    BLOOD_CACHE_DIR="$(mktemp -d "\${TMPDIR:-/tmp}/bloodshot-thorn-cache.XXXXXX")"
    trap 'rm -rf "$BLOOD_CACHE_DIR"' EXIT
    export BLOOD_CACHE_DIR
    export BLOOD_STD_STORE="$PWD/.blood/std-store"
    export BLOOD_JOBS="$THORN_CORES" BLOOD_OBJ_CACHE=0
    ${linuxSetup}
    sed 's/BLOODSHOT_VERSION: str = "0.0.0-local"/BLOODSHOT_VERSION: str = "${version}"/; s/BLOODSHOT_CHANNEL: str = "dev"/BLOODSHOT_CHANNEL: str = "stable"/' src/cli/bloodshot.blood > src/cli/bloodshot.blood.tmp
    mv src/cli/bloodshot.blood.tmp src/cli/bloodshot.blood
    "$TC/bin/blood" load .
    "$TC/bin/blood" build bloodshot.cli.main -o "$out/bin/bloodshot" --frozen
    test -x "$out/bin/bloodshot"
    chmod -R u+w . 2>/dev/null || true
  `,
})
