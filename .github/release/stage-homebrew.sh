#!/usr/bin/env bash
# stage-homebrew.sh <version> <out-dir>: renders bloodshot.rb for
# anomalyco/homebrew-tap from the published stable manifest. No secrets.
# shellcheck source=.github/release/lib.sh
. "$(dirname "$0")/lib.sh"

version=${1:?Usage: $0 <version> <out-dir>}
out=${2:?Usage: $0 <version> <out-dir>}
mac_sha=${EXPECTED_MACOS_SHA:?Set EXPECTED_MACOS_SHA to the signed macOS tarball SHA-256}
linux_sha=${EXPECTED_LINUX_SHA:?Set EXPECTED_LINUX_SHA to the signed Linux tarball SHA-256}
require_version "$version"
require_sha256 EXPECTED_MACOS_SHA "$mac_sha"
require_sha256 EXPECTED_LINUX_SHA "$linux_sha"
release=${RELEASE:-https://anoma.ly/release}
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
manifest="$temporary/manifest.json"
curl -fsS --retry 3 --max-time 60 "$release/bloodshot/cli/stable.json" -o "$manifest"
jq -e --arg v "$version" '.release.version == $v' "$manifest" >/dev/null || {
  got=$(jq -r '.release.version // empty' "$manifest")
  die "Stable manifest serves ${got:-unknown}, not $version."
}
verify_manifest_target "$manifest" "$version" macos-arm64 "$mac_sha"
verify_manifest_target "$manifest" "$version" linux-x64 "$linux_sha"
mac_url="https://anoma.ly/release/bloodshot/files/${mac_sha}/bloodshot-${version}-macos-arm64.tar.gz"
linux_url="https://anoma.ly/release/bloodshot/files/${linux_sha}/bloodshot-${version}-linux-x64.tar.gz"

mkdir -p "$out"
cat > "$out/bloodshot.rb" <<EOF
class Bloodshot < Formula
  desc "Code-first GPU motion graphics and film studio"
  homepage "https://github.com/anomalyco/bloodshot"
  version "$version"
  license "MIT"

  on_macos do
    depends_on arch: :arm64

    on_arm do
      url "$mac_url"
      sha256 "$mac_sha"
    end
    # Intel Macs are refused by depends_on above; this URL only lets brew load the formula there.
    on_intel do
      url "$mac_url"
      sha256 "$mac_sha"
    end
  end

  on_linux do
    depends_on arch: :x86_64
    depends_on "cairo"
    depends_on "ffmpeg"
    depends_on "fontconfig"
    depends_on "freetype"
    depends_on "fribidi"
    depends_on "glu"
    depends_on "harfbuzz"
    depends_on "libexif"
    depends_on "libpng"
    depends_on "libx11"
    depends_on "libxcb"
    depends_on "libxkbcommon"
    depends_on "wayland"
    depends_on "zlib"

    on_intel do
      url "$linux_url"
      sha256 "$linux_sha"
    end
    # Linux on arm is refused by depends_on above; this URL only lets brew load the formula there.
    on_arm do
      url "$linux_url"
      sha256 "$linux_sha"
    end
  end

  def install
    if OS.mac?
      bin.install "bloodshot"
    else
      libexec.install "bloodshot"
      libs = %w[
        cairo ffmpeg fontconfig freetype fribidi glu harfbuzz
        libexif libpng libx11 libxcb libxkbcommon wayland zlib
      ]
      env = { LD_LIBRARY_PATH: libs.map { |name| formula_opt_lib(name).to_s }.join(":") }
      (bin/"bloodshot").write_env_script libexec/"bloodshot", env
    end
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/bloodshot --version")
  end
end
EOF
