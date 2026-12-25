#!/usr/bin/env bash
# stage-homebrew.sh <version> <out-dir>: renders bloodshot.rb for
# anomalyco/homebrew-tap from the published stable manifest. No secrets.
. "$(dirname "$0")/lib.sh"

version=${1:?Usage: $0 <version> <out-dir>}
out=${2:?Usage: $0 <version> <out-dir>}
release=${RELEASE:-https://anoma.ly/release}
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
manifest="$temporary/manifest.json"
curl -fsS --retry 3 --max-time 60 "$release/bloodshot/cli/stable.json" -o "$manifest"
got=$(jq -er .release.version "$manifest")
[ "$got" = "$version" ] || die "Stable manifest serves $got, not $version."
has() { jq -e --arg t "$1" '.release.targets[$t]' "$manifest" >/dev/null; }
target() { jq -er --arg t "$1" --arg f "$2" '.release.targets[$t][$f]' "$manifest"; }
url() { printf 'https://anoma.ly%s' "$(target "$1" url)"; }
has macos-arm64 || die "Bloodshot $version has no macos-arm64 target."
has linux-x64 || die "Bloodshot $version has no linux-x64 target."
mac_url=$(url macos-arm64)
mac_sha=$(target macos-arm64 sha256)
linux_url=$(url linux-x64)
linux_sha=$(target linux-x64 sha256)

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
